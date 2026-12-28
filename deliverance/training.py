"""Observe Megatron training without replacing train_step or the 1F1B scheduler."""

import csv
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from deliverance.methods import COMPUTE_SCHEDULES, TRAIN_METHODS, record_placement
from megatron.core.pipeline_parallel import schedules
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAlltoAllTokenDispatcher,
    MoEDeliveranceDispatcher,
)
from megatron.training import training

method = os.environ["STEP_METHOD"]
out = Path(os.environ["STEP_OUT"])
warmup = int(os.environ["WARMUP"])
reps = int(os.environ["STEPS"])
native = method == "megatron_ep_overlap"
if method != "calibrate" and method not in TRAIN_METHODS:
    raise ValueError(method)
started = None
step = 0
calls = 0
layers = []
tokens = 0


def configure(model, config):
    global layers, tokens
    args = training.get_args()
    if (
        config.overlap_moe_expert_parallel_comm != native
        or config.recompute_granularity == "full"
    ):
        raise ValueError("Incorrect Megatron EP overlap or recomputation settings")
    if (
        args.micro_batch_size != 1
        or args.global_batch_size != 2 * dist.get_world_size()
        or args.seq_length != 4096
        or args.seq_length > args.max_position_embeddings
        or dist.get_world_size() != config.expert_model_parallel_size
    ):
        raise ValueError("Expected two microbatches of one sequence per rank")
    tokens = args.global_batch_size * args.seq_length
    root = model[0] if isinstance(model, (tuple, list)) else model
    layers = [m for m in root.modules() if isinstance(m, MoELayer)]
    if len(layers) != config.num_layers or not config.moe_grouped_gemm:
        raise ValueError("Expected grouped GEMM at every routed layer")
    expected = (
        MoEDeliveranceDispatcher
        if method in COMPUTE_SCHEDULES
        else MoEAlltoAllTokenDispatcher
    )
    if any(type(m.token_dispatcher) is not expected for m in layers):
        raise ValueError(f"Expected {expected.__name__} for {method}")
    if method in ("stock", "megatron_ep_overlap"):
        return

    # Only the legacy controls need a dispatcher swap.
    from deliverance.controls import make_bank

    if method in COMPUTE_SCHEDULES:
        bank = [layer.token_dispatcher for layer in layers]
        profile = Path(os.environ["STEP_PROFILE"])
        placement = record_placement(out, config.hidden_size)
        if placement != json.loads((profile / "placement.json").read_text()):
            raise RuntimeError("Calibration and training GPU placement or model width differ")
        transfer = json.loads((profile / "transfer.json").read_text())
        if transfer.get("policy") != "joint":
            raise RuntimeError("Expected a joint transfer profile")
        for d, c in zip(bank, transfer["selected"], strict=True):
            d.persistent_tuning = tuple(c)
            d.compute_schedule = COMPUTE_SCHEDULES[method]
    else:
        bank = make_bank(layers, (method,))[method]
    for layer, dispatcher in zip(layers, bank, strict=True):
        layer.token_dispatcher = dispatcher


def on_start(code, offset):
    global started, calls
    frame = sys._getframe(1).f_locals
    if code is schedules.combined_1f1b_schedule_for_no_pipelining.__code__:
        if frame["forward_only"] or frame["num_microbatches"] != 2:
            raise RuntimeError(
                "Native overlap did not run with two training microbatches"
            )
        calls += 1
        return
    if not layers:
        configure(frame["model"], frame["config"])
    if training.get_num_microbatches() != 2:
        raise RuntimeError("Two microbatches required")
    calls = 0
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()


def on_return(code, offset, result):
    global step
    torch.cuda.synchronize()
    ms = (time.perf_counter() - started) * 1e3
    if calls != int(native) or result[1] or result[3]:
        raise RuntimeError(
            f"Invalid step, overlap calls={calls}, skipped={result[1]}, exit={result[3]}"
        )
    step += 1
    if method in COMPUTE_SCHEDULES and any(
        getattr(m.token_dispatcher, "persistent_runs", 0) != 2 * step
        or getattr(m.token_dispatcher, "deliverance_backwards", 0) != 2 * step
        or (COMPUTE_SCHEDULES[method] != "static"
            and getattr(m.token_dispatcher, "pooled_runs", 0) != 2 * step)
        for m in layers
    ):
        raise RuntimeError(
            "Expected two Deliverance forward and backward launches per layer per step"
        )
    slowest = torch.tensor(
        [ms, torch.cuda.max_memory_allocated() / 2**30],
        device="cuda",
        dtype=torch.float64,
    )
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    loss = float(result[0]["lm loss"])
    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite training loss")
    if dist.get_rank() == 0:
        row = dict(
            method=method,
            step=step,
            warmup=int(step <= warmup),
            microbatches=2,
            tokens=tokens,
            ms=slowest[0].item(),
            peak_allocated_gib=slowest[1].item(),
            loss=loss,
            grad_norm=float(result[5]),
            native_calls=calls,
        )
        with (out / "steps.tsv").open("a") as f:
            writer = csv.DictWriter(f, list(row), delimiter="\t", lineterminator="\n")
            if step == 1:
                writer.writeheader()
            writer.writerow(row)
        print(
            f"{method} step {step}/{warmup + reps} {slowest[0].item():.2f} ms peak {slowest[1].item():.2f} GiB loss {loss:.6f}",
            flush=True,
        )


def main():
    mon = sys.monitoring
    tool = next(i for i in range(5, -1, -1) if mon.get_tool(i) is None)
    mon.use_tool_id(tool, "Deliverance step timing")
    start, stop = mon.events.PY_START, mon.events.PY_RETURN
    mon.register_callback(tool, start, on_start)
    mon.register_callback(tool, stop, on_return)
    train = training.train_step.__code__
    overlap = schedules.combined_1f1b_schedule_for_no_pipelining.__code__
    mon.set_local_events(tool, train, start | stop)
    mon.set_local_events(tool, overlap, start)
    try:
        runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "pretrain_gpt.py"),
            run_name="__main__",
        )
    finally:
        for code in (train, overlap):
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, start, None)
        mon.register_callback(tool, stop, None)
        mon.free_tool_id(tool)
    if step != warmup + reps:
        raise RuntimeError(f"Incomplete training run with {step} steps")


def calibrate():
    """Run the first actual training microbatch without updating any parameters."""
    from deliverance.calibration import Calibration
    from deliverance.prefill import setup
    from megatron.core.models.gpt.gpt_model import GPTModel

    class Complete(BaseException):
        pass

    original = GPTModel.forward

    def first_batch(model, *args, **kwargs):
        if not model.training or kwargs.get("labels") is None:
            raise RuntimeError("Expected a training batch with labels")
        layers, _, _, profile, _, bank = setup(model)
        calibration = Calibration(layers, bank, profile)
        while calibration.active:
            calibration.begin()
            result = original(model, *args, **kwargs)
            del result
            calibration.finish()
        raise Complete

    GPTModel.forward = first_batch
    try:
        runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "pretrain_gpt.py"),
            run_name="__main__",
        )
    except Complete:
        dist.barrier()
        dist.destroy_process_group()
    else:
        raise RuntimeError("Training calibration never ran")
    finally:
        GPTModel.forward = original


if __name__ == "__main__":
    if method == "calibrate":
        calibrate()
    else:
        main()
