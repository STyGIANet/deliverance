"""Isolated single-method prefill with a separate, untimed calibration process."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from deliverance.methods import (
    COMPUTE_SCHEDULES,
    MEGAKERNEL_METHODS,
    METHODS,
    UNIQUE_KERNELS,
    UNIQUE_METHOD,
    UNIQUE_METHODS,
    record_placement,
)
from deliverance.calibration import Calibration
from deliverance.controls import make_bank
from megatron.core.transformer.moe.moe_layer import MoELayer


# Calibration run -> the method it probes. Each has its own output directory.
CALIBRATIONS = {"calibrate": "persistent_mw", "calibrate_unique": UNIQUE_METHOD}
TBO_METHODS = ("tbo_prefill", "tbo_prefill_unique")


def payload(dispatcher):
    """(rows sent, extra bytes) between GPUs in one layer, summed over ranks."""
    remote = lambda m: int(m.sum() - m.trace())
    assigned, unique = remote(dispatcher.demand), getattr(dispatcher, "unique", None)
    if unique is None:
        return assigned, 4 * assigned  # One probability per row.
    return remote(unique), dispatcher.list_bytes * assigned


def make_tbo(decoder, layers, method="tbo_prefill"):
    from deliverance.tbo import TwoBatchLayer

    comm = torch.cuda.Stream()
    base = method.replace("tbo_prefill", "stock")
    first, second = (make_bank(layers, (base,))[base] for _ in range(2))
    return [
        TwoBatchLayer(block, a, b, comm)
        for block, a, b in zip(decoder.layers, first, second, strict=True)
    ]


def setup(model, *, method="calibrate"):
    layers = [m for m in model.modules() if isinstance(m, MoELayer)]
    if len(layers) != model.config.num_layers:
        raise ValueError("Expected one routed layer per transformer block")
    out = Path(os.environ["DELIVERANCE_FULL_FORWARD"])
    rank = dist.get_rank()
    repeats = int(os.getenv("FULL_REPS", "32"))
    if repeats < 1:
        raise ValueError("FULL_REPS must be positive")
    record_placement(out, model.config.hidden_size)
    if method in CALIBRATIONS:
        bank = make_bank(layers, ("stock", CALIBRATIONS[method]))
    elif method in TBO_METHODS:
        bank = {method: make_tbo(model.decoder, layers, method)}
    elif method in (*METHODS, *UNIQUE_METHODS):
        bank = make_bank(layers, (method,))
    else:
        raise ValueError(f"Unknown prefill method {method}")
    methods = tuple(bank)
    if rank == 0:
        print("Routed layers", len(layers), "methods", methods, flush=True)
    return layers, methods, repeats, out, rank, bank


def verify_launches(bank, expected):
    if any(d.completed != expected for name in TBO_METHODS for d in bank.get(name, ())):
        raise RuntimeError("Missing TBO decoder layer or microbatch")
    for name, dispatchers in bank.items():
        queued = name in UNIQUE_KERNELS or COMPUTE_SCHEDULES.get(name, "static") != "static"
        if queued and any(
            getattr(d, "pooled_runs", 0) != expected for d in dispatchers
        ):
            raise RuntimeError(f"Missing pooled launches for {name}")
    counts = [
        getattr(d, "persistent_runs", 0)
        for name in bank
        if name in MEGAKERNEL_METHODS
        for d in bank[name]
    ]
    if any(n != expected for n in counts):
        raise RuntimeError(
            f"Persistent execution count mismatch across layers {counts}"
        )


def routed_tokens(demands, config):
    """Distinguish routed padding from useful tokens."""
    m = np.stack(demands).astype(np.int64)
    total = m.sum((1, 2))
    topk = config.moe_router_topk
    if not (total == total[0]).all() or total[0] % topk:
        raise ValueError("Inconsistent dropless routing volume")
    return int(total[0] // topk)


def prefill(model, tokenizer, config, prompts, sampling):
    from megatron.core.inference.apis import MegatronLLM

    assert (
        len(prompts) == int(os.environ["SAMPLES"])
        and sampling.num_tokens_to_generate == 1
    )
    assert not config.enable_prefix_caching
    prompt_tokens = (
        sum(
            len(tokenizer.tokenize(p)) if isinstance(p, str) else len(p)
            for p in prompts
        )
        if dist.get_rank() == 0
        else 0
    )
    from megatron.core.models.gpt.gpt_model import GPTModel

    core = next(m for m in model.modules() if isinstance(m, GPTModel))
    method = os.environ["PREFILL_METHOD"]
    warmup = int(os.environ["PREFILL_WARMUP"])
    if warmup < 1:
        raise ValueError("At least one warmup is required")
    layers, _, repeats, out, rank, bank = setup(core, method=method)
    events, trials = [], []
    calibration = None
    decoder = core.decoder
    original_forward = decoder.forward
    if method in CALIBRATIONS:
        calibration = Calibration(layers, bank, out, CALIBRATIONS[method])
    elif method in TBO_METHODS:
        from functools import partial
        from deliverance.tbo import prefill_decoder

        decoder.forward = partial(prefill_decoder, decoder, bank[method])
    else:
        if method in MEGAKERNEL_METHODS:
            name = "calibrate_unique" if method in UNIQUE_KERNELS else "calibrate"
            profile = out.parent / name
            transfer = json.loads((profile / "transfer.json").read_text())
            if transfer["policy"] != "joint":
                raise RuntimeError("Incompatible calibration profile")
            for d, cfg in zip(bank[method], transfer["selected"], strict=True):
                d.persistent_tuning = tuple(cfg)
        for layer, dispatcher in zip(layers, bank[method], strict=True):
            layer.token_dispatcher = dispatcher

    def before(module, args):
        if calibration is not None:
            calibration.begin()
            return
        # Align ranks before timing, without broadcasting or switching methods.
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        events.append((start, end, [], []))
        start.record()

    def after(module, args, result):
        if calibration is not None:
            calibration.finish()
            return
        _, end, demands, sent = events[-1]
        end.record()
        if rank == 0:
            demands.extend(d.demand for d in bank[method])
            sent.extend(payload(d) for d in bank[method])

    hooks = [core.register_forward_pre_hook(before), core.register_forward_hook(after)]
    with MegatronLLM(
        model=model, tokenizer=tokenizer, inference_config=config, use_coordinator=True
    ) as llm:
        if llm.is_primary_rank:
            assert rank == 0
            if calibration is not None:
                while calibration.active:
                    step, phase = calibration.step, calibration.phase
                    llm.generate(prompts, sampling)
                    if phase == calibration.phase and calibration.step != step + 1:
                        raise RuntimeError("Expected one calibration forward per batch")
                    llm.engine.reset()
            else:
                for rep in range(-warmup, repeats):
                    if trials:
                        llm.engine.reset()
                    torch.cuda.synchronize()
                    previous = len(events)
                    results = llm.generate(prompts, sampling)
                    torch.cuda.synchronize()
                    if (
                        len(events) != previous + 1
                        or len(results) != len(prompts)
                        or any(len(r.generated_tokens) != 1 for r in results)
                    ):
                        raise RuntimeError(
                            "Expected a single prefill and one output per request"
                        )
                    trials.append([int(r.generated_tokens[0]) for r in results])
                    start, end, *_ = events[-1]
                    phase = (
                        f"warmup {rep + warmup + 1}/{warmup}"
                        if rep < 0
                        else f"{rep + 1}/{repeats}"
                    )
                    line = f"Full prefill {phase} {method} rank0_ms={start.elapsed_time(end):.3f}"
                    print(line, flush=True)
                    with (out / "progress.log").open("a") as log:
                        print(line, file=log)

    for hook in hooks:
        hook.remove()
    if calibration is not None:
        return
    if method in TBO_METHODS:
        decoder.forward = original_forward
    verify_launches(bank, repeats + warmup)
    if len(events) != repeats + warmup:
        raise RuntimeError("Incorrect local prefill count")
    torch.cuda.synchronize()
    times = torch.tensor([s.elapsed_time(e) for s, e, *_ in events], device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    if rank == 0:
        rows = []
        config = layers[0].config
        for index, (tokens, (_, _, demands, sent)) in enumerate(
            zip(trials, events, strict=True)
        ):
            remote, extra = np.sum(sent, axis=0).tolist()
            rep = index - warmup
            if rep == 0:
                np.savez(out / "demands.npz", **{method: np.stack(demands)})
            rows.append(
                dict(
                    rep=rep,
                    method=method,
                    ms=times[index].item(),
                    remote_rows=remote,
                    dispatch_bytes=remote * 2 * config.hidden_size + extra,
                    return_bytes=remote * (2 * config.hidden_size),
                    output=tokens,
                    forwards=1,
                    tokens=prompt_tokens,
                    routed_tokens=routed_tokens(demands, config),
                )
            )
        for filename, records in (
            ("warmup.csv", rows[:warmup]),
            ("trials.csv", rows[warmup:]),
        ):
            with (out / filename).open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(records)
