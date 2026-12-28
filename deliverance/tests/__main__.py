"""Replay captured Qwen3-30B-A3B expert inputs with fixed routing on the capture group."""

import argparse
import io
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from deliverance.methods import METHODS
from deliverance.tests import test_backend
from deliverance.calibration import candidates
from deliverance.controls import make_bank
from megatron.core import parallel_state as ps
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.initialize import _set_random_seed


def layer():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=2048,
        num_attention_heads=32,
        num_query_groups=4,
        ffn_hidden_size=768,
        moe_ffn_hidden_size=768,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=False,
        expert_model_parallel_size=dist.get_world_size(),
        num_moe_experts=128,
        moe_router_topk=8,
        moe_router_load_balancing_type="none",
        moe_router_dtype="fp32",
        moe_grouped_gemm=True,
        moe_permute_fusion=False,
        gradient_accumulation_fusion=False,
        moe_token_dispatcher_type="alltoall",
        moe_decomposed_decompose="greedy_mw",
        moe_decomposed_order="largest_first",
    )
    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=128, moe_grouped_gemm=True
    ).submodules.mlp
    model = MoELayer(config, get_submodules(spec)).cuda().bfloat16().eval()
    model.set_layer_number(1)
    return model


def capture(root, number, step):
    path = root / f"layer{number}-step{step}-rank{dist.get_rank()}.pt"
    with torch.serialization.safe_globals([io.BytesIO]):
        return torch.load(path, map_location="cuda", weights_only=True)


def traffic(mask):
    ep = dist.get_world_size()
    local = mask.reshape(-1, ep, mask.shape[-1] // ep)
    row = torch.stack((local.sum((0, 2)), local.any(-1).sum(0)))
    matrix = row.new_empty((2 * ep, ep))
    dist.all_gather_into_tensor(matrix, row)
    return matrix.view(ep, 2, ep).cpu().numpy().transpose(1, 0, 2)


def compare(values, reference, tolerance, tag):
    errors = torch.stack(
        [
            (x.float() - r.float()).norm() / r.float().norm().clamp_min(1e-7)
            for x, r in zip(values, reference, strict=True)
        ]
    )
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    if not errors.max().item() < tolerance:
        raise RuntimeError(f"{tag} relative L2 error by tensor {errors}")
    if dist.get_rank() == 0:
        print(tag, "max relative L2", errors.max().item(), flush=True)


def check_replay():
    from deliverance import configure_kernel

    # Each generated mainloop must pass the same shape and determinism tests.
    for m, stages, comm, lanes, segments in candidates(dist.get_world_size()):
        configure_kernel((m, stages, comm, lanes, segments))
        if dist.get_rank() == 0:
            print(
                f"Checking EP replay with tile rows={m}, stages={stages}, stripes={comm}, lanes={lanes}, segments={segments}",
                flush=True,
            )
        test_backend.test_persistent_replay()


def check(args):
    test_backend.test_addresses()
    model = layer()
    bank = make_bank([model])
    for number in (24, 40):
        trace = capture(args.trace, number, 0)
        model.experts.load_state_dict(trace["weights"], strict=True)
        x, p, mask = [trace[k].contiguous() for k in ("x", "scores", "routing")]
        x = x.unsqueeze(1)
        model.route = lambda *unused: (p, mask)
        raw, _ = traffic(mask)
        with torch.no_grad():
            for name in METHODS:
                model.token_dispatcher = bank[name][0]
                y, _ = model(x)
                np.testing.assert_array_equal(model.token_dispatcher.demand, raw)
                if name == "stock":
                    ref = y
                compare([y], [ref], 0.02, f"L{number} {name}")
            from deliverance.backend.runtime import POLICIES

            d = model.token_dispatcher = bank["persistent_mw"][0]
            for policy in POLICIES:
                d.persistent_policy = policy
                y, _ = model(x)
                np.testing.assert_array_equal(d.demand, raw)
                compare([y], [ref], 0.02, f"L{number} persistent_mw {policy}")
            del d.persistent_policy
        model.train()
        x.requires_grad_(True)
        p.requires_grad_(True)
        seed = torch.randn_like(ref)
        for policy in (None, *POLICIES):
            name = "stock" if policy is None else "persistent_mw"
            model.token_dispatcher = bank[name][0]
            if policy is not None:
                model.token_dispatcher.persistent_policy = policy
            y, _ = model(x)
            gradients = torch.autograd.grad(
                y, (x, p, *model.experts.parameters()), seed
            )
            if name == "stock":
                original = gradients
            else:
                compare(gradients, original, 0.025, f"L{number} {policy} VJP")
        del bank["persistent_mw"][0].persistent_policy
        model.eval()
    if dist.get_rank() == 0:
        print(
            "PASS: EP peer layout, bitwise replay, real layers and first-order gradients",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace", type=Path)
    mode.add_argument("--replay-only", action="store_true")
    parser.add_argument("--standalone-training", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    if not 2 <= dist.get_world_size() <= 32:
        raise ValueError("Run with 2-32 peer ranks")
    if args.standalone_training:
        from deliverance import configure_kernel, current_tuning

        initial = current_tuning()
        for tile, stages, segments in ((32, 3, 1), (32, 4, 2), (64, 3, 4), (64, 4, 4)):
            configure_kernel((tile, stages, 4, 4, segments))
            test_backend.test_standalone_training()
        configure_kernel(initial)
        if dist.get_rank() == 0:
            print("PASS standalone EP forward and training gradients", flush=True)
    if args.replay_only:
        if args.repeat < 1:
            raise ValueError("Repeat must be positive")
        test_backend.test_addresses()
        for trial in range(args.repeat):
            check_replay()
            if dist.get_rank() == 0:
                print(f"PASS EP replay {trial + 1}/{args.repeat}", flush=True)
    else:
        ps.initialize_model_parallel(expert_model_parallel_size=dist.get_world_size())
        _set_random_seed(seed_=14026, data_parallel_random_init=False)
        check_replay()
        check(args)
        ps.destroy_model_parallel()
    dist.destroy_process_group()
