"""Bind the current routing plan and expert matrices to the cooperative kernel."""

import ctypes as ct
import numpy as np
import torch

from .runtime import (
    POLICIES,
    _Args,
    _TrainArgs,
    training_library,
    pooled_grid,
    group_tuning,
    current_tuning,
    workspace,
    state_words,
    check,
)
from .planner import _layout, make_plan


def bind_weights(d, a, x, weights, n, h, f):
    ptrs = tuple(w.data_ptr() for w in weights)
    if (
        getattr(d, "_weight_ptrs", None) != ptrs
        or getattr(d, "_table_stream", None) != a.stream
    ):
        matrices = [
            row for w in weights for row in (w.unbind(0) if w.ndim == 3 else [w])
        ]
        if len(matrices) != 2 * n or any(
            w.shape != ((2 * f, h) if i < n else (h, f))
            or not w.is_contiguous()
            or w.dtype != x.dtype
            or w.device != x.device
            or w.data_ptr() % 16
            for i, w in enumerate(matrices)
        ):
            raise ValueError("Expected noninterleaved BF16 SwiGLU grouped weights")
        d._table = torch.tensor(
            [w.data_ptr() for w in matrices], dtype=torch.int64, device=x.device
        )
        d._weight_ptrs = ptrs
        d._table_stream = a.stream


def reset_state(a, x, tuning, n, pooled=False):
    words = state_words(a.cap, tuning[0], n, a.ep)
    if pooled:
        words += 2 * (1 + (a.ep - 1) * tuning[4])
    if a.state is None or words > a.state.numel():
        # Workspace may serve another layer with more local experts.
        with torch.inference_mode(False):
            if a.state is not None:
                a.state.record_stream(a.stream)
            a.state = torch.empty(words, device=x.device, dtype=torch.int32)
    if words == a.state.numel():
        a.state.zero_()
    else:
        a.state[:words].zero_()


def training_plan(plan, n, segments, ep):
    """Append private expert-major row bases and cumulative expert counts."""
    rounds = 1 + (ep - 1) * segments
    ends = plan.numpy()[rounds * 8 :].reshape(rounds, 2, n)[:, 0]
    counts = np.diff(ends, axis=1, prepend=np.int32(0))
    totals = counts.sum(0).cumsum()
    offsets = counts.cumsum(0) - counts + (totals - counts.sum(0))
    extended = torch.empty(
        plan.numel() + (rounds + 1) * n, dtype=torch.int32, pin_memory=plan.is_pinned()
    )
    extended[: plan.numel()].copy_(plan)
    extended.numpy()[plan.numel() : -n] = offsets.ravel()
    extended.numpy()[-n:] = totals
    return extended, int(totals[-1])


def execute(d, x, p, weights, *, compute_only=False, borrow_output=False, ctx=None):
    """One launch after permutation, count exchange and matching."""
    h, n = x.size(1), d.num_local_experts
    f = weights[-1].shape[-1]
    if (
        x.dtype != torch.bfloat16
        or p.dtype != torch.float32
        or not x.is_cuda
        or p.device != x.device
        or x.ndim != 2
        or p.numel() != len(x)
        or not x.is_contiguous()
        or not p.is_contiguous()
        or h % 128
        or f % 64
        or h < 128
        or f < 64
        or x.data_ptr() % 16
        or p.data_ptr() % 4
        or len(x)
        != int((d.demand[:, d.ep_rank] if compute_only else d.demand[d.ep_rank]).sum())
    ):
        raise ValueError(
            "Expected BF16 contiguous [rows,H], FP32 probabilities, H%128=0, F%64=0"
        )
    P = len(d.demand)
    tuning = group_tuning(getattr(d, "persistent_tuning", current_tuning()), P)
    prepared = getattr(d, "_prepared", None)
    if prepared is not None:
        if (
            prepared[0] is not d.demand
            or prepared[1] != tuning
            or prepared[2] != _layout(d)
        ):
            raise RuntimeError("Stale EP routing plan")
        plan, peak = prepared[3:]
    else:
        # Explicit schedules supplied by tests or a custom ordering function.
        segments = tuning[4]
        outgoing = None
        if segments > 1:
            outgoing = np.asarray(d.num_global_tokens_per_expert).reshape(P, P, n)[
                d.ep_rank
            ]
        data, peak = make_plan(
            d.demand,
            d.tokens_per_src_expert,
            d.ep_rank,
            d.schedule,
            tile_rows=tuning[0],
            outgoing=outgoing,
            segments=segments,
        )
        plan = torch.from_numpy(data).pin_memory()
    if ((peak + 31) // 32 + n) * max(h // 128, f // 64) >= 2**31:
        raise OverflowError("GEMM tile count overflow")
    a = workspace(d.ep_group, h, f, peak)
    if a.ep != P or a.rank != d.ep_rank:
        raise ValueError("Routing plan does not match the EP group")
    if tuning[:2] != current_tuning()[:2]:
        raise ValueError(
            "Per-layer transfer tuning must use the active GEMM specialization"
        )
    _, _, comm, lanes, segments = tuning
    if a.grid.value <= (2 * comm + 1) * lanes:
        raise ValueError(
            "Insufficient cooperative grid for layer transfer configuration"
        )
    if not compute_only:
        a.epoch += 1
    if a.epoch >= 2**32:
        raise OverflowError("Peer epochs exhausted")
    bind_weights(d, a, x, weights, n, h, f)
    training = ctx is not None
    if training:
        # Independent storage for every outstanding microbatch, including its plan.
        lib, grid, _ = training_library(a, tuning)
        plan, count = training_plan(plan, n, segments, P)
        table = plan.to(x.device, non_blocking=True)
        saved_x = x.new_empty((count, h))
        activation = x.new_empty((count, f))
        jac = p.new_empty((count, 3, f))
        ctx.layer, ctx.tuning, ctx.peak = d, tuning, peak
        ctx.p_shape, ctx.experts = p.shape, n
        ctx.save_for_backward(table, saved_x, activation, jac, *weights)
    else:
        lib, grid = a.lib, a.grid
        activation = a.hidden
        size = plan.numel()
        table = a.plan_buffers.get(size)
        if table is None:
            with torch.inference_mode(False):
                table = torch.empty(size, device=x.device, dtype=torch.int32)
            a.plan_buffers[size] = table
        table.copy_(plan, non_blocking=True)
    out = torch.empty_like(x) if compute_only else a.output[: len(x)]
    mode = "static" if compute_only else getattr(d, "compute_schedule", "static")
    if mode not in ("static", "queue"):
        raise ValueError(f"Unknown compute schedule {mode}")
    reset_state(a, x, tuning, n, pooled=mode != "static")
    serial = 2 if compute_only else int(getattr(d, "persistent_serial", False))
    policy = "fixed" if compute_only else getattr(d, "persistent_policy", "fixed")
    if policy not in POLICIES:
        raise ValueError(f"Invalid persistent policy {policy}")
    cls = _TrainArgs if training else _Args
    args = cls(
        *(
            v.data_ptr()
            for v in (
                a.peers,
                table,
                d._table,
                x,
                p,
                activation,
                a.result,
                out,
                a.state,
            )
        ),
        a.rank,
        a.cap,
        h,
        f,
        n,
        comm,
        a.epoch,
        serial,
        lanes,
        segments,
        2 if policy == "joint" else int(policy.startswith("ready")),
        int(not serial and policy.endswith("dispatch_first")),
    )
    if training:
        args.saved_x, args.jac = saved_x.data_ptr(), jac.data_ptr()
        ctx.ready, ctx.dispatch_first = args.ready, args.dispatch_first
    if mode == "static":
        check(lib.launch(a.stream.cuda_stream, grid, ct.byref(args)))
    else:
        if serial or policy != "joint":
            raise ValueError("Pooled execution requires joint overlap")
        if ((peak + 31) // 32 + n) * max(h // 128, f // 64) + 65536 >= 2**31:
            raise OverflowError("Tile cursor requires room for concurrent claims")
        grid = pooled_grid(lib, x.device)
        check(lib.launch_pooled(a.stream.cuda_stream, grid, ct.byref(args)))
        d.pooled_runs = getattr(d, "pooled_runs", 0) + 1
    if not compute_only:
        d.persistent_runs = getattr(d, "persistent_runs", 0) + 1
    # Keep peer stores and the consumer in distinct stream-ordered operations.
    # The clone protects outputs retained across calls and gradient accumulation.
    return out if compute_only or borrow_output else out.clone()
