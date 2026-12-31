"""EP matching decomposition, round ordering and buffer offsets."""

import ctypes as ct
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .runtime import group_tuning, validate_ep, current_tuning


@functools.lru_cache(None)
def _masks(experts, segments):
    buckets = np.arange(experts) * segments // experts
    return (buckets[None, :] == np.arange(segments)[:, None]).astype(np.int64)


def make_plan(
    demand, counts, rank, schedule, tile_rows=None, outgoing=None, segments=1
):
    """Address remote input by source and returned rows by original destination."""
    demand = np.asarray(demand, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    P = validate_ep(len(demand))
    order = np.vstack([np.arange(P), *schedule])
    ranks = np.arange(P)
    if (
        demand.shape != (P, P)
        or counts.ndim != 2
        or counts.shape[0] != P
        or order.shape != (P, P)
        or np.any(np.sort(order, 0) != ranks[:, None])
        or np.any(np.sort(order, 1) != ranks)
        or np.any(counts < 0)
        or np.any(demand < 0)
        or np.any(counts.sum(1) != demand[:, rank])
    ):
        raise ValueError("Inconsistent EP counts or incomplete permutation schedule")
    send = demand.cumsum(1) - demand
    recv = demand.cumsum(0) - demand
    dst = order[:, rank]
    src = np.argmax(order == rank, axis=1)
    rounds = np.stack(
        (
            dst,
            src,
            send[rank, dst],
            recv[src, rank],
            recv[rank, dst],
            send[src, rank],
            demand[rank, dst],
            demand[src, rank],
        ),
        axis=1,
    )
    c = counts[src]
    if segments not in (1, 2, 4):
        raise ValueError("Unsupported number of segments")
    if segments > 1:
        # Split only between experts. This preserves every GEMM tile and all
        # source and destination addresses, including empty expert groups.
        if (
            outgoing is None
            or np.shape(outgoing) != c.shape
            or np.any(np.asarray(outgoing) < 0)
        ):
            raise ValueError("Missing or invalid outgoing expert counts")
        outgoing = np.asarray(outgoing, dtype=np.int64)
        if not np.array_equal(outgoing.sum(1), demand[rank]):
            raise ValueError("Sender expert counts disagree with the demand matrix")
        masks = _masks(c.shape[1], segments)
        split = c[1:, None, :] * masks
        sent = outgoing[dst[1:]] @ masks.T
        received = split.sum(2)
        parts = np.repeat(rounds[1:], segments, axis=0)
        forward = (sent.cumsum(1) - sent).reshape(-1, 1)
        reverse = (received.cumsum(1) - received).reshape(-1, 1)
        parts[:, (2, 4)] += forward
        parts[:, (3, 5)] += reverse
        parts[:, 6] = sent.ravel()
        parts[:, 7] = received.ravel()
        rounds = np.concatenate((rounds[:1], parts))
        c = np.concatenate((c[:1], split.reshape(-1, c.shape[1])))
    m = tile_rows or current_tuning()[0]
    ends = np.concatenate((c.cumsum(1), ((c + m - 1) // m).cumsum(1)), axis=1)
    peak = int(max(demand.sum(0).max(), demand.sum(1).max(), 1))
    if peak >= 2**30:
        raise OverflowError("Assignment count exceeds the plan index range")
    return np.concatenate((rounds.ravel(), ends.ravel())).astype(np.int32), peak


@functools.lru_cache(None)
def _host_planner(ep):
    """Build the CPU planner independently of the GPU architecture and tile variants."""
    import fcntl

    src = Path(__file__).with_suffix(".cpp")
    compiler = os.environ.get("CXX", "c++")
    key = hashlib.sha256(
        src.read_bytes() + subprocess.check_output([compiler, "--version"])
    ).hexdigest()[:20]
    cache = Path(torch.hub.get_dir()).parent / "deliverance"
    cache.mkdir(exist_ok=True, parents=True)
    so = cache / f"plan-ep{ep}-{key}.so"
    with (cache / "plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                target = Path(tmp) / so.name
                subprocess.run(
                    [
                        compiler,
                        "-std=c++17",
                        f"-DDELIVERANCE_EP={ep}",
                        "-O3",
                        "-fPIC",
                        "-shared",
                        str(src),
                        "-o",
                        str(target),
                    ],
                    check=True,
                )
                target.replace(so)
    lib = ct.CDLL(str(so))
    lib.make_ep_plan.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 7 + [ct.c_void_p] * 3
    lib.make_unique_plan.argtypes = [ct.c_void_p] + [ct.c_int] * 5 + [ct.c_void_p] * 3
    return lib


def host_plan(
    demand,
    counts,
    rank,
    experts,
    tuning,
    pinned=False,
    *,
    tiled=False,
    cyclic=False,
    cut_caps=None,
    bwrecurse=False,
):
    """Generate a fresh schedule and launch metadata from this forward's complete counts."""
    P = validate_ep(len(demand))
    tile, _, _, _, segments = tuning
    demand = np.ascontiguousarray(demand, dtype=np.int64)
    counts = np.ascontiguousarray(counts, dtype=np.int64)
    if (
        demand.shape != (P, P)
        or not 1 <= experts <= 65536
        or counts.size != P * P * experts
        or not 0 <= rank < P
        or segments not in (1, 2, 4)
        or tile not in (32, 64)
    ):
        raise ValueError("Invalid EP planning inputs")
    order = np.empty((P - 1, P), dtype=np.int32)
    words = (1 + (P - 1) * segments) * (8 + 2 * experts)
    plan = torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=pinned)
    if bwrecurse and cut_caps is None:
        raise ValueError("bwrecurse requires cut capacities")
    if cut_caps is not None:
        cut_caps = np.ascontiguousarray(cut_caps, dtype=np.float64)
        if cyclic or P != 8 or cut_caps.shape != (256, 256):
            raise ValueError("Recursive cut requires EP8 capacity table and no cyclic override")
    peak = _host_planner(P).make_ep_plan(
        demand.ctypes.data,
        counts.ctypes.data,
        int(rank),
        int(experts),
        tile,
        segments,
        int(tiled),
        int(cyclic),
        int(bwrecurse),
        None if cut_caps is None else cut_caps.ctypes.data,
        order.ctypes.data,
        plan.data_ptr(),
    )
    if peak < 1:
        raise ValueError(f"Invalid EP routing or plan overflow ({peak})")
    return order, plan, peak


def _layout(d):
    return getattr(d, "persistent_policy", "fixed") == "joint"


def prepare(d):
    tuning = group_tuning(getattr(d, "persistent_tuning", current_tuning()), len(d.demand))
    layout = _layout(d)
    d.schedule, plan, peak = host_plan(
        d.demand,
        d.num_global_tokens_per_expert,
        d.ep_rank,
        d.num_local_experts,
        tuning,
        pinned=True,
        tiled=layout,
        cyclic=getattr(d, "cyclic", False),
        cut_caps=getattr(d, "cut_caps", None),
        bwrecurse=getattr(d, "bwrecurse", False),
    )
    d._prepared = (d.demand, tuning, layout, plan, peak)
