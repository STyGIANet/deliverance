"""Split the GPUs of one server into two halves joined by the least connectivity."""

import functools
import itertools

import numpy as np
import torch
import torch.distributed as dist


def min_cut_sides(weight):
    """Side (0 or 1) of each GPU in the minimum cut into two equal halves.

    `weight[i, j]` is the connectivity between GPUs i and j. The halves are equal because every
    round of the plan is a full permutation. Ties go to the first split in rank order.
    """
    weight = np.asarray(weight, dtype=float)
    P = len(weight)
    if weight.shape != (P, P) or not np.allclose(weight, weight.T) or np.any(weight < 0):
        raise ValueError("Expected a symmetric matrix of nonnegative weights")
    if P % 2 or not 2 <= P <= 16:
        raise ValueError("min_cut needs an even number of GPUs, at most 16")
    best = None
    for rest in itertools.combinations(range(1, P), P // 2 - 1):
        sides = np.ones(P, dtype=np.int32)
        sides[[0, *rest]] = 0
        cut = weight[sides == 0][:, sides == 1].sum()
        if best is None or cut < best[0] - 1e-9:
            best = cut, sides
    return best[1]


def pcie_weight(uuids):
    """Relative PCIe connectivity from NVML. It halves with every level a path climbs.

    These are levels, not bandwidths, and NVLink is not considered.
    """
    import pynvml

    pynvml.nvmlInit()
    try:
        gpus = [pynvml.nvmlDeviceGetHandleByUUID(u) for u in uuids]
        weight = np.zeros((len(gpus), len(gpus)))
        for i, j in itertools.permutations(range(len(gpus)), 2):
            level = pynvml.nvmlDeviceGetTopologyCommonAncestor(gpus[i], gpus[j])
            weight[i, j] = 2.0 ** -(level // 10)
        return weight
    finally:
        pynvml.nvmlShutdown()


@functools.lru_cache(None)
def group_sides(group):
    """min_cut_sides() of a process group. Collective on the first call only."""
    uuids = [None] * dist.get_world_size(group)
    own = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
    dist.all_gather_object(uuids, f"GPU-{own}", group=group)
    return min_cut_sides(pcie_weight(uuids))


def cut_capacities(weight, port=55., pair=55., socket=110.):
    """Advent EP8 directional GB/s, indexed by two disjoint rank masks.

    Model full-rate same-socket transfers and one shared cross-socket uplink
    per PCIe pair. The defaults are estimates. NVML supplies proximity only.
    """
    weight = np.asarray(weight, dtype=float)
    rates = np.array([port, pair, socket])
    if not np.all(np.isfinite(rates) & (rates > 0)):
        raise ValueError("Expected positive finite cut bandwidths")
    if weight.shape != (8, 8) or not np.allclose(weight, weight.T):
        raise ValueError("Recursive cuts require Advent's eight-GPU topology")
    remote = weight == weight[0, 1:].min()
    np.fill_diagonal(remote, False)
    side = remote[0]
    near = weight == weight[0, 1:].max()
    np.fill_diagonal(near, False)
    if (side.sum() != 4 or not np.array_equal(remote, side[:, None] != side)
            or not np.all(near.sum(1) == 1) or (near & remote).any()):
        raise ValueError("Expected two sockets with two PCIe pairs each")
    partners = np.argmax(near, axis=1)
    pair_id = np.minimum(np.arange(8), partners)
    caps = np.zeros((256, 256), dtype=np.float64)
    for width in (1, 2, 4):
        groups = [(sum(1 << i for i in g), g) for g in itertools.combinations(range(8), width)]
        for a, left in groups:
            for b, right in groups:
                if a & b or a >= b:
                    continue
                # Match within each socket up to its smaller endpoint count.
                # Excess senders on one socket must use the remote path.
                excess = sum(int(side[i]) for i in left) - sum(int(side[i]) for i in right)
                capacity = (width - abs(excess)) * port
                if excess:
                    sources = {pair_id[i] for i in left if side[i] == (excess > 0)}
                    sinks = {pair_id[i] for i in right if side[i] == (excess < 0)}
                    capacity += min(abs(excess) * port, min(len(sources), len(sinks)) * pair, socket)
                caps[a, b] = caps[b, a] = capacity
    return caps


@functools.lru_cache(None)
def group_cut_capacities(group):
    """Discover physical placement once per EP group, outside timed forwards."""
    import os

    uuids = [None] * dist.get_world_size(group)
    own = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
    dist.all_gather_object(uuids, f"GPU-{own}", group=group)
    rates = [float(os.getenv(f"CUT_{name}_GBPS", default))
             for name, default in (("PORT", 55), ("PAIR", 55), ("SOCKET", 110))]
    caps = cut_capacities(pcie_weight(uuids), *rates)
    if dist.get_rank(group) == 0:
        print("Recursive cut EP order", uuids, "port/pair/socket GB/s", rates, flush=True)
    return caps
