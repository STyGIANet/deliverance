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
