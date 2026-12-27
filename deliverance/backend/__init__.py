"""Public interface for pre-routed PyTorch MoE activations."""

import numpy as np
import torch
import torch.distributed as dist

from ..topology import pack_cuts
from .execution import execute
from .planner import prepare
from .runtime import P, configure_kernel, current_tuning

__all__ = ["Deliverance", "configure_kernel", "current_tuning"]


class Deliverance:
    """One EP8 MoE layer. All ranks must call in the same order with identical counts.

    Inputs are sorted by destination rank, then local expert. Each output row
    includes its router probability. The caller owns token permutation and reduction.
    """

    persistent_policy = "joint"

    def __init__(self, group=None, *, cuts=()):
        if not dist.is_initialized():
            raise RuntimeError(
                "Initialize torch.distributed before creating Deliverance"
            )
        self.ep_group = dist.group.WORLD if group is None else group
        if dist.get_world_size(self.ep_group) != P or dist.get_world_size() != P:
            raise ValueError("Deliverance requires a single EP8 group")
        self.ep_rank = dist.get_rank(self.ep_group)
        self.persistent_cuts = pack_cuts(tuple(cuts))
        if self.persistent_cuts:
            self.persistent_policy = "joint_cut"

    def __call__(self, x, probabilities, gate_up, down, counts):
        """Run BF16 SwiGLU with FP32 probabilities and CPU counts[src,dst,expert]."""
        if x.ndim != 2 or gate_up.ndim != 3 or down.ndim != 3:
            raise ValueError("Expected x[rows,H], gate_up[E,2F,H], down[E,H,F]")
        n, h, f = down.shape
        if not 1 <= n <= 65536 or x.shape[1] != h or gate_up.shape != (n, 2 * f, h):
            raise ValueError("Inconsistent expert count or projection shapes")
        if not x.is_cuda or x.device.index != torch.cuda.current_device():
            raise ValueError("Inputs must reside on the current CUDA device")
        if any(
            w.device != x.device or w.dtype != x.dtype or not w.is_contiguous()
            for w in (gate_up, down)
        ):
            raise ValueError(
                "Weights must be contiguous and match input device and dtype"
            )
        counts = np.asarray(counts)
        if (
            counts.shape != (P, P, n)
            or counts.dtype.kind not in "iu"
            or counts.min() < 0
            or counts.max() >= 2**30
        ):
            raise ValueError(
                "Expected nonnegative integer CPU counts[8,8,E] within the plan index range"
            )
        self.num_local_experts = n
        self.num_global_tokens_per_expert = np.ascontiguousarray(counts, dtype=np.int64)
        self.demand = self.num_global_tokens_per_expert.sum(axis=2)
        prepare(self)
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, probabilities, gate_up, down)
        ):
            from .backward import RoutedSwiGLU

            return RoutedSwiGLU.apply(self, x, probabilities, gate_up, down)
        return execute(self, x, probabilities, (gate_up, down))
