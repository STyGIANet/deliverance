"""Full-model controls. All dispatch the same uncompressed assignment layout."""

import copy
import os

import numpy as np
import torch
import torch.distributed as dist

from deliverance.backend.topology import group_cut_capacities
from deliverance.methods import (
    BW_RECURSE, COMPUTE_SCHEDULES, CUT_RECURSE, MEGAKERNEL_METHODS, METHODS, UNIQUE_KERNELS,
)
from megatron.core.tensor_parallel import all_to_all
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from deliverance.integration import routed
from megatron.core.transformer.moe.token_dispatcher import (
    MoEDecomposedAlltoAllDispatcher as Base,
)
from megatron.core.transformer.moe.token_dispatcher import MoEDeliveranceDispatcher
from deliverance.unique_alltoall import UniqueAlltoAllDispatcher


class Eager(Base):
    def dispatch_compute_combine(self, x, p, experts, timing=None):
        if torch.is_grad_enabled():
            return routed(self, x, p, experts)
        return super().dispatch_compute_combine(x, p, experts, timing)


class BvN(Base):
    """Rank BvN only. No inter-server FAST rebalancing on this single node."""

    def _build_schedule_impl(self):
        self.plan = _bvn_plan(self.demand, self.ep_rank)
        self.recv_counts = self.demand[:, self.ep_rank].tolist()

    def dispatch_compute_combine(self, x, p, experts, timing=None):
        self._maybe_warm_up_p2p(timing)
        x, p = _BvnExchange.apply(self, self.plan, False, x, p)
        y = self._run_experts(experts, x, p, self.tokens_per_src_expert)
        return _BvnExchange.apply(self, self.plan, True, y.contiguous())[0]


class UniqueBvN(UniqueAlltoAllDispatcher):
    """BvN stages over distinct rows. The small assignment lists use one all-to-all."""

    def token_dispatch(self, rows, lists):
        self._maybe_warm_up_p2p()
        self.plan = _bvn_plan(self.unique, self.ep_rank)
        send, recv = self.demand[self.ep_rank].tolist(), self.demand[:, self.ep_rank].tolist()
        lists = all_to_all(self.ep_group, lists, recv, send, self.use_nccl_stream)
        return _BvnExchange.apply(self, self.plan, False, rows)[0], lists

    def token_combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        return _BvnExchange.apply(self, self.plan, True, hidden_states)[0]


def make_bank(layers, methods=METHODS):
    ep = dist.get_world_size()
    if not layers or not 2 <= ep <= 32:
        raise ValueError("Expected routed MoE layers on one peer group")
    pg = get_default_pg_collection()
    bank = {}
    for name in methods:
        cls = (
            MoEDeliveranceDispatcher
            if name in MEGAKERNEL_METHODS
            else {
                "stock": Base,
                "stock_unique": UniqueAlltoAllDispatcher,
                "bvn": BvN,
                "bvn_unique": UniqueBvN,
                "original_mw": Eager,
            }[name]
        )
        bank[name] = []
        for m in layers:
            c = copy.copy(m.config)
            if not (
                c.bf16
                and c.moe_router_dtype == "fp32"
                and c.moe_grouped_gemm
                and c.expert_model_parallel_size == ep
                and c.tensor_model_parallel_size == 1
                and c.num_moe_experts == ep * m.num_local_experts
            ):
                raise ValueError("Expected BF16 grouped EP, TP1 and FP32 routing")
            c.moe_token_dispatcher_type = (
                "deliverance"
                if name in MEGAKERNEL_METHODS
                else "decomposed_alltoall"
            )
            c.moe_decomposed_thresh = 2**62 if name.startswith("stock") else 0
            c.moe_decomposed_coalesce_tokens = 0
            c.moe_decomposed_decompose = "greedy_mw"
            c.moe_decomposed_order = "largest_first"
            d = cls(m.num_local_experts, m.local_expert_indices, c, pg)
            d.compute_schedule = COMPUTE_SCHEDULES.get(name, "static")
            d.cyclic = name == "cyclic"
            if name in (CUT_RECURSE, BW_RECURSE):
                d.bwrecurse = name == BW_RECURSE
                d.cut_caps = group_cut_capacities(d.ep_group)
            d.persistent_serial = name.endswith("_serial")
            if name in UNIQUE_KERNELS:
                d.unique_tokens = True
                d.decomposition = UNIQUE_KERNELS[name]
                if name.endswith("_renumbered"):
                    d.gpu_order = [int(i) for i in os.environ["DELIVERANCE_GPU_ORDER"].split(",")]
                d.compute_schedule = "queue"
            if name == "persistent_mw_fixed":
                d.persistent_policy = "fixed"
            bank[name].append(d)
    return bank


def bvn_stages(demand):
    """Integer, rank-level FAST schedule. Emit (permutation, real counts, width).

    Local rows bypass P2P. Pad deficits to the largest real port load without
    scaling any token counts. Remove virtual traffic before issuing transfers.
    """
    from scipy.optimize import linear_sum_assignment

    real = np.array(demand, dtype=np.int64, copy=True)
    if real.ndim != 2 or real.shape[0] != real.shape[1] or np.any(real < 0):
        raise ValueError("Expected square nonnegative token counts")
    np.fill_diagonal(real, 0)
    rows = real.sum(axis=1)
    cols = real.sum(axis=0)
    peak = max(rows.max(initial=0), cols.max(initial=0))
    balanced = real.copy()
    row_gap, col_gap = peak - rows, peak - cols
    i = j = 0
    while i < len(rows) and j < len(cols):
        pad = min(row_gap[i], col_gap[j])
        balanced[i, j] += pad
        row_gap[i] -= pad
        col_gap[j] -= pad
        i += int(row_gap[i] == 0)
        j += int(col_gap[j] == 0)

    stages = []
    while peak:
        src, dst = linear_sum_assignment(np.where(balanced > 0, 0.0, np.inf))
        width = int(balanced[src, dst].min())
        amounts = np.minimum(real[src, dst], width)
        stages.append((dst, amounts, width))
        balanced[src, dst] -= width
        real[src, dst] -= amounts
        peak -= width
    return stages


def _bvn_plan(counts, rank):
    """Build local flat-buffer slices once, including offsets for repeated peers."""

    sent, received = counts[rank], counts[:, rank]
    tx = sent.cumsum() - sent
    rx = received.cumsum() - received
    plan = []
    for perm, amounts, _ in bvn_stages(counts):
        dst, src = int(perm[rank]), perm.tolist().index(rank)
        ns, nr = int(amounts[rank]), int(amounts[src])
        if ns or nr:
            plan.append(
                (dst, slice(tx[dst], tx[dst] + ns), src, slice(rx[src], rx[src] + nr))
            )
            tx[dst] += ns
            rx[src] += nr
    # Self transfer is a local copy, including when EP traffic is entirely local.
    local = int(sent[rank])
    return (
        int(sent.sum()),
        int(received.sum()),
        slice(tx[rank], tx[rank] + local),
        slice(rx[rank], rx[rank] + local),
        plan,
    )


class _BvnExchange(torch.autograd.Function):
    """Apply the exact inverse of the saved staged exchange for its adjoint."""

    @staticmethod
    def exchange(dispatcher, plan, inverse, inputs):
        sent, received, own, local, stages = plan
        if inverse:
            sent, received, own, local = received, sent, local, own
        group = dispatcher.combine_group if inverse else dispatcher.dispatch_group
        outputs = tuple(x.new_empty((received, *x.shape[1:])) for x in inputs)
        for x, y in zip(inputs, outputs):
            y[local].copy_(x[own])
        for dst, tx, src, rx in stages:
            if inverse:
                dst, tx, src, rx = src, rx, dst, tx
            sends = [(dst, tuple(x[tx] for x in inputs))] if tx.stop > tx.start else []
            recvs = [(src, tuple(y[rx] for y in outputs))] if rx.stop > rx.start else []
            dispatcher._p2p(group, sends, recvs)
        return outputs

    @staticmethod
    def forward(ctx, dispatcher, plan, inverse, *inputs):
        ctx.dispatcher, ctx.plan, ctx.inverse = dispatcher, plan, inverse
        return _BvnExchange.exchange(dispatcher, plan, inverse, inputs)

    @staticmethod
    def backward(ctx, *grads):
        inputs = tuple(g.contiguous() for g in grads)
        restored = _BvnExchange.exchange(
            ctx.dispatcher, ctx.plan, not ctx.inverse, inputs
        )
        return None, None, None, *restored
