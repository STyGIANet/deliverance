"""Send each token once per GPU. Inference only.

A token routed to several experts on one GPU is one transferred row there. Every
(token, expert) pair is an assignment that reads its row by index. The owner sums the
weighted outputs of a row while returning it, so one row per (token, GPU) comes back.

U[src, dst] counts rows. It sets the matchings, transfer sizes and row offsets.
C[src, dst, segment, expert] counts assignments. It sets the GEMM tiles.
"""

import ctypes as ct
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

from .planner import host_plan
from .runtime import _UniqueArgs, check, current_tuning, group_tuning, pooled_grid, workspace

# Order of the four per-assignment lists. See unique.cuh.
WEIGHT, INDEX, MEMBER, END = range(4)


@dataclass
class UniquePack:
    """Rows are ordered by (destination, token), assignments by (destination, segment,
    expert, token). List entries are relative to their own segment, so a segment can be
    used as soon as it arrives."""

    tokens: torch.Tensor  # [rows] local token id of each transferred row
    unique: torch.Tensor  # [P] rows per destination
    counts: torch.Tensor  # [P, segments, E] assignments per expert
    lists: torch.Tensor  # [4, assignments] int32: weight bits, row, member, row end


@torch.no_grad()
def pack_unique(routing_map, probs, ep, rank, segments=1):
    """Pack a [tokens, experts] bool routing map. The local block stays one segment.

    A segment's MEMBER list holds its assignments grouped by row. Entry r of its END list
    is where the group of row r ends.
    """
    tokens, experts = routing_map.shape
    if experts % ep or probs.shape != routing_map.shape or routing_map.dtype != torch.bool:
        raise ValueError("Expected matching [tokens, experts] bool map and probabilities")
    n, device = experts // ep, routing_map.device
    if not tokens:
        none = torch.zeros(0, dtype=torch.int64, device=device)
        counts = none.new_zeros((ep, segments, n))
        return UniquePack(none, counts.sum((1, 2)), counts, none.int().view(4, 0))
    # Work in (destination, token, expert) order, which groups assignments by row.
    grid = routing_map.view(tokens, ep, n).transpose(0, 1).contiguous()
    uses = grid.sum(2)
    need = uses > 0
    unique = need.sum(1)
    position = need.cumsum(1) - 1
    row_dst, row_token = need.nonzero(as_tuple=True)
    dst, token, expert = grid.nonzero(as_tuple=True)

    parts = torch.full((ep,), segments, device=device)
    parts[rank] = 1
    row = position[dst, token]
    part = row * parts[dst] // unique[dst]
    group = (dst * segments + part) * n + expert
    size = ep * segments * n
    counts = group.new_zeros(size).index_add_(0, group, torch.ones_like(group))
    counts = counts.view(ep, segments, n)
    # A short key needs fewer radix passes. Stability keeps tokens ordered in a group.
    key = group.short() if size <= 2**15 else group.int()
    order = key.argsort(stable=True)

    # First row and first assignment of every segment.
    split = torch.arange(segments, device=device)
    row_start = -(-unique[:, None] * split // parts[:, None])
    work = counts.sum(2).flatten()
    work_start = (work.cumsum(0) - work).view(ep, segments)

    base = work_start[dst, part]
    lists = torch.zeros((4, len(order)), dtype=torch.int32, device=device)
    lists[WEIGHT] = probs[token[order], (dst * n + expert)[order]].float().view(torch.int32)
    lists[INDEX] = (row - row_start[dst, part])[order].int()
    # Entry i of the row-grouped order sits at place member[i] of the expert order.
    member = torch.empty_like(order)
    member[order] = torch.arange(len(order), device=device)
    lists[MEMBER] = (member - base).int()
    row_at = position[row_dst, row_token]
    row_part = row_at * parts[row_dst] // unique[row_dst]
    row_base = work_start[row_dst, row_part]
    slot = row_base + row_at - row_start[row_dst, row_part]
    lists[END, slot] = (uses[row_dst, row_token].cumsum(0) - row_base).int()
    return UniquePack(row_token, unique, counts, lists)


def segment_rows(unique, segments):
    """Rows per [src, dst, segment]. Off-diagonal pairs split evenly, local pairs do not."""
    unique = np.asarray(unique, dtype=np.int64)
    P = len(unique)
    stops = -(-unique[..., None] * np.arange(segments + 1) // segments)
    rows = np.diff(stops, axis=2)
    local = np.arange(P)
    rows[local, local] = 0
    rows[local, local, 0] = unique[local, local]
    return rows


def _offsets(size):
    """Offsets of every (src, dst, segment) block in its sender's and receiver's buffers."""
    P, _, S = size.shape
    send = size.reshape(P, P * S)
    send = (send.cumsum(1) - send).reshape(P, P, S)
    recv = size.transpose(1, 0, 2).reshape(P, P * S)
    recv = (recv.cumsum(1) - recv).reshape(P, P, S).transpose(1, 0, 2)
    return send, recv


def unique_plan(unique, counts, rank, order, tile):
    """Kernel plan: rounds, cumulative expert rows and tiles, then assignment offsets."""
    P, _, S, E = counts.shape
    counts = np.asarray(counts, dtype=np.int64)
    rows, work = segment_rows(unique, S), counts.sum(3)
    if np.any((rows > 0) != (work > 0)) or np.any(rows > work):
        raise ValueError("Inconsistent row and assignment counts")
    peak = int(max(work.sum((0, 2)).max(), work.sum((1, 2)).max(), 1))
    if peak >= 2**30:
        raise OverflowError("Assignment count exceeds the plan index range")
    # Round 0 is local. Round 1 + m * S + s is segment s of matching m.
    dst = np.concatenate(([rank], np.repeat(order[:, rank], S)))
    src = np.concatenate(([rank], np.repeat(np.argmax(order == rank, axis=1), S)))
    part = np.concatenate(([0], np.tile(np.arange(S), P - 1)))
    out, back = (rank, dst, part), (src, rank, part)
    send, recv = _offsets(rows)
    rounds = np.stack(
        (dst, src, send[out], recv[back], recv[out], send[back], rows[out], rows[back]), 1
    )
    c = counts[back]
    info = np.concatenate((c.cumsum(1), (-(-c // tile)).cumsum(1)), axis=1)
    send, recv = _offsets(work)
    assigned = np.stack((send[out], recv[back], recv[out], work[out], work[back]), 1)
    plan = np.concatenate((rounds.ravel(), info.ravel(), assigned.ravel()))
    return plan.astype(np.int32), peak


@torch.no_grad()
def exchange_counts(pack, group, ep):
    """Every rank gets U and C on the CPU."""
    mine = torch.cat((pack.unique, pack.counts.flatten())).int()
    table = mine.new_empty((ep, len(mine)))
    dist.all_gather_into_tensor(table, mine[None], group=group)
    table = table.cpu().numpy()
    return table[:, :ep], table[:, ep:].reshape(ep, *pack.counts.shape)


@dataclass
class UniqueRoute:
    """One layer's routing, ready to launch. Every rank must build it together."""

    pack: UniquePack
    unique: np.ndarray
    counts: np.ndarray
    order: np.ndarray
    plan: torch.Tensor
    peak: int
    tuning: tuple


def route_unique(routing_map, probs, group, tuning=None):
    ep, rank = dist.get_world_size(group), dist.get_rank(group)
    tuning = group_tuning(current_tuning() if tuning is None else tuning, ep)
    pack = pack_unique(routing_map, probs, ep, rank, tuning[4])
    unique, counts = exchange_counts(pack, group, ep)
    # The matchings come from distinct rows, through the same planner as the default path.
    order, _, _ = host_plan(unique, unique[..., None], rank, 1, (*tuning[:4], 1))
    plan, peak = unique_plan(unique, counts, rank, order, tuning[0])
    plan = torch.from_numpy(plan).pin_memory()
    return UniqueRoute(pack, unique, counts, order, plan, peak, tuning)


def execute_unique(d, x, route, weights):
    """Launch on the [tokens, H] input. Returns one summed row per transferred row.

    The result is borrowed from the symmetric buffer until the next launch. `d` caches the
    weight table, as in the default path.
    """
    from .execution import bind_weights

    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, *weights)):
        raise NotImplementedError("Sending a token once per GPU supports inference only")
    h, f, n = x.size(1), weights[-1].shape[-1], route.counts.shape[-1]
    if x.dtype != torch.bfloat16 or x.ndim != 2 or h % 128 or f % 64 or not h or not f:
        raise ValueError("Expected BF16 [tokens, H] with H%128=0 and F%64=0")
    tile, _, comm, lanes, segments = route.tuning
    if route.tuning[:2] != current_tuning()[:2]:
        raise ValueError("Per-layer transfer tuning must use the active GEMM specialization")
    if ((route.peak + 31) // 32 + n * segments) * max(h // 128, f // 64) + 65536 >= 2**31:
        raise OverflowError("GEMM tile count overflow")
    a = workspace(d.ep_group, h, f, route.peak, unique=True)
    grid = pooled_grid(a.lib, x.device)
    if grid <= (2 * comm + 1) * lanes:
        raise ValueError("Insufficient cooperative grid for layer transfer configuration")
    a.epoch += 1
    if a.epoch >= 2**32:
        raise OverflowError("Peer epochs exhausted")
    rows = x.index_select(0, route.pack.tokens)
    bind_weights(d, a, x, weights, n, h, f)
    table = a.plan_table(route.plan, x.device)
    a.clear_state(n, route.tuning, x.device)
    lists = route.pack.lists
    args = _UniqueArgs(
        *(
            v.data_ptr()
            for v in (a.peers, table, d._table, rows, lists, a.hidden, a.result, a.output, a.state)
        ),
        *(a.rank, a.cap, h, f, n, comm, a.epoch, 0, lanes, segments, 2, 0),
        lists.data_ptr(),
        lists.size(1),
    )
    check(a.lib.launch_pooled(a.stream.cuda_stream, grid, ct.byref(args)))
    d.persistent_runs = getattr(d, "persistent_runs", 0) + 1
    d.pooled_runs = getattr(d, "pooled_runs", 0) + 1
    return a.output[: len(rows)]


def reduce_tokens(rows, route, tokens):
    """Sum the at most P returned rows of each token on its home GPU."""
    out = rows.new_zeros((tokens, rows.size(1)))
    return out.index_add_(0, route.pack.tokens, rows)
