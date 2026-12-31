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

from .planner import _host_planner
from .runtime import (
    _PackArgs,
    _UniqueArgs,
    check,
    current_tuning,
    group_tuning,
    pack_library,
    pooled_grid,
    workspace,
)
from .topology import group_sides

# Order of the four per-assignment lists. See unique.cuh.
WEIGHT, INDEX, MEMBER, END = range(4)
# Same order as Decomposition in planner.cpp. The round-robin ones are evaluation controls.
DECOMPOSITIONS = (
    "max_weight",
    "round_robin",
    "round_robin_oblivious",
    "min_cut",
    "min_cut_overlap",
)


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
    """Readable reference for NativePack. The local block stays one segment.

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
    """Reference for native_plan(). Kernel plan: rounds, cumulative expert rows and tiles, then assignment offsets."""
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


class NativePack:
    """GPU packing in two steps, because list sizes are known only after counting.

    Gives the same rows, counts and lists as pack_unique(), with a few launches.
    """

    @torch.no_grad()
    def __init__(self, routing_map, probs, ep, rank, segments):
        tokens, experts = routing_map.shape
        if experts % ep or probs.shape != routing_map.shape or routing_map.dtype != torch.bool:
            raise ValueError("Expected matching [tokens, experts] bool map and probabilities")
        n, self.segments = experts // ep, segments
        # `line` is what ranks exchange: rows per GPU, then assignments per group.
        self.line = torch.zeros(ep + ep * segments * n, dtype=torch.int32, device="cuda")
        self.args = None
        if not tokens:
            return
        chunks = (tokens + 127) // 128
        sizes = (
            ep * (n + 1) * chunks,
            ep * (segments + 1) * (n + 1),
            ep * segments * n,
            ep * (segments + 1),
            ep,
        )
        scratch = self.line.new_empty(sum(sizes))
        # The arguments hold raw addresses, so keep every buffer until the lists exist.
        self.inputs = (routing_map.contiguous(), probs.float().contiguous(), scratch)
        tables = [v.data_ptr() for v in scratch.split(sizes)]
        self.args = _PackArgs(
            self.inputs[0].data_ptr(),
            self.inputs[1].data_ptr(),
            *tables,
            self.line.data_ptr(),
            None,
            None,
            0,
            *(tokens, ep, n, segments, rank, chunks),
        )
        self._run(pack_library().pack_counts)

    def _run(self, call):
        check(call(torch.cuda.current_stream().cuda_stream, ct.byref(self.args)))

    @torch.no_grad()
    def lists(self, rows, assignments):
        """Return row tokens and assignment lists. END slots past the rows are undefined."""
        row_token = self.line.new_empty(rows)
        lists = self.line.new_empty((4, assignments))
        if self.args is not None and rows:
            self.args.row_token = row_token.data_ptr()
            self.args.lists = lists.data_ptr()
            self.args.stride = assignments
            self._run(pack_library().pack_lists)
        return row_token, lists


def exchange_counts(pack, group):
    """Every rank gets the raw table, U [P, P] and C [P, P, segments, E] on the CPU."""
    ep = dist.get_world_size(group)
    table = pack.line.new_empty((ep, len(pack.line)))
    dist.all_gather_into_tensor(table, pack.line[None], group=group)
    table = np.ascontiguousarray(table.cpu().numpy())
    return table, table[:, :ep], table[:, ep:].reshape(ep, ep, pack.segments, -1)


@dataclass
class UniqueRoute:
    """One layer's routing, ready to launch. Every rank must build it together."""

    tokens: torch.Tensor  # See UniquePack.
    lists: torch.Tensor
    unique: np.ndarray  # [P, P]
    counts: np.ndarray  # [P, P, segments, E]
    order: np.ndarray
    plan: torch.Tensor
    peak: int
    tuning: tuple


def native_plan(
    table, rank, experts, tile, segments, decomposition="max_weight", gpu_order=None, sides=None
):
    """unique_plan() and its matchings in one native call. `table` is [P, line] int32.

    `gpu_order` renumbers the GPUs of the round-robin circuits, to fit them to a topology.
    `sides` is the half of each GPU for the min_cut ones. See topology.py.
    """
    P = len(table)
    if gpu_order is not None:
        gpu_order = np.array(gpu_order, dtype=np.int32)
        circuits = decomposition.startswith("round_robin")
        if not circuits or sorted(gpu_order.tolist()) != list(range(P)):
            raise ValueError("Expected round-robin and a GPU order that lists every rank once")
    layout = gpu_order
    if decomposition.startswith("min_cut"):
        layout = np.array(sides, dtype=np.int32)
        if layout.shape != (P,) or np.any(np.bincount(layout, minlength=2) != P // 2) or P % 2:
            raise ValueError("Expected two equal sides, numbered 0 and 1")
    order = np.empty((P - 1, P), dtype=np.int32)
    words = (1 + (P - 1) * segments) * (8 + 2 * experts + 5)
    plan = torch.empty(words, dtype=torch.int32, pin_memory=torch.cuda.is_available())
    kind = DECOMPOSITIONS.index(decomposition)
    peak = _host_planner(P).make_unique_plan(
        *(table.ctypes.data, rank, experts, tile, segments, kind),
        None if layout is None else layout.ctypes.data,
        *(order.ctypes.data, plan.data_ptr()),
    )
    if peak < 1:
        raise ValueError(f"Invalid EP routing or plan overflow ({peak})")
    return order, plan, peak


def route_unique(
    routing_map, probs, group, tuning=None, decomposition="max_weight", gpu_order=None
):
    ep, rank = dist.get_world_size(group), dist.get_rank(group)
    tuning = group_tuning(current_tuning() if tuning is None else tuning, ep)
    tile, segments, experts = tuning[0], tuning[4], routing_map.size(1) // ep
    pack = NativePack(routing_map, probs, ep, rank, segments)
    table, unique, counts = exchange_counts(pack, group)
    # The GPU writes the lists while the CPU plans.
    tokens, lists = pack.lists(int(unique[rank].sum()), int(counts[rank].sum()))
    sides = group_sides(group) if decomposition.startswith("min_cut") else None
    order, plan, peak = native_plan(
        table, rank, experts, tile, segments, decomposition, gpu_order, sides
    )
    return UniqueRoute(tokens, lists, unique, counts, order, plan, peak, tuning)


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
    rows = x.index_select(0, route.tokens)
    bind_weights(d, a, x, weights, n, h, f)
    table = a.plan_table(route.plan, x.device)
    a.clear_state(n, route.tuning, x.device)
    lists = route.lists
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


def reduce_tokens(rows, row_token, tokens):
    """Sum the at most P returned rows of each token on its home GPU."""
    out = rows.new_zeros((tokens, rows.size(1)))
    return out.index_add_(0, row_token, rows)
