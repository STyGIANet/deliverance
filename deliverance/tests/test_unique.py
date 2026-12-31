"""Sending a token once per GPU must compute exactly what per-expert sending computes."""

import itertools
import os

import numpy as np
import pytest
import torch
import torch.distributed as dist

from deliverance.backend.unique import (
    DECOMPOSITIONS,
    END,
    INDEX,
    MEMBER,
    WEIGHT,
    NativePack,
    execute_unique,
    native_plan,
    pack_unique,
    reduce_tokens,
    route_unique,
    segment_rows,
    unique_plan,
)

P, E, H = 4, 3, 5


def routes(name):
    g = torch.Generator().manual_seed(7)
    if name == "empty":
        return torch.zeros(0, P * E, dtype=torch.bool)
    m = torch.zeros(1 if name == "one_token" else 97, P * E, dtype=torch.bool)
    if name == "one_gpu":  # Every token uses all experts of GPU 2.
        m[:, 2 * E : 3 * E] = True
    elif name == "no_duplicates":  # One expert on every GPU.
        m[:, ::E] = True
    else:
        m.scatter_(1, torch.rand(m.shape, generator=g).topk(4).indices, True)
    if name == "skewed":
        m[: len(m) // 2] = False
        m[: len(m) // 2, 0] = True
    return m


CASES = ("random", "skewed", "one_gpu", "no_duplicates", "one_token", "empty")


def expert(e, x):
    """Distinct and nonlinear per expert, and exact in float64 for small integers."""
    return x * x * (e + 1) + x * (e % 3) + e


def segments_of(pack, rank, segments):
    """Yield (dst, segment, tokens, expert of each assignment, lists) in buffer order."""
    unique = pack.unique[None].expand(P, P).numpy()
    row = work = 0
    for dst in range(P):
        # segment_rows() treats the diagonal as local, so read this rank's own line.
        rows = segment_rows(unique, segments)[rank, dst]
        for s in range(segments):
            count = pack.counts[dst, s]
            stop = work + int(count.sum())
            experts = dst * E + torch.arange(E).repeat_interleave(count)
            yield dst, s, pack.tokens[row : row + rows[s]], experts, pack.lists[:, work:stop]
            row, work = row + int(rows[s]), stop
    assert row == len(pack.tokens) and work == pack.lists.size(1)


def groups(lists, rows):
    """Assignments of each row, as the return path reads them."""
    ends = lists[END, :rows].tolist()
    return [lists[MEMBER, a:b].long() for a, b in zip([0, *ends[:-1]], ends)]


def exchange(x, packs, segments):
    """Dispatch, compute, sum and return for every rank in one process."""
    outputs = [torch.zeros_like(v) for v in x]
    for src, pack in enumerate(packs):
        for _, _, tokens, experts, lists in segments_of(pack, src, segments):
            received = x[src][tokens]
            y = received.new_empty((len(experts), H))
            weight = lists[WEIGHT].view(torch.float32).double()
            for a, e in enumerate(experts.tolist()):
                y[a] = weight[a] * expert(e, received[lists[INDEX, a]])
            for r, members in enumerate(groups(lists, len(tokens))):
                outputs[src][tokens[r]] += y[members].sum(0)
    return outputs


@pytest.mark.parametrize("segments", (1, 2, 4))
@pytest.mark.parametrize("name", CASES)
def test_matches_direct_sum(name, segments):
    g = torch.Generator().manual_seed(3)
    # Different ranks hold different routes, including empty ranks.
    maps = [routes(CASES[(CASES.index(name) + r) % len(CASES)]) for r in range(P)]
    x = [torch.randint(-9, 10, (len(m), H), generator=g).double() for m in maps]
    probs = [torch.randint(1, 256, m.shape, generator=g).double() / 256 for m in maps]
    packs = [pack_unique(m, p, P, r, segments) for r, (m, p) in enumerate(zip(maps, probs))]
    for got, v, m, p in zip(exchange(x, packs, segments), x, maps, probs):
        want = sum(expert(e, v) * (p * m)[:, e, None] for e in range(P * E))
        assert torch.equal(got, want)


@pytest.mark.parametrize("segments", (1, 2, 4))
@pytest.mark.parametrize("name", CASES)
def test_structure(name, segments):
    m, rank = routes(name), 1
    pack = pack_unique(m, torch.rand(m.shape), P, rank, segments)
    per_gpu = m.view(-1, P, E)
    assert torch.equal(pack.unique, per_gpu.any(2).sum(0))
    assert torch.equal(pack.counts.sum(1), per_gpu.sum(0))
    seen, sent = torch.zeros_like(m, dtype=torch.int64), torch.zeros(len(m), P)
    for dst, s, tokens, experts, lists in segments_of(pack, rank, segments):
        assert dst != rank or not s or not len(tokens)
        sent[tokens, dst] += 1
        index = lists[INDEX].long()
        seen[tokens[index], experts] += 1
        members = groups(lists, len(tokens))
        for r, a in enumerate(members):
            # The segment holds every expert this token needs on this GPU.
            assert len(a) == m[tokens[r], dst * E : (dst + 1) * E].sum() and (index[a] == r).all()
        if members:
            assert torch.equal(torch.cat(members).sort().values, torch.arange(len(experts)))
    assert torch.equal(seen, m.long())  # Every assignment exactly once.
    assert torch.equal(sent, per_gpu.any(2).float())  # One row per token and GPU.


@pytest.mark.parametrize("segments", (1, 2, 4))
def test_plan_offsets(segments):
    """Both ends of every segment agree, and buffers are filled exactly once."""
    maps = [routes(CASES[r]) for r in range(P)]
    packs = [pack_unique(m, m.float(), P, r, segments) for r, m in enumerate(maps)]
    unique = np.stack([p.unique.numpy() for p in packs])
    counts = np.stack([p.counts.numpy() for p in packs])
    order = np.stack([(np.arange(P) + k) % P for k in range(1, P)])
    tile, rounds = 32, 1 + (P - 1) * segments
    plans = [unique_plan(unique, counts, r, order, tile)[0] for r in range(P)]
    row = [p[: 8 * rounds].reshape(-1, 8) for p in plans]
    work = [p[-5 * rounds :].reshape(-1, 5) for p in plans]
    info = [p[8 * rounds : -5 * rounds].reshape(rounds, 2, E) for p in plans]
    for r in range(P):
        for start, size in ((row[r][:, 2], row[r][:, 6]), (row[r][:, 3], row[r][:, 7]),
                            (work[r][:, 0], work[r][:, 3]), (work[r][:, 1], work[r][:, 4])):
            used = np.concatenate([np.arange(a, a + n) for a, n in zip(start, size)])
            assert np.array_equal(np.sort(used), np.arange(size.sum()))
        assert np.array_equal(info[r][:, 0, -1], work[r][:, 4])
        for k in range(rounds):
            dst = row[r][k, 0]
            # The receiver of my round k stores it where I write it.
            assert row[dst][k, 1] == r and row[dst][k, 3] == row[r][k, 4]
            assert row[dst][k, 5] == row[r][k, 2] and row[dst][k, 7] == row[r][k, 6]
            assert work[dst][k, 1] == work[r][k, 2] and work[dst][k, 4] == work[r][k, 3]


def big_routes(name, tokens, rank, ep=8, n=16):
    """Mixes routes that cross, fill and leave empty the 128-token chunks."""
    m = gpu_routes(name, tokens, ep, n, rank)
    if name == "hot":
        m[130:420] = False  # Whole chunks without a token.
    return m


@pytest.mark.parametrize("segments", (1, 2, 4))
def test_native_plan(segments):
    """The C++ plan equals the numpy plan built on the default planner's matchings."""
    from deliverance.backend.planner import host_plan

    for name in ("random", "hot", "one_gpu", "uneven", "empty_rank"):
        maps = [big_routes(name, 300, r) for r in range(8)]
        packs = [pack_unique(m, m.float(), 8, r, segments) for r, m in enumerate(maps)]
        unique = np.stack([p.unique.numpy() for p in packs])
        counts = np.stack([p.counts.numpy() for p in packs])
        table = np.concatenate((unique, counts.reshape(8, -1)), 1).astype(np.int32)
        for rank, tile in ((0, 64), (5, 32)):
            want_order, _, _ = host_plan(unique, unique[..., None], rank, 1, (64, 4, 4, 4, 1))
            want, want_peak = unique_plan(unique, counts, rank, want_order, tile)
            order, plan, peak = native_plan(table, rank, 16, tile, segments)
            assert np.array_equal(order, want_order) and peak == want_peak
            assert np.array_equal(plan.numpy(), want)
            shift = np.stack([(np.arange(8) + k) % 8 for k in range(1, 8)])
            largest = np.take_along_axis(unique, shift.T, 1).max(0)
            by_size = shift[np.argsort(-largest, kind="stable")]
            for kind, want_order in (("round_robin_oblivious", shift), ("round_robin", by_size)):
                want, _ = unique_plan(unique, counts, rank, want_order, tile)
                order, plan, _ = native_plan(table, rank, 16, tile, segments, kind)
                assert np.array_equal(order, want_order)
                assert np.array_equal(plan.numpy(), want)
            gpus = np.array([0, 4, 1, 5, 2, 6, 3, 7])
            renumbered = np.empty_like(shift)
            renumbered[:, gpus] = gpus[shift]
            kind = "round_robin_oblivious"
            order, plan, _ = native_plan(table, rank, 16, tile, segments, kind, gpus)
            assert np.array_equal(order, renumbered)
            want, _ = unique_plan(unique, counts, rank, renumbered, tile)
            assert np.array_equal(plan.numpy(), want)
            with pytest.raises(ValueError, match="every rank once"):
                native_plan(table, rank, 16, tile, segments, kind, [0] * 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a GPU")
@pytest.mark.parametrize("segments", (1, 2, 4))
def test_native_pack(segments):
    for name in ("random", "hot", "one_gpu", "uneven", "empty_rank"):
        for tokens in (1, 127, 128, 129, 1000, 16384, 20000):
            for rank in (0, 1, 7):
                m = big_routes(name, tokens, rank).cuda()
                p = torch.rand(m.shape, device="cuda")
                want = pack_unique(m, p, 8, rank, segments)
                pack = NativePack(m, p, 8, rank, segments)
                rows, work = len(want.tokens), want.lists.size(1)
                row_token, lists = pack.lists(rows, work)
                case = (name, tokens, rank)
                line = torch.cat((want.unique, want.counts.flatten()))
                assert torch.equal(pack.line.long(), line), case
                assert torch.equal(row_token.long(), want.tokens), case
                assert torch.equal(lists[:END], want.lists[:END]), case
                used = want.lists[END] > 0  # Every row has at least one assignment.
                assert torch.equal(lists[END][used], want.lists[END][used]), case


def gpu_routes(name, tokens, ep, n, rank):
    g = torch.Generator().manual_seed(100 + rank)
    m = torch.zeros(tokens, ep * n, dtype=torch.bool)
    score = torch.rand(m.shape, generator=g)
    if name == "hot":  # Most tokens use one GPU heavily.
        score[: tokens * 3 // 4, 2 * n : 2 * n + 6] += 1
    elif name == "one_gpu":
        score[:, :n] += 1
    elif name == "uneven" and rank % 3 == 0:
        m, score = m[:1], score[:1]
    elif name == "empty_rank" and rank == 1:
        return m[:0]
    return m.scatter_(1, score.topk(8).indices, True)


@pytest.mark.skipif("RANK" not in os.environ, reason="Run with torch.distributed.run")
def test_kernel_matches_default():
    """The kernel must agree with today's kernel and with an FP32 sum of its rows."""
    from deliverance import Deliverance, configure_kernel, current_tuning

    if not dist.is_initialized():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    ep, rank, (h, f, n) = dist.get_world_size(), dist.get_rank(), (256, 128, 16)
    initial = current_tuning()
    g = torch.Generator(device="cuda").manual_seed(rank)
    scale = 1 / h**0.5
    w1 = (torch.randn(n, 2 * f, h, device="cuda", generator=g) * scale).bfloat16()
    w2 = (torch.randn(n, h, f, device="cuda", generator=g) * scale).bfloat16()
    failures, kinds = [], []
    for tuning in ((64, 4, 4, 4, 4), (64, 3, 8, 2, 2), (32, 4, 16, 1, 1), (32, 3, 3, 7, 4)):
        configure_kernel(tuning)
        for name in ("random", "hot", "one_gpu", "uneven", "empty_rank", "random"):
            m = gpu_routes(name, 700, ep, n, rank).cuda()
            p = torch.rand(m.shape, device="cuda", generator=g) * m
            x = torch.randn(len(m), h, device="cuda", generator=g).bfloat16()
            layer = Deliverance()
            with torch.inference_mode():
                kind = DECOMPOSITIONS[len(kinds) % len(DECOMPOSITIONS)]
                kinds.append(kind)
                route = route_unique(m, p, layer.ep_group, decomposition=kind)
                got = reduce_tokens(execute_unique(layer, x, route, (w1, w2)), route.tokens, len(m))
                expert_id, token = m.T.nonzero(as_tuple=True)
                counts = route.counts.sum(2)
                rows = layer(x[token], p[token, expert_id], w1, w2, counts)
                want = torch.zeros(len(m), h, device="cuda").index_add_(0, token, rows.float())
            error = (got.float() - want).norm() / want.norm().clamp_min(1e-7)
            # At most eight BF16 roundings separate the two sums.
            row_error = (got.float() - want).norm(dim=1) / want.norm(dim=1).clamp_min(1e-7)
            worst = row_error.max() if len(m) else error
            bad = torch.stack((error, worst)).nan_to_num(1e9)
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(tuning, name, "relative error %.1e, worst row %.1e" % tuple(bad.tolist()))
            if bad[0] > 5e-3 or bad[1] > 2e-2:
                failures.append((tuning, name, bad.tolist()))
    configure_kernel(initial)
    assert not failures, failures


@pytest.mark.skipif("RANK" not in os.environ, reason="Run with torch.distributed.run")
@pytest.mark.parametrize("method", ("stock", "bvn"))
def test_alltoall_matches_direct_sum(method):
    """The controls outside the kernel compute the exact sum. All values fit in FP32."""
    from types import SimpleNamespace

    from deliverance.controls import UniqueBvN
    from deliverance.unique_alltoall import UniqueAlltoAllDispatcher

    if not dist.is_initialized():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    ep, rank, h, n = dist.get_world_size(), dist.get_rank(), 128, 16
    d = object.__new__(UniqueBvN if method == "bvn" else UniqueAlltoAllDispatcher)
    d.ep_group, d.shared_experts, d.use_nccl_stream = dist.group.WORLD, None, False
    d.config = SimpleNamespace(moe_router_padding_for_quantization=False)
    d.ep_size, d.ep_rank = ep, rank
    d.dispatch_group = d.combine_group = dist.group.WORLD
    d.ep_global_ranks = list(range(ep))
    g = torch.Generator(device="cuda").manual_seed(rank)
    for name in ("random", "hot", "one_gpu", "uneven", "empty_rank"):
        m = gpu_routes(name, 700, ep, n, rank).cuda()
        p = torch.randint(1, 17, m.shape, device="cuda", generator=g) / 16 * m
        x = torch.randint(-9, 10, (len(m), 1, h), device="cuda", generator=g).float()
        with torch.inference_mode():
            sent = d.dispatch_preprocess(x, m, p)
            rows, count, weight = d.dispatch_postprocess(*d.token_dispatch(*sent))
            assert count.device.type == "cpu" and count.sum() == len(rows)
            e = (rank * n + torch.arange(n)).repeat_interleave(count).cuda()[:, None]
            y = weight[:, None] * (rows * rows * (e + 1) + rows * (e % 3) + e)
            got = d.combine_postprocess(d.token_combine(d.combine_preprocess(y)))
        want = sum(expert(e, x) * (p * m)[:, e, None, None] for e in range(ep * n))
        good = torch.tensor(int(torch.equal(got, want)), device="cuda")
        dist.all_reduce(good, op=dist.ReduceOp.MIN)
        assert good, name
        assert d.unique.sum() <= d.demand.sum()


def test_min_cut_sides():
    from deliverance.backend.topology import min_cut_sides

    # Two sockets of two switches of two GPUs, with the ranks in a scrambled order.
    gpus = np.array([5, 0, 3, 6, 1, 4, 7, 2])
    level = np.array([[int(a // 4 != b // 4) + int(a // 2 != b // 2) for b in gpus] for a in gpus])
    sides = min_cut_sides(2.0**-level * (gpus[:, None] != gpus))
    assert np.array_equal(sides, (gpus // 4) ^ (gpus[0] // 4))
    assert min_cut_sides(np.ones((2, 2))).tolist() == [0, 1]
    with pytest.raises(ValueError, match="even number"):
        min_cut_sides(np.ones((3, 3)))


def best_permutation(d, allowed):
    """Largest total over every permutation that uses allowed pairs only."""
    perms = np.array(list(itertools.permutations(range(len(d)))))
    ranks = np.arange(len(d))
    usable = allowed[ranks, perms].all(1)
    return d[ranks, perms].sum(1)[usable].max()


@pytest.mark.parametrize("sides", ([0, 0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 1, 0, 0, 1]))
def test_min_cut_plan(sides):
    """Each phase is a greedy max-weight decomposition of its own pairs, and the plan is valid."""
    sides, ranks = np.array(sides), np.arange(8)
    cross = sides[:, None] != sides
    for name in ("random", "hot", "one_gpu", "uneven", "empty_rank"):
        maps = [big_routes(name, 300, r) for r in range(8)]
        packs = [pack_unique(m, m.float(), 8, r, 2) for r, m in enumerate(maps)]
        unique = np.stack([p.unique.numpy() for p in packs])
        counts = np.stack([p.counts.numpy() for p in packs])
        table = np.concatenate((unique, counts.reshape(8, -1)), 1).astype(np.int32)
        for rank in range(8):
            order, plan, peak = native_plan(table, rank, 16, 64, 2, "min_cut", sides=sides)
            want, want_peak = unique_plan(unique, counts, rank, order, 64)
            assert np.array_equal(plan.numpy(), want) and peak == want_peak
            if rank:
                assert np.array_equal(order, first)  # Every rank must derive the same circuits.
            first = order
            mixed, plan, _ = native_plan(table, rank, 16, 64, 2, "min_cut_overlap", sides=sides)
            assert np.array_equal(mixed, order[[3, 0, 4, 1, 5, 2, 6]])
            want, _ = unique_plan(unique, counts, rank, mixed, 64)
            assert np.array_equal(plan.numpy(), want)
        assert np.array_equal(np.sort(order, 1), np.tile(ranks, (7, 1)))
        assert np.array_equal(np.sort(np.vstack((ranks, order)), 0), np.tile(ranks[:, None], 8))
        assert not cross[ranks, order[:3]].any() and cross[ranks, order[3:]].all()
        for phase, pairs in ((order[:3], ~cross & ~np.eye(8, dtype=bool)), (order[3:], cross)):
            largest = unique[ranks, phase].max(1)
            assert np.all(np.diff(largest) <= 0)
            # Greedy matchings come out by falling total weight, so sorting recovers their order.
            left = pairs.copy()
            for perm in phase[np.argsort(-unique[ranks, phase].sum(1), kind="stable")]:
                assert unique[ranks, perm].sum() == best_permutation(unique, left)
                left[ranks, perm] = False
            assert not left.any()
    with pytest.raises(ValueError, match="equal sides"):
        native_plan(table, 0, 16, 64, 2, "min_cut", sides=[0] * 8)


def test_skew_patterns():
    """Hot GPUs and sources leave nothing for the matchings to win. Pair skew does."""
    from deliverance.backend.planner import host_plan
    from deliverance.skew import demand_bias, lockstep, routing, skew

    ratio = {}
    for pattern in ("uniform", "hot_gpu", "hot_source", "pairs"):
        bias, share = demand_bias(pattern, 3, 8, 0)
        maps = [
            routing(bias[r], round(2000 * share[r]), 16, 8, torch.Generator().manual_seed(r))
            for r in range(8)
        ]
        assert all((m.sum(1) == 8).all() for m in maps)
        rows = np.stack([m.view(len(m), 8, 16).any(2).sum(0).numpy() for m in maps])
        assert min(skew(rows)) >= 1
        assert (max(skew(rows)) < 1.1) == (pattern == "uniform")
        best, _, _ = host_plan(rows, rows[..., None], 0, 1, (64, 4, 4, 4, 1))
        shift = [(np.arange(8) + k) % 8 for k in range(1, 8)]
        ratio[pattern] = lockstep(rows, shift) / lockstep(rows, best)
    assert ratio.pop("pairs") > 1.5 and max(ratio.values()) < 1.05, ratio
