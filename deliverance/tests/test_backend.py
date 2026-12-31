"""EP cooperative grid checks, including zero traffic, asymmetric tails and workspace changes."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from deliverance import Deliverance
from megatron.core.transformer.moe.decomposition import (
    greedy_maxweight_decompose,
    order_largest_first,
)
from deliverance.backend.execution import execute
from deliverance.backend.planner import make_plan


def cases(ep=8):
    rng = np.random.default_rng(483)
    ragged = rng.integers(0, 13, size=(ep, ep, 3))
    ragged[0, 1, 2] = 65
    ragged[1, 0, 0] = 63
    ragged[-1, :, 1] = 0
    local = np.zeros_like(ragged)
    local[np.arange(ep), np.arange(ep), 1] = 1
    hot = np.zeros_like(ragged)
    hot[:, min(3, ep - 1), 2] = 129
    return [local, ragged, hot, np.zeros_like(hot), ragged]


def schedule(demand):
    return order_largest_first(greedy_maxweight_decompose(demand), demand)


def test_decomposition_forbids_reusing_an_edge_even_when_other_edges_are_heavy():
    # max(weight) + 1 used to let the solver choose a forbidden pair.
    demand = np.array(
        [
            [4, 10, 8, 10, 1, 6],
            [9, 8, 7, 1, 7, 9],
            [1, 1, 7, 8, 6, 0],
            [6, 9, 4, 7, 9, 8],
            [4, 9, 6, 0, 0, 4],
            [0, 10, 4, 6, 4, 5],
        ]
    )
    order = np.vstack([np.arange(6), *greedy_maxweight_decompose(demand)])
    expected = np.tile(np.arange(6), (6, 1))
    np.testing.assert_array_equal(np.sort(order, axis=1), expected)
    np.testing.assert_array_equal(np.sort(order, axis=0), expected.T)


def test_addresses():
    for counts in cases():
        d = counts.sum(2)
        order = schedule(d)
        plans = [
            make_plan(d, counts[:, r], r, order)[0][:64].reshape(8, 8) for r in range(8)
        ]
        for rank, plan in enumerate(plans):
            for m in (32, 64):
                packed, _ = make_plan(d, counts[:, rank], rank, order, tile_rows=m)
                prefixes = packed[64:].reshape(8, 2, -1)
                rows = counts[plan[:, 1], rank]
                np.testing.assert_array_equal(prefixes[:, 0], rows.cumsum(1))
                np.testing.assert_array_equal(
                    prefixes[:, 1], ((rows + m - 1) // m).cumsum(1)
                )
            for k, (dst, src, tx, rx, dest, back, ns, nr) in enumerate(plan):
                assert plans[dst][k, 1] == rank and plans[src][k, 0] == rank
                assert dest == plans[dst][k, 3] and back == plans[src][k, 2]
                assert ns == plans[dst][k, 7] and nr == plans[src][k, 6]
                assert tx == d[rank, :dst].sum() and rx == d[:src, rank].sum()


def test_segmented_addresses():
    for counts in cases():
        d = counts.sum(2)
        order = schedule(d)
        for segments in (2, 4):
            size = 1 + 7 * segments
            plans = []
            for rank in range(8):
                data, _ = make_plan(
                    d,
                    counts[:, rank],
                    rank,
                    order,
                    outgoing=counts[rank],
                    segments=segments,
                    tile_rows=64,
                )
                plan = data[: 8 * size].reshape(size, 8)
                ends = data[8 * size :].reshape(size, 2, -1)
                np.testing.assert_array_equal(ends[:, 0, -1], plan[:, 7])
                np.testing.assert_array_equal(
                    np.bincount(plan[:, 0], weights=plan[:, 6], minlength=8), d[rank]
                )
                assert ends[:, 1, -1].sum() == ((counts[:, rank] + 63) // 64).sum()
                plans.append(plan)
            for rank, plan in enumerate(plans):
                for k, (dst, src, tx, rx, dest, back, ns, nr) in enumerate(plan):
                    assert (dest, ns) == tuple(plans[dst][k, [3, 7]])
                    assert (back, nr) == tuple(plans[src][k, [2, 6]])
                for offset, length, total in (
                    (2, 6, d[rank].sum()),
                    (3, 7, d[:, rank].sum()),
                ):
                    intervals = sorted(
                        (r[offset], r[offset] + r[length]) for r in plan if r[length]
                    )
                    cursor = 0
                    for start, end in intervals:
                        assert start == cursor
                        cursor = end
                    assert cursor == total


def test_compact_tile_counters():
    """Check CUDA's counter mapping against segmented plans in arbitrary receive order."""
    from deliverance.backend.planner import host_plan
    from deliverance.backend.runtime import state_words

    rng = np.random.default_rng(104)
    for counts in cases() + [
        rng.choice([0, 1, 31, 32, 33, 63, 64, 65, 377], (8, 8, n)) for n in (1, 16, 33)
    ]:
        demand = counts.sum(2)
        experts = counts.shape[-1]
        for rank in range(8):
            for segments in (1, 2, 4):
                for m in (32, 64):
                    _, packed, peak = host_plan(
                        demand, counts, rank, experts, (m, 3, 4, 4, segments)
                    )
                    num = 1 + 7 * segments
                    plan = packed[: 8 * num].numpy().reshape(num, 8)
                    info = packed[8 * num :].numpy().reshape(num, 2, -1)
                    used = set()
                    for k in rng.permutation(num):
                        src, rx = plan[k, [1, 3]]
                        ends, tiles = info[k]
                        start = 0
                        for e, end in enumerate(ends):
                            for row in range(rx + start, rx + end, m):
                                tile = row // m + src * experts + e
                                assert tile not in used
                                assert 116 + 2 * tile + 1 < state_words(
                                    peak, m, experts, len(demand)
                                )
                                used.add(tile)
                            start = end
                    assert len(used) == info[:, 1, -1].sum()


def test_independent_peer_queues():
    """Each dispatch stripe maps to exactly one receive and one inverse return."""
    rng = np.random.default_rng(413)
    for segments in (1, 2, 4):
        for lanes in range(1, 8):
            for stripes in (1, 4, 8, 16):
                send_order = rng.permutation(7)
                returns = rng.permutation(7 * segments)
                initial = lanes * stripes
                sent, returned = [], []
                # Each CTA starts with its ID. Later claims come from atomic tickets.
                for job in range(initial):
                    m, stripe = divmod(job, stripes)
                    sent.extend(
                        (send_order[m] * segments + s, stripe) for s in range(segments)
                    )
                    returned.append((returns[m], stripe))
                for ticket in rng.permutation(7 * stripes - initial):
                    m, stripe = divmod(initial + ticket, stripes)
                    sent.extend(
                        (send_order[m] * segments + s, stripe) for s in range(segments)
                    )
                for ticket in rng.permutation(7 * segments * stripes - initial):
                    m, stripe = divmod(ticket, stripes)
                    returned.append((returns[lanes + m], stripe))
                expected = [(s, t) for s in range(7 * segments) for t in range(stripes)]
                assert sorted(sent) == sorted(returned) == expected


def test_cyclic_ep_planner():
    from deliverance.backend.planner import host_plan

    for ep in (2, 4, 8, 16):
        counts = np.random.default_rng(42).integers(0, 64, (ep, ep, 4))
        demand = counts.sum(2)
        ranks = np.arange(ep)
        shifts = [(ranks + r) % ep for r in range(1, ep)]
        expected = sorted(shifts, key=lambda dst: -demand[ranks, dst].max())
        for rank in ranks:
            order, _, _ = host_plan(
                demand, counts, rank, 4, (64, 4, 4, 4, 2), tiled=True, cyclic=True
            )
            np.testing.assert_array_equal(order, expected)


def test_native_ep8_planner():
    from deliverance.backend.planner import host_plan

    rng = np.random.default_rng(6235)
    for counts in cases() + [
        rng.integers(0, 2, (8, 8, 16)),
        rng.integers(0, 8192, (8, 8, 33)),
    ]:
        demand = counts.sum(2)
        order = schedule(demand)
        for rank in range(8):
            for tile in (32, 64):
                for segments in (1, 2, 4):
                    actual, packed, peak = host_plan(
                        demand,
                        counts,
                        rank,
                        counts.shape[2],
                        (tile, 3, 4, 4, segments),
                    )
                    expected, size = make_plan(
                        demand,
                        counts[:, rank],
                        rank,
                        order,
                        tile,
                        outgoing=counts[rank],
                        segments=segments,
                    )
                    np.testing.assert_array_equal(actual, order)
                    np.testing.assert_array_equal(packed.numpy(), expected)
                    assert peak == size


def _snapshot(meta, x, f, *, clone):
    """Copy first-pass diagnostics on the launch stream before arena reuse."""
    from deliverance.backend.runtime import workspace

    h = x.size(1)
    arena = workspace(meta.ep_group, h, f, 1)
    payload = arena.buf[arena.header:]
    nbytes = arena.cap * h * 2
    n = int(meta.demand[:, meta.ep_rank].sum())
    data = (
        payload[:nbytes].view(x.dtype).view(-1, h)[:n],
        payload[2 * nbytes :].view(torch.float32)[:n],
        arena.hidden[:n],
        arena.result[:n],
    )
    return tuple(t.clone() for t in data) if clone else data


def _inspect_replay(meta, x, p, first, last, a, b):
    """Collectively localize a bad replay, including a failure only on the first pass."""
    r = meta.ep_rank
    send = meta.demand[r].tolist()
    recv = meta.demand[:, r].tolist()

    def exchange(data, splits, sizes):
        result = data.new_empty((sum(sizes), *data.shape[1:]))
        dist.all_to_all_single(
            result, data.contiguous(), sizes, splits, group=meta.ep_group
        )
        return result

    def mask(sizes):
        return (
            torch.arange(len(sizes), device=x.device).repeat_interleave(
                torch.tensor(sizes, device=x.device), output_size=sum(sizes)
            )
            != r
        )

    src, dst = mask(recv), mask(send)
    rx, rp = exchange(x, send, recv), exchange(p, send, recv)

    # The diagonal bypasses peer memory and writes directly to output.
    def differences(left, right):
        return (
            (
                left.contiguous().view(torch.uint8)
                != right.contiguous().view(torch.uint8)
            )
            .sum()
            .item()
        )

    for label, data, output in (("first", first, a), ("replay", last, b)):
        inputs, scores, hidden, result = data
        returned = exchange(result, recv, send)
        diffs = {
            "dispatch": differences(inputs[src], rx[src]),
            "scores": differences(scores[src], rp[src]),
            "return": differences(output[dst], returned[dst]),
        }
        if label == "replay":
            diffs["fc1_vs_first"] = differences(hidden, first[2])
            diffs["remote_fc2_vs_first"] = differences(result[src], first[3][src])
        print(f"EP rank={r} {label} buffer byte differences {diffs}", flush=True)


@torch.no_grad()
def test_persistent_replay():
    if not dist.is_initialized() or dist.get_world_size() < 2:
        import pytest

        pytest.skip("Requires an initialized multi-rank EP group")
    rank = dist.get_rank()
    ep = dist.get_world_size()
    h, f = 256, 192
    generator = torch.Generator(device="cuda").manual_seed(32)

    def tensor(*shape):
        return (torch.randn(*shape, generator=generator, device="cuda") / 16).bfloat16()

    w1, w2 = tensor(ep, 3, 2 * f, h), tensor(ep, 3, h, f)
    weights = tuple(w1[rank].unbind()) + tuple(w2[rank].unbind())
    layer = Deliverance()
    names = ("local", "ragged", "hot", "empty", "ragged-after-empty")
    for name, counts in zip(names, cases(ep), strict=True):
        d = counts.sum(2)
        meta = SimpleNamespace(
            ep_group=dist.group.WORLD,
            ep_rank=rank,
            num_local_experts=3,
            demand=d,
            tokens_per_src_expert=counts[:, rank],
            num_global_tokens_per_expert=counts,
            schedule=schedule(d),
        )
        from deliverance.backend.planner import prepare

        prepare(meta)
        rows = int(d[rank].sum())
        x = tensor(rows, h)
        x.add_(rank / 32)
        p = torch.linspace(0, 1, rows, device="cuda")
        expected = torch.empty_like(x)
        start = 0
        for peer in range(ep):
            for expert, count in enumerate(counts[rank, peer]):
                sl = slice(start, start + count)
                start += count
                if count:
                    z = (x[sl].float() @ w1[peer, expert].float().T).bfloat16().float()
                    gate, up = z.chunk(2, dim=-1)
                    act = (torch.nn.functional.silu(gate) * up * p[sl, None]).bfloat16()
                    expected[sl] = (act.float() @ w2[peer, expert].float().T).bfloat16()
        a = execute(meta, x, p, weights)
        first = _snapshot(meta, x, f, clone=True)
        intervening = execute(meta, -x, p, weights)
        # Also stress reuse without any diagnostic copies between these three launches.
        middle = execute(meta, x, p, weights)
        execute(meta, -x, p, weights)
        b = execute(meta, x, p, weights)
        # Change the ordering between launches without clearing the peer arena.
        # Every policy must preserve the original assignment and output bits.
        from deliverance.backend.runtime import POLICIES

        policy_mismatch = torch.zeros((), device="cuda", dtype=torch.int32)
        packaged = layer(x, p, w1[rank], w2[rank], counts)
        policy_mismatch += (
            (packaged.view(torch.int16) != a.view(torch.int16)).sum().int()
        )
        meta.compute_schedule = "queue"
        meta.persistent_policy = "joint"
        prepare(meta)
        for data, reference in ((x, a), (-x, intervening), (x, a)):
            result = execute(meta, data, p, weights)
            policy_mismatch += (result.view(torch.int16) != reference.view(torch.int16)).sum().int()
        assert meta.pooled_runs == 3
        meta.compute_schedule = "static"
        for policy in POLICIES[1:]:
            meta.persistent_policy = policy
            prepare(meta)
            for data, reference in ((-x, intervening), (x, a)):
                result = execute(meta, data, p, weights)
                policy_mismatch += (
                    (result.view(torch.int16) != reference.view(torch.int16))
                    .sum()
                    .int()
                )
            meta.persistent_serial = True
            serialized = execute(meta, x, p, weights)
            policy_mismatch += (
                (serialized.view(torch.int16) != a.view(torch.int16)).sum().int()
            )
            meta.persistent_serial = False
        # Reuse the same plan allocation with different offsets and queue
        # orders across stream handoffs. Borrow only until the immediate copy.
        alternate = torch.cuda.Stream()
        alternate.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(alternate):
            meta.persistent_policy = "joint"
            prepare(meta)
            borrowed = execute(meta, -x, p, weights, borrow_output=True)
            saved = borrowed.clone()
        meta.persistent_policy = "fixed"
        prepare(meta)
        restored = execute(meta, x, p, weights)
        # The workspace handoff orders the clone on the previous stream.
        saved.record_stream(torch.cuda.current_stream())
        policy_mismatch += (
            (saved.view(torch.int16) != intervening.view(torch.int16)).sum().int()
        )
        policy_mismatch += (
            (restored.view(torch.int16) != a.view(torch.int16)).sum().int()
        )
        dist.all_reduce(policy_mismatch)
        if policy_mismatch.item():
            raise AssertionError(
                f"{name} policy replay mismatch across ranks {policy_mismatch}"
            )
        scale = expected.float().norm().clamp_min(1e-8)
        errors = [(y.float() - expected.float()).norm() / scale for y in (a, middle, b)]
        different = a.view(torch.int16) != b.view(torch.int16)
        different |= middle.view(torch.int16) != b.view(torch.int16)
        checks = torch.stack([*errors, different.sum().float()])
        dist.all_reduce(checks, op=dist.ReduceOp.MAX)
        if not (checks[:3].max().item() < 0.01 and checks[3].item() == 0):
            if different.any().item() or not (torch.stack(errors).max().item() < 0.01):
                idx = different.nonzero()
                stale = (
                    different & (b.view(torch.int16) == intervening.view(torch.int16))
                ).sum()
                print(
                    f"EP {name} rank={rank} relative_l2={[v.item() for v in errors]} "
                    f"changed={len(idx)} rows={idx[:, 0].unique()[:16].tolist()} "
                    f"first_coordinates={idx[:6].tolist()} matches_intervening={stale.item()}",
                    flush=True,
                )
            last = _snapshot(meta, x, f, clone=False)
            _inspect_replay(meta, x, p, first, last, a, b)
            dist.barrier()
            raise AssertionError(
                f"{name} max across ranks [L2 first, middle, last, changed] {checks}"
            )


def test_joint_calibration(tmp_path, monkeypatch):
    """Only transfer settings vary by layer. The fixed-order control stays separate."""
    import json
    from unittest.mock import patch
    import deliverance.calibration as f
    from deliverance.methods import METHODS
    from deliverance.backend.runtime import _TUNING
    from megatron.core.transformer.moe.token_dispatcher import MoEDeliveranceDispatcher

    layers = [torch.nn.Identity() for _ in range(4)]

    def bank(layers, methods=METHODS):
        result = {
            m: [object.__new__(MoEDeliveranceDispatcher) for _ in layers]
            for m in methods
        }
        for d in result.get("persistent_mw", []):
            d.num_global_tokens_per_expert = cases(4)[1]
            d.demand = d.num_global_tokens_per_expert.sum(2)
        for d in result.get("persistent_mw_fixed", []):
            d.persistent_policy = "fixed"
        return result

    b = bank(layers)
    assert MoEDeliveranceDispatcher.persistent_policy == "joint"
    assert MoEDeliveranceDispatcher.compute_schedule == "queue"
    class Event:
        def __init__(self, enable_timing):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return self.ms

    tensor = torch.tensor
    with (
        patch.object(f, "make_bank", bank),
        patch.object(f.dist, "get_rank", lambda: 0),
        patch.object(f.dist, "all_reduce", lambda *args, **kw: None),
        patch.object(torch.cuda, "synchronize", lambda: None),
        patch.object(torch.cuda, "Event", Event),
        patch.object(torch, "tensor", lambda a, device: tensor(a)),
    ):
        out = tmp_path
        candidates = [_TUNING, (*_TUNING[:2], 4, 4, 1 if _TUNING[-1] == 4 else 4)]
        (out / "tuning.json").write_text(
            json.dumps(dict(candidates=[dict(config=x) for x in candidates]))
        )
        c = f.Calibration(layers, b, out)
        monkeypatch.setattr(
            f, "tune", lambda *args: json.loads((out / "tuning.json").read_text())
        )
        c.begin()
        for l in layers:
            l(torch.ones(1))
        c.finish()
        while c.active:
            c.begin()
            rep, key = c.jobs[c.step]
            for i, l in enumerate(layers):
                l(0)
                assert c.phase == "transfer"
                assert l.token_dispatcher.persistent_policy == "joint"
                assert l.token_dispatcher.persistent_tuning == key
                c.events[-1][0].ms = 1.0 + (
                    c.configs[i % len(c.configs)] != key
                    if rep >= 0
                    else key == c.configs[0]
                )
            c.finish()
        assert np.load(out / "expert_counts.npz")["counts"].shape == (4, 4, 4, 3)
        assert len((out / "tile_bounds.tsv").read_text().splitlines()) == 5
        assert not (out / "policy.json").exists()
        assert json.loads((out / "transfer.json").read_text())["policy"] == "joint"
        for name in ("deliverance", "persistent_mw", "persistent_mw_serial", "persistent_mw_fixed"):
            for i, d in enumerate(b[name]):
                assert d.persistent_policy == (
                    "fixed" if name.endswith("_fixed") else "joint"
                )
                assert d.persistent_tuning == candidates[i % 2]
        assert all(not l._forward_hooks and not l._forward_pre_hooks for l in layers)


def test_joint_tiled_layout():
    """Check both endpoints, expert offsets, tile boundaries and balanced tile counts."""
    from deliverance.backend.planner import host_plan

    rng = np.random.default_rng(9801)
    for counts in cases() + [rng.integers(0, 8193, (8, 8, n)) for n in (1, 5, 16, 33)]:
        d = counts.sum(2)
        n = counts.shape[2]
        for m in (32, 64):
            for seg in (1, 2, 4):
                size = 1 + 7 * seg
                plans = []
                for rank in range(8):
                    _, packed, _ = host_plan(
                        d,
                        counts,
                        rank,
                        n,
                        (m, 3, 4, 4, seg),
                        tiled=True,
                    )
                    plan = packed[: 8 * size].numpy().reshape(size, 8)
                    meta = packed[8 * size :].numpy().reshape(size, 2, n)
                    ends = np.diff(meta[:, 0], axis=1, prepend=0)
                    np.testing.assert_array_equal(
                        meta[:, 1], ((ends + m - 1) // m).cumsum(1)
                    )
                    np.testing.assert_array_equal(meta[:, 0, -1], plan[:, 7])
                    for src in range(8):
                        idx = plan[:, 1] == src
                        np.testing.assert_array_equal(
                            ends[idx].sum(0), counts[src, rank]
                        )
                        orig = ((counts[src, rank] + m - 1) // m).sum()
                        assert (
                            np.ptp(meta[idx, 1, -1]) <= 1
                            and meta[idx, 1, -1].sum() == orig
                        )
                        boundary = ends[idx].cumsum(0)
                        assert np.all(
                            (boundary == counts[src, rank]) | (boundary % m == 0)
                        )
                        offsets = plan[idx, 3]
                        assert offsets[0] == d[:src, rank].sum()
                        np.testing.assert_array_equal(
                            np.diff(offsets), plan[idx, 7][:-1]
                        )
                    plans.append(plan)
                for rank, plan in enumerate(plans):
                    for k, (dst, src, tx, rx, dest, back, ns, nr) in enumerate(plan):
                        assert (rank, dest, tx, ns) == tuple(
                            plans[dst][k, [1, 3, 5, 7]]
                        )
                        assert (rank, back, rx, nr) == tuple(
                            plans[src][k, [0, 2, 4, 6]]
                        )


def test_deliverance_backend_contract():
    import pytest

    from megatron.core.transformer.transformer_config import TransformerConfig

    params = dict(
        num_layers=1,
        hidden_size=2048,
        num_attention_heads=32,
        num_query_groups=4,
        moe_ffn_hidden_size=768,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        expert_model_parallel_size=8,
        num_moe_experts=128,
        moe_router_topk=8,
        moe_router_dtype="fp32",
        moe_grouped_gemm=True,
        gradient_accumulation_fusion=False,
        moe_token_dispatcher_type="deliverance",
    )
    for hidden, ffn, heads in [(2048, 768, 32), (4096, 1536, 64)]:
        config = TransformerConfig(
            **(
                params
                | dict(
                    hidden_size=hidden,
                    moe_ffn_hidden_size=ffn,
                    num_attention_heads=heads,
                )
            )
        )
        assert config.moe_token_dispatcher_type == "deliverance"
    for ep in (2, 4, 8, 16):
        TransformerConfig(**(params | dict(expert_model_parallel_size=ep)))
    for override in [
        dict(expert_model_parallel_size=1),
        dict(moe_grouped_gemm=False),
        dict(add_bias_linear=True),
        dict(moe_decomposed_coalesce_tokens=128),
    ]:
        with pytest.raises(ValueError, match="Deliverance"):
            TransformerConfig(**(params | override))


def test_deliverance_package_contract(monkeypatch):
    import pytest
    from deliverance import current_tuning
    from deliverance.backend import runtime

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(dist, "get_rank", lambda group: 2)
    layer = Deliverance(group=object())
    assert layer.persistent_policy == "joint"
    assert layer.compute_schedule == "queue"
    assert Deliverance(group=object(), compute_schedule="static").compute_schedule == "static"
    with pytest.raises(ValueError, match="compute scheduling"):
        Deliverance(group=object(), compute_schedule="invalid")
    assert layer.ep_rank == 2
    monkeypatch.setattr(runtime, "_TUNING", (32, 3, 4, 4, 2))
    assert current_tuning() == (32, 3, 4, 4, 2)
    with pytest.raises(ValueError, match="projection shapes"):
        layer(
            torch.empty(2, 128),
            torch.empty(2),
            torch.empty(3, 64, 128),
            torch.empty(3, 128, 64),
            np.zeros((8, 8, 3), dtype=np.int64),
        )
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    assert Deliverance().ep_size == 4
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    with pytest.raises(ValueError, match="peer group"):
        Deliverance()


def _reference_rows(x, p, w1, w2, counts):
    """Independent BF16 reference. counts and weights are flattened in peer/expert order."""
    outputs = []
    for rows, scores, first, second in zip(
        x.split(counts), p.split(counts), w1, w2, strict=True
    ):
        gate, up = (rows @ first.T).float().chunk(2, dim=1)
        hidden = torch.nn.functional.silu(gate) * up * scores.reshape(-1, 1)
        outputs.append(hidden.bfloat16() @ second.T)
    return torch.cat(outputs)


def test_training_plan():
    """Each incoming assignment must own exactly one expert-major saved row."""
    from deliverance.backend.execution import training_plan
    from deliverance.backend.planner import host_plan

    for counts in cases():
        for rank in range(8):
            for segments in (1, 2, 4):
                for tiled in (False, True):
                    for m in (32, 64):
                        _, plan, _ = host_plan(
                            counts.sum(2),
                            counts,
                            rank,
                            3,
                            (m, 3, 4, 4, segments),
                            tiled=tiled,
                        )
                        extended, rows = training_plan(plan, 3, segments, len(counts))
                        assert rows == counts[:, rank].sum()
                        torch.testing.assert_close(extended[: len(plan)], plan)
                        num = 1 + 7 * segments
                        rounds = plan.numpy()[: num * 8].reshape(num, 8)
                        ends = plan.numpy()[num * 8 :].reshape(num, 2, 3)[:, 0]
                        bases = extended.numpy()[len(plan) : -3].reshape(num, 3)
                        np.testing.assert_array_equal(
                            extended[-3:].numpy(), counts[:, rank].sum(0).cumsum()
                        )
                        expected = np.repeat(
                            np.tile(np.arange(3), 8), counts[:, rank].ravel()
                        )
                        saved = np.full(rows, -1, dtype=np.int32)
                        for k, info in enumerate(rounds):
                            offset = 0
                            for e, end in enumerate(ends[k]):
                                dst = bases[k, e]
                                size = end - offset
                                assert (saved[dst : dst + size] == -1).all()
                                saved[dst : dst + size] = expected[
                                    info[3] + offset : info[3] + end
                                ]
                                offset = end
                        np.testing.assert_array_equal(saved, np.sort(expected))


def test_training_saved_derivatives():
    """Check saved forward Jacobians and BF16 GEMM layouts against PyTorch autograd."""
    rng = torch.Generator().manual_seed(42)
    for rows in (0, 1, 37, 129):
        x, w1, w2 = [
            (torch.randn(shape, generator=rng) / 8).bfloat16().requires_grad_()
            for shape in [(rows, 128), (384, 128), (128, 192)]
        ]
        p = torch.linspace(0, 1, rows, requires_grad=True)
        y = _reference_rows(x, p, w1[None], w2[None], [rows])
        dy = torch.randn(y.shape, generator=rng, dtype=y.dtype)
        expected = torch.autograd.grad(y, (x, p, w1, w2), dy)
        with torch.no_grad():
            gate, up = (x @ w1.T).float().chunk(2, dim=1)
            denom = 1 + torch.exp(-gate)
            silu = gate / denom
            hidden = (silu * up * p[:, None]).bfloat16()
            jac = (
                silu * up,
                p[:, None] * up * (1 + gate - silu) / denom,
                p[:, None] * silu,
            )
            dh = (dy @ w2).float()
            dp = (dh * jac[0]).sum(1)
            dz = torch.cat((dh * jac[1], dh * jac[2]), dim=1).bfloat16()
            actual = dz @ w1, dp, dz.T @ x, dy.T @ hidden
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=0.02, atol=0.001)


def test_training_weight_layouts():
    from deliverance.backend.backward import _parameter_gradients
    from deliverance.backend.runtime import _Args, _TrainArgs
    import ctypes

    assert ctypes.sizeof(_Args) == 120 and ctypes.sizeof(_TrainArgs) == 184
    first, second = torch.rand(3, 128, 128), torch.rand(3, 128, 64)
    for split in (False, True):
        for freeze in (False, True):
            parts = (*first.unbind(), *second.unbind()) if split else (first, second)
            params = [
                w.detach().requires_grad_(not freeze or i != 0)
                for i, w in enumerate(parts)
            ]
            mapped = tuple(_parameter_gradients(params, first, second, 3))
            for w, g in zip(params, mapped, strict=True):
                if w.requires_grad:
                    torch.testing.assert_close(g, w)
                else:
                    assert g is None


def test_standalone_training():
    """Real EP forward plus standalone backward against independent source-side autograd."""
    if not dist.is_initialized() or dist.get_world_size() < 2:
        import pytest

        pytest.skip("Requires an initialized multi-rank EP group")
    rank = dist.get_rank()
    layer = Deliverance()
    for mode in ("static", "queue"):
        layer.compute_schedule = mode
        for width in (64, 192):
            before = getattr(layer, "deliverance_backwards", 0)
            _distributed_gradients(layer, rank, "cuda", width)
            # Two routes, each differentiated twice to check replay.
            assert layer.deliverance_backwards - before == 4, (mode, width)


def _distributed_gradients(layer, rank, device, width):
    ep = dist.get_world_size()
    generator = torch.Generator(device=device).manual_seed(918)
    weights = [
        (torch.randn(*shape, device=device, generator=generator) / 16)
        .bfloat16()
        .requires_grad_()
        for shape in [(ep, 3, 2 * width, 128), (ep, 3, 128, width)]
    ]
    local = [w[rank].detach().clone().requires_grad_() for w in weights]
    pending = []
    # Reuse the same layer before backward and mutate the caller's counts.
    # The second route leaves several ranks with no local expert work.
    sparse = cases(ep)[1]
    sparse[1, :, :] = 0
    sparse[:, :, 1] = 0
    for counts in (sparse, cases(ep)[2]):
        sizes = counts[rank].ravel().tolist()
        x = torch.randn(
            sum(sizes),
            128,
            device=device,
            generator=generator,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        p = torch.rand(len(x), device=device, generator=generator, requires_grad=True)
        y = layer(x, p, *local, counts)
        counts.fill(0)
        reference = _reference_rows(x, p, *(w.flatten(0, 1) for w in weights), sizes)
        grad = torch.randn(y.shape, device=device, generator=generator, dtype=y.dtype)
        pending.append((x, p, y, reference, grad))
    for x, p, y, reference, grad in reversed(pending):
        expected = torch.autograd.grad(reference, (x, p, *weights), grad)
        actual = torch.autograd.grad(y, (x, p, *local), grad, retain_graph=True)
        replay = torch.autograd.grad(y, (x, p, *local), grad)
        changes = sum((a != b).sum() for a, b in zip(actual, replay, strict=True))
        dist.all_reduce(changes)
        assert changes.item() == 0, "Nondeterministic backward"
        for dw in expected[2:]:
            dist.all_reduce(dw)
        expected = (*expected[:2], *(w[rank] for w in expected[2:]))
        errors = [
            (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-7)
            for a, b in zip(actual, expected, strict=True)
        ]
        errors.append(
            (y.float() - reference.float()).norm()
            / reference.float().norm().clamp_min(1e-7)
        )
        errors = torch.stack(errors).detach()
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        assert errors.max().item() < 0.025, errors
        if rank == 0:
            print(
                "Standalone relative L2 [x, probability, gate_up, down, output]",
                errors.tolist(),
                flush=True,
            )


def test_variable_ep_plans():
    """Cross-check every directed edge, segmented offset and saved gradient extent."""
    from deliverance.backend.execution import training_plan
    from deliverance.backend.planner import host_plan
    from deliverance.backend.runtime import group_tuning, state_words
    from deliverance.calibration import candidates

    rng = np.random.default_rng(231)
    for ep in (2, 3, 4, 8, 9, 16, 32):
        counts = rng.integers(0, 145, size=(ep, ep, 5))
        counts[:, 1, 2] = 0
        demand = counts.sum(2)
        assert all(t[3] < ep and (ep - 1) * t[4] < 32 for t in candidates(ep))
        for m in (32, 64):
            cfg = group_tuning((m, 3, 4, 4, 4), ep)
            seg = cfg[-1]
            num = 1 + (ep - 1) * seg
            plans = []
            for rank in range(ep):
                order, plan, peak = host_plan(demand, counts, rank, 5, cfg, tiled=True)
                np.testing.assert_array_equal(order, schedule(demand))
                extended, received = training_plan(plan, 5, seg, ep)
                assert received == demand[:, rank].sum()
                assert extended.numel() == plan.numel() + (num + 1) * 5
                rounds = plan[:8 * num].numpy().reshape(num, 8)
                assert rounds[:, 6].sum() == demand[rank].sum()
                assert rounds[:, 7].sum() == received
                plans.append(rounds)
                assert state_words(peak, m, 5, ep) == (
                    4 + 16 * (ep - 1) + 2 * ((peak + m - 1) // m + ep * 5)
                )
            for rank, rounds in enumerate(plans):
                for k, (dst, src, tx, rx, dest, back, ns, nr) in enumerate(rounds):
                    assert (rank, dest, tx, ns) == tuple(plans[dst][k, [1, 3, 5, 7]])
                    assert (rank, back, rx, nr) == tuple(plans[src][k, [0, 2, 4, 6]])


def test_recursive_cut_ep8():
    from itertools import combinations, permutations

    from deliverance.backend.planner import host_plan
    from deliverance.backend.topology import cut_capacities

    ranks = np.arange(8)
    distance = ranks[:, None] ^ ranks
    weight = np.select([distance == 0, distance < 2, distance < 4], [0, 4, 2], 1)
    caps = cut_capacities(weight)
    assert caps[15, 240] == 110
    assert caps[3, 12] == 110
    assert caps[3, 48] == 55
    assert caps[5, 80] == 110

    def mask(group):
        return sum(1 << i for i in group)

    def solve(counts, capacity, rank=0, bwrecurse=False):
        return host_plan(counts.sum(2), counts, rank, counts.shape[2],
                         (64, 4, 4, 4, 2), tiled=True, cut_caps=capacity, bwrecurse=bwrecurse)[0]

    # With uniform demand the socket cut is tightest. Increasing its bandwidth
    # makes the heavy same-socket pairs determine the outer split instead.
    counts = np.full((8, 8, 1), 10)
    uniform = solve(counts, caps)
    assert np.all(uniform[:4, :4] >= 4)
    balanced = solve(counts, caps, bwrecurse=True)
    np.testing.assert_array_equal(balanced, uniform[[0, 4, 1, 5, 2, 6, 3]])
    counts[ranks, ranks ^ 1, 0] = 40
    assert np.all(solve(counts, caps)[:4, :4] >= 4)
    fast = solve(counts, cut_capacities(weight, pair=110, socket=220))
    assert all((i ^ 1) in fast[:4, i] for i in ranks)
    counts[ranks, ranks ^ 1, 0] = 100
    assert all((i ^ 1) in solve(counts, caps)[:4, i] for i in ranks)

    def check(group, demand, order, start=0):
        half = len(group) // 2
        if not half:
            return
        splits = []
        for subset in combinations(group, half):
            a = sorted(subset)
            b = sorted(set(group) - set(a))
            if mask(a) > mask(b):
                continue
            bw = caps[mask(a), mask(b)]
            load = max(demand[np.ix_(a, b)].sum(), demand[np.ix_(b, a)].sum())
            splits.append((load / bw, -bw, -mask(a), a, b))
        _, _, _, a, b = max(splits)
        for src, dst in ((a, b), (b, a)):
            used = set()
            for row in order[start:start + half]:
                chosen = tuple(row[src])
                assert sorted(chosen) == dst
                best = max(sum(demand[i, j] for i, j in zip(src, perm))
                           for perm in permutations(dst) if used.isdisjoint(zip(src, perm)))
                assert demand[src, list(chosen)].sum() == best
                used.update(zip(src, chosen))
        check(a, demand, order, start + half)
        check(b, demand, order, start + half)

    rng = np.random.default_rng(837)
    for counts in cases() + [rng.integers(0, 1024, (8, 8, 16)) for _ in range(12)]:
        order = solve(counts, caps)
        for rank in ranks:
            np.testing.assert_array_equal(solve(counts, caps, rank), order)
            assert sorted(order[:, rank]) == [i for i in ranks if i != rank]
        check(list(range(8)), counts.sum(2), order)
        balanced = solve(counts, caps, bwrecurse=True)
        np.testing.assert_array_equal(balanced[0], order[0])
        assert sorted(map(tuple, balanced)) == sorted(map(tuple, order))
        np.testing.assert_array_equal(solve(counts, caps, 7, True), balanced)
