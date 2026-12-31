"""CPU tests for MoE TBO ordering, ownership and ragged packed prompts."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from deliverance.tbo import (
    TwoBatchLayer,
    prefill_decoder,
    request_cut,
    split_context,
)


def test_deliverance_benchmark_identity():
    from deliverance.methods import COMPUTE_SCHEDULES, METHODS, TRAIN_METHODS
    from deliverance.prefill import verify_launches

    assert METHODS.count("deliverance") == TRAIN_METHODS.count("deliverance") == 1
    assert COMPUTE_SCHEDULES["deliverance"] == "queue"
    assert COMPUTE_SCHEDULES["persistent_mw"] == "static"
    dispatcher = SimpleNamespace(persistent_runs=2, pooled_runs=2)
    bank = {"deliverance": [dispatcher]}
    verify_launches(bank, 2)
    dispatcher.pooled_runs = 0
    with pytest.raises(RuntimeError, match="Missing pooled launches"):
        verify_launches(bank, 2)


def test_request_cut():
    assert request_cut([4, 9, 1, 10]) == 12
    assert request_cut([1, 100]) == 50
    for lengths in ([], [1], [0, 5]):
        with pytest.raises(ValueError):
            request_cut(lengths)


@torch.no_grad()
def test_moe_tbo_schedule(monkeypatch):
    log = []

    class Stream:
        def wait_stream(self, other):
            assert other is main
            log.append("producer")

        def record_event(self):
            return log[-1]

        def wait_event(self, event):
            log.append("wait " + event)

    main, comm = Stream(), Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)

    class Layer:
        use_shared_expert = training = False
        config = SimpleNamespace(moe_latent_size=None)

        def route(self, x, mask, ids):
            assert torch.equal(x.flatten(), ids.flatten())
            assert torch.equal(mask, ids < 6)
            log.append("route" + self.token_dispatcher.name)
            return x + 1, mask

        def preprocess(self, x, p, mapping):
            return x, p

        def dispatch(self, x, p):
            log.append("dispatch" + self.token_dispatcher.name)
            return x, p

        def routed_experts_compute(self, x, p):
            log.append("expert" + self.token_dispatcher.name)
            return x * p, None

        def combine(self, x):
            log.append("combine" + self.token_dispatcher.name)
            return x

        def postprocess(self, x, shared):
            log.append("post" + self.token_dispatcher.name)
            return x

    first, second = [SimpleNamespace(name=str(i), demand=i + 1) for i in range(2)]

    class Block:
        mlp = Layer()
        self_attention = torch.nn.Identity()

        def _forward_attention(self, x, **kwargs):
            if kwargs["inference_context"].active_token_count != 6:
                log.append("attention" + self.mlp.token_dispatcher.name)
            self.self_attention((x, None))
            return x, None

        def _pre_mlp_layernorm_and_residual(self, x):
            return x, x, ()

        def _apply_mlp_bda_step(self, pair, residual, state):
            return pair[0] + residual

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    schedule = TwoBatchLayer(Block(), first, second, comm)
    ids = torch.arange(8).view(1, 8)
    x = ids.view(8, 1, 1)
    decoder = SimpleNamespace(
        pre_process=True, training=False, final_layernorm=lambda x: x + 1
    )
    y = prefill_decoder(
        decoder,
        [schedule],
        x,
        context([2, 4], pad=2),
        padding_mask=ids < 6,
        input_ids=ids,
    )
    assert torch.equal(y, x * (x + 1) + x + 1)
    assert schedule.completed == 1 and schedule.demand == 3
    assert log == [
        "attention0",
        "route0",
        "producer",
        "dispatch0",
        "attention1",
        "route1",
        "producer",
        "dispatch1",
        "wait dispatch0",
        "expert0",
        "producer",
        "combine0",
        "wait dispatch1",
        "expert1",
        "producer",
        "combine1",
        "wait combine0",
        "post0",
        "wait combine1",
        "post1",
    ]


@torch.no_grad()
@pytest.mark.parametrize("idle", [True, False])
def test_tbo_single_token(idle):
    parent = context([1], pad=3)
    parent._bookkeeping_no_real_work = idle
    parent.num_prefill_requests = int(not idle)
    decoder = SimpleNamespace(pre_process=True, training=False, final_layernorm=None)
    mask = torch.tensor([[idle, True, True, True]])

    class Step:
        completed = 1

        def __call__(self, states, children):
            assert len(states) == len(children) == 2
            assert torch.equal(states[0], states[1])
            assert torch.equal(children[0]["padding_mask"], mask)
            assert children[1]["padding_mask"].all()
            return [states[0] + 1, states[1] - 1]

    x = torch.zeros(4, 1, 8)
    y = prefill_decoder(decoder, [Step(), Step()], x, parent, padding_mask=mask,
                        dynamic_inference_decode_only=idle)
    assert torch.equal(y, x + 2)


def context(lengths, pad=0):
    n = sum(lengths)
    pos = torch.cat(
        [torch.arange(k) for k in lengths] + [torch.zeros(pad, dtype=torch.long)]
    )
    idx = torch.arange(n + pad)
    view = SimpleNamespace(
        token_to_pos_ids=pos,
        token_to_position_in_request=pos,
        token_to_block_idx=idx // 4,
        token_to_local_position_within_kv_block=idx % 4,
    )
    table = torch.arange(len(lengths)).reshape(-1, 1)
    return SimpleNamespace(
        request_query_lengths=torch.tensor(lengths),
        request_kv_length_offsets=torch.zeros(len(lengths), dtype=torch.int32),
        paused_request_count=0,
        total_request_count=len(lengths),
        gpu_view=view,
        num_prefill_requests=len(lengths),
        cache_mla_latent=False,
        using_cuda_graph_this_step=lambda: False,
        active_token_count=n,
        padded_active_token_count=n + pad,
        active_attn_metadata={
            "mha_metadata": SimpleNamespace(state_data={"block_table": table})
        },
    )


@pytest.mark.parametrize(
    "lengths", [[3, 3], [1, 9, 2], [10, 2], [2, 9], [37], [7, 9, 1, 3]]
)
def test_causal_chunk_attention(lengths):
    parent = context(lengths, pad=3)
    n = sum(lengths)
    x = torch.randn(n, 4, generator=torch.Generator().manual_seed(78))

    def causal(q, kv):
        scores = q @ kv.T / 2
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1 + len(kv) - len(q))
        return scores.masked_fill(mask, -torch.inf).softmax(-1) @ kv

    reference = torch.cat([causal(a, a) for a in x.split(lengths)])
    pages = [torch.empty(0, 4) for _ in lengths]
    outputs = []
    for span, child in split_context(parent):
        m = child.active_attn_metadata["mha_metadata"].state_data
        qlens = m["cu_query_seq_lengths"].diff().tolist()
        klens = m["cu_kv_seq_lengths"].diff().tolist()
        assert klens == m["kv_seq_lengths"].tolist()
        view = child.gpu_view
        assert torch.equal(
            view.token_to_block_idx * 4 + view.token_to_local_position_within_kv_block,
            torch.arange(n + 3)[span],
        )
        pos = view.token_to_pos_ids[: sum(qlens)].split(qlens)
        for i, q, k, p in zip(
            m["block_table"].flatten().tolist(),
            x[span].split(qlens),
            klens,
            pos,
            strict=True,
        ):
            assert p.tolist() == list(range(len(pages[i]), k))
            pages[i] = torch.cat([pages[i], q])
            assert len(pages[i]) == k
            outputs.append(causal(q, pages[i]))
    torch.testing.assert_close(torch.cat(outputs), reference)
    assert parent.request_query_lengths.tolist() == lengths


def test_prefix_lengths():
    parent = context([2, 8])
    parent.request_kv_length_offsets = torch.tensor([5, 7])
    parts = split_context(parent)
    assert [ctx.request_kv_length_offsets.tolist() for _, ctx in parts] == [
        [5, 7],
        [10],
    ]
    assert [
        ctx.active_attn_metadata["mha_metadata"].state_data["kv_seq_lengths"].tolist()
        for _, ctx in parts
    ] == [[7, 10], [15]]


def test_prefill_context_limits():
    from deliverance.workloads import check_context

    flags = "--max-position-embeddings 40960 --num-layers 94 --num-query-groups 4 --kv-channels 128".split()

    def check(lengths, limit=8192, budget=16384, kv=4):
        return check_context(lengths, flags, limit=limit, budget=budget, kv_gib=kv, ep=8)

    assert check([8191] * 16)["max_with_output"] == 8192
    with pytest.raises(ValueError, match="positions"):
        check([8192] * 16)
    with pytest.raises(ValueError, match="positions"):
        check([40960], limit=50000)
    with pytest.raises(ValueError, match="per rank"):
        check([8000] * 17)
    with pytest.raises(ValueError, match="KV cache"):
        check([8000] * 16, kv=2)


def test_isolated_prefill_report(tmp_path):
    """A slow cold launch cannot influence the measured medians."""
    import csv
    import json

    from deliverance.methods import METHODS
    from deliverance.report import prefill

    profile = tmp_path / "calibrate"
    profile.mkdir()
    (profile / "transfer.json").write_text(json.dumps({"policy": "joint"}))
    (profile / "placement.json").write_text("{}")
    (tmp_path / "context.json").write_text(json.dumps({"lengths": [12, 20]}))
    for name in (*METHODS, "tbo_prefill"):
        run = tmp_path / name
        run.mkdir()
        (run / "placement.json").write_text("{}")
        for file, reps in (("warmup.csv", [-1]), ("trials.csv", [0, 1])):
            with (run / file).open("w") as f:
                for rep in reps:
                    row = dict(
                        method=name,
                        rep=rep,
                        tokens=32,
                        routed_tokens=32,
                        forwards=1,
                        output="[1, 2]",
                        dispatch_bytes=1024,
                        return_bytes=1024,
                        ms=999 if rep < 0 else 10 + rep,
                    )
                    if rep == reps[0]:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)

    prefill(tmp_path, 2, "test", 2, 1)
    with (tmp_path / "results.tsv").open() as f:
        results = list(csv.DictReader(f, delimiter="\t"))
    assert len(results) == len(METHODS) + 1
    assert sum(r["baseline"] == "deliverance" for r in results) == 1
    with (tmp_path / "effects.tsv").open() as f:
        effects = {r["effect"] for r in csv.DictReader(f, delimiter="\t")}
    assert {"deliverance_vs_joint", "deliverance_vs_tbo"} <= effects
    assert all(
        float(r["median_ms"]) == 10.5 and float(r["first_warmup_ms"]) == 999
        for r in results
    )
    assert all(float(r["speedup_vs_stock"]) == 1 for r in results)
    (tmp_path / "tbo_prefill/trials.csv").write_bytes(
        (tmp_path / "stock/trials.csv").read_bytes()
    )
    with pytest.raises(ValueError, match="trials.csv"):
        prefill(tmp_path, 2, "test", 2, 1)


def test_online_report(tmp_path):
    import csv
    import json

    from deliverance.online import report

    run = tmp_path / "case"
    run.mkdir()
    trace = dict(dataset="mixed_short_long", truncated=0, rps=8, offsets=[0, 0.1],
                 methods=["stock", "cyclic", "bwrecurse"])
    (run / "arrivals.json").write_text(json.dumps(trace))
    for method, elapsed in zip(trace["methods"], (4, 2, 1)):
        records = [
            dict(index=i, scheduled_s=t, sent_s=t, finished_s=elapsed, status="Status.COMPLETED",
                 input_tokens=32, output_tokens=1, ttft_ms=elapsed*100, latency_ms=elapsed*200, lag_ms=0)
            for i, t in enumerate(trace["offsets"])
        ]
        (run / f"{method}.jsonl").write_text("\n".join(map(json.dumps, reversed(records))))
    report(run, tmp_path)
    assert (run / "summary.tsv").read_bytes() == (tmp_path / "summary.tsv").read_bytes()
    with (run / "summary.tsv").open() as f:
        row = list(csv.DictReader(f, delimiter="\t"))[-1]
    assert float(row["throughput_gain_pct_vs_cyclic"]) == 100
    assert float(row["ttft_p95_reduction_pct_vs_stock"]) == 75
    assert row["latency_p50_reduction_pct_vs_tbo_prefill"] == ""
