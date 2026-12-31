"""Open-loop online prefill through Megatron's asynchronous coordinator."""
import asyncio
import csv
import dataclasses
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from deliverance.methods import CUT_RECURSE, ONLINE_METHODS


TASKS = {
    "longbench_qasper": "Answer the question briefly using the research paper. If unavailable, answer unanswerable.",
    "longbench_multi_news": "Summarize the following news articles.",
    "longbench_gov_report": "Summarize this government report.",
    "longbench_hotpotqa": "Answer the question using the documents.",
}


def prompt(row, dataset):
    if dataset == "mixed_short_long":
        return row["text"]
    question = "Question: " if dataset == "longbench_qasper" else ""
    return f"{TASKS[dataset]}\n\n{row['context']}\n\n{question}{row['input']}\nAnswer:"


def prepare(root, dataset, seed, checkpoint):
    from tokenizers import Tokenizer

    aliases = {"deliverence-cut-recurse": CUT_RECURSE, "tbo": "tbo_prefill"}
    methods = [aliases.get(m, m) for m in os.environ["ONLINE_METHODS"].split()]
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(ONLINE_METHODS):
        raise ValueError(f"Choose distinct methods from {ONLINE_METHODS}")
    rate = float(os.environ["ONLINE_RPS"])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("ONLINE_RPS must be positive and finite")
    if dataset in TASKS:
        source = Path(os.environ["LONGBENCH"]) / (dataset.removeprefix("longbench_") + ".jsonl")
    elif dataset == "mixed_short_long":
        source = Path(os.environ["DELIVERANCE_DATASET_ROOT"]) / "mixed_short_long.jsonl"
    else:
        raise ValueError(f"Unsupported dataset {dataset}")
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if dataset in TASKS and (len(rows) != 200 or len({r["_id"] for r in rows}) != 200):
        raise ValueError(f"Expected 200 distinct examples in {source}")
    if len(rows) < 16:
        raise ValueError("Need 16 requests for warmup")
    random.Random(seed).shuffle(rows)
    descriptor = json.loads((checkpoint / "deliverance_model.json").read_text())
    tokenizer = Tokenizer.from_file(str(Path(descriptor["tokenizer_model"]) / "tokenizer.json"))
    limit = int(os.environ["MAX_CONTEXT"]) - 1
    root.mkdir(parents=True, exist_ok=True)
    truncated = 0
    with (root / "prompts.jsonl").open("x") as out:
        for row in rows:
            text = prompt(row, dataset)
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if len(encoded.ids) > limit:
                # Keep the instruction and question, leaving room for the join and output.
                half = limit // 2 - 8
                text = text[:encoded.offsets[half][0]] + "\n...\n" + text[encoded.offsets[-half][0]:]
                if len(tokenizer.encode(text, add_special_tokens=False).ids) > limit:
                    raise ValueError("Prompt exceeds the context limit after trimming")
                truncated += 1
            print(json.dumps(dict(text=text, id=row.get("_id", row.get("source_id")),
                                  answers=row.get("answers", []))), file=out)
    gaps = np.random.default_rng(seed).exponential(1 / rate, len(rows) - 1)
    trace = dict(dataset=dataset, truncated=truncated, seed=seed, rps=rate, methods=methods, offsets=np.r_[0., gaps.cumsum()].tolist())
    (root / "arrivals.json").write_text(json.dumps(trace, indent=2))
    print(f"{dataset}, {truncated} truncated, {len(rows)} requests at {rate:g} requests/s, methods {methods}")


def report(root, output):
    trace = json.loads((root / "arrivals.json").read_text())
    rows = []
    lengths = None
    for method in trace["methods"]:
        records = [json.loads(line) for line in (root / f"{method}.jsonl").read_text().splitlines()]
        records.sort(key=lambda r: r["index"])
        if [r["index"] for r in records] != list(range(len(trace["offsets"]))):
            raise ValueError(f"Incomplete online results for {method}")
        if [r["scheduled_s"] for r in records] != trace["offsets"]:
            raise ValueError(f"Arrival schedule mismatch for {method}")
        if any(r["status"] != "Status.COMPLETED" or r["ttft_ms"] is None for r in records):
            raise ValueError(f"Failed request or missing first token event for {method}")
        duration = max(r["finished_s"] for r in records) - min(r["sent_s"] for r in records)
        if any(r["output_tokens"] != 1 for r in records):
            raise ValueError(f"Expected one prefill token per request for {method}")
        observed = [r["input_tokens"] for r in records]
        if lengths is not None and observed != lengths:
            raise ValueError(f"Prompt length mismatch for {method}")
        lengths = observed
        total = sum(lengths)
        row = dict(dataset=trace["dataset"], truncated=trace["truncated"], method=method, requests=len(records), offered_rps=trace["rps"],
                   input_tokens=total,
                   duration_s=round(duration, 3), completed_rps=round(len(records)/duration, 3),
                   input_tokens_s=round(total/duration, 2))
        for key in ("lag_ms", "ttft_ms", "latency_ms"):
            for q in (50, 95, 99):
                row[f"{key}_p{q}"] = round(float(np.percentile([r[key] for r in records], q)), 2)
        rows.append(row)
    by_method = {row["method"]: row for row in rows}
    for row in rows:
        for name in ("stock", "tbo_prefill", "cyclic"):
            ref = by_method.get(name)
            row[f"throughput_gain_pct_vs_{name}"] = (
                round(100 * (ref["duration_s"] / row["duration_s"] - 1), 2) if ref else ""
            )
            for metric in ("ttft_ms", "latency_ms"):
                for q in (50, 95, 99):
                    key = f"{metric}_p{q}"
                    row[f"{metric[:-3]}_p{q}_reduction_pct_vs_{name}"] = (
                        round(100 * (1 - row[key] / ref[key]), 2) if ref and ref[key] else ""
                    )
    for folder in dict.fromkeys((root, output)):
        path = folder / "summary.tsv"
        header = not path.exists()
        with path.open("a" if folder != root else "w") as out:
            writer = csv.DictWriter(out, list(rows[0]), delimiter="\t", lineterminator="\n")
            if header or folder == root:
                writer.writeheader()
            writer.writerows(rows)
    print((root / "summary.tsv").read_text())


async def run(args, model, tokenizer, config, requests, prompts, sampling):
    from functools import partial

    import torch.distributed as dist

    from deliverance.controls import make_bank
    from deliverance.prefill import make_tbo
    from deliverance.tbo import prefill_decoder
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.inference.apis import MegatronAsyncLLM
    from megatron.core.transformer.moe.moe_layer import MoELayer

    root = Path(os.environ["DELIVERANCE_ONLINE_OUT"])
    if config.enable_prefix_caching:
        raise ValueError("Disable prefix caching for online prefill")
    if sampling.num_tokens_to_generate != 1:
        raise ValueError("Online prefill requires --max-new-tokens 1")
    config.track_generated_token_events = True
    config.ep_consensus_interval = 1
    sampling = dataclasses.replace(sampling, top_k=1, top_p=0.0, temperature=1.0)
    trace = json.loads((root / "arrivals.json").read_text())
    offsets = trace["offsets"]
    if len(prompts) != len(offsets) or len(requests) != len(offsets):
        raise ValueError("Request count differs from the arrival trace")
    if config.max_sequence_length > int(os.environ["MAX_CONTEXT"]):
        raise ValueError("Prompt plus first token exceeds the context limit")
    layers = [m for m in model.modules() if isinstance(m, MoELayer)]
    assert len(layers) == 48
    methods = trace["methods"]
    bank = make_bank(layers, [m for m in methods if m != "tbo_prefill"])
    decoder = next(m.decoder for m in model.modules() if isinstance(m, GPTModel))
    if "tbo_prefill" in methods:
        bank["tbo_prefill"] = make_tbo(decoder, layers)

    async def measure(method):
        dist.barrier()
        async with MegatronAsyncLLM(model=model, tokenizer=tokenizer, inference_config=config,
                                    use_coordinator=True) as llm:
            if llm.is_primary_rank:
                print("Warmup", method, flush=True)
                warmup = await llm.generate(prompts[:16], sampling)
                if len(warmup) != 16 or any(len(r.generated_tokens) != 1 for r in warmup):
                    raise RuntimeError("Expected one prefill token per warmup request")
                rows = []
                out = root / (method + ".jsonl")
                with out.open("x") as log:
                    start = time.monotonic()

                    async def send(i):
                        await asyncio.sleep(max(0, start + offsets[i] - time.monotonic()))
                        submitted = time.monotonic()
                        wall = time.time()
                        result = await llm.generate(prompts[i], sampling)
                        end = time.monotonic()
                        events = getattr(result, "events", [])
                        tokens = [e for e in events if e.type.name == "GENERATED_TOKEN"]
                        generated = [int(x) for x in result.generated_tokens]
                        if len(generated) != 1 or len(tokens) != 1:
                            raise ValueError(f"Expected exactly one prefill token at {i}: {result.status}")
                        row = dict(index=i, scheduled_s=offsets[i], sent_s=submitted-start,
                                   finished_s=end-start, lag_ms=(submitted-start-offsets[i])*1000,
                                   input_tokens=len(requests[i].prompt_tokens), output_tokens=len(generated),
                                   ids=generated, latency_ms=(end-submitted)*1000,
                                   ttft_ms=(tokens[0].timestamp-wall)*1000 if tokens else None,
                                   steps=[e.payload.get("pre_fwd_step_count") for e in tokens],
                                   batch_tokens=[e.payload.get("pre_fwd_active_token_count") for e in tokens],
                                   status=str(result.status))
                        rows.append(row)
                        print(json.dumps(row), file=log, flush=True)
                        if len(rows) % 10 == 0 or len(rows) == 1:
                            print(method, len(rows), f"/{len(prompts)}", row["latency_ms"], row["ttft_ms"], flush=True)

                    await asyncio.gather(*(send(i) for i in range(len(prompts))))
                print("Finished", method, len(rows), flush=True)
        del llm
        gc.collect()
        dist.barrier()

    original = decoder.forward
    dispatchers = [layer.token_dispatcher for layer in layers]
    try:
        for method in methods:
            if method == "tbo_prefill":
                decoder.forward = partial(prefill_decoder, decoder, bank[method])
            else:
                decoder.forward = original
                for layer, dispatcher in zip(layers, bank[method], strict=True):
                    layer.token_dispatcher = dispatcher
            await measure(method)
            if method == "tbo_prefill":
                counts = {schedule.completed for schedule in bank[method]}
                if len(counts) != 1 or 0 in counts:
                    raise RuntimeError("Missing TBO decoder execution")
            elif method != "stock" and any(not getattr(d, "pooled_runs", 0) for d in bank[method]):
                raise RuntimeError("Missing pooled MoE execution")
    finally:
        decoder.forward = original
        for layer, dispatcher in zip(layers, dispatchers, strict=True):
            layer.token_dispatcher = dispatcher


if __name__ == "__main__":
    root = Path(os.environ["DELIVERANCE_ONLINE_OUT"])
    if sys.argv[1] == "prepare":
        prepare(root, sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
    elif sys.argv[1] == "report":
        report(root, Path(sys.argv[2]))
    else:
        raise ValueError("Expected prepare or report")
