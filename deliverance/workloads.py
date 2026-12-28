"""Prepare real prefill requests and packed training documents outside timing."""

import json
import os
import sys
from pathlib import Path


def check_context(lengths, flags, *, limit, budget, kv_gib, ep):
    """Worst rank under the coordinator's balanced request counts. Include output and dummy KV page."""

    def arg(name):
        return int(flags[flags.index("--" + name) + 1])

    limit = min(limit, arg("max-position-embeddings"))
    if not lengths or min(lengths) < 2 or max(lengths) + 1 > limit:
        raise ValueError(
            f"Prompt lengths plus one output token must fit {limit} positions"
        )
    longest = sorted(lengths, reverse=True)[: (len(lengths) + ep - 1) // ep]
    if sum(longest) > budget:
        raise ValueError(
            f"Up to {sum(longest)} tokens per rank exceeds {budget}. Reduce SAMPLES"
        )
    blocks = 1 + sum((n + 1 + 255) // 256 for n in longest)
    size = (
        256 * 2 * 2 * arg("num-layers") * arg("num-query-groups") * arg("kv-channels")
    )
    if blocks * size > kv_gib * 2**30:
        raise ValueError("Paged BF16 KV cache capacity exceeded")
    return dict(
        lengths=lengths,
        model_limit=arg("max-position-embeddings"),
        limit=limit,
        max_with_output=max(lengths) + 1,
        worst_rank_tokens=sum(longest),
        kv_bytes=blocks * size,
    )


def prefill(tokenizer, name, source, output, flags):
    samples = int(os.environ["SAMPLES"])
    tasks = {
        "gov_report": "Summarize this government report.",
        "multi_news": "Summarize the following news articles.",
        "hotpotqa": "Answer the question using the documents.",
        "qmsum": "Answer the question using the meeting transcript.",
    }
    existing = source / f"{name}.jsonl"
    if existing.is_file():
        with existing.open() as f:
            prompts = [json.loads(line)["text"] for line in f if line.strip()][:samples]
    else:
        task = name.removeprefix("longbench_")
        if task not in tasks:
            raise ValueError(f"Missing prompt file {existing}")
        raw = Path(os.environ["LONGBENCH"]) / f"{task}.jsonl"
        prompts = []
        with raw.open() as f:
            for line in f:
                row = json.loads(line)
                text = f"{tasks[task]}\n\n{row['context']}\n\n{row['input']}\nAnswer:"
                n = len(tokenizer.encode(text, add_special_tokens=False))
                if 3072 <= n <= 7680:
                    prompts.append(text)
                if len(prompts) == samples:
                    break
    if len(prompts) != samples:
        raise ValueError(
            f"Only {len(prompts)} usable prompts for {name}, requested {samples}"
        )
    lengths = [len(tokenizer.encode(x, add_special_tokens=False)) for x in prompts]
    report = check_context(
        lengths,
        flags,
        ep=int(os.environ["GPUS"]),
        limit=int(os.environ["MAX_CONTEXT"]),
        budget=int(os.environ["RANK_TOKENS"]),
        kv_gib=int(os.environ["KV_GIB"]),
    )
    output.with_name("context.json").write_text(json.dumps(report, indent=2))
    print(name, report, flush=True)
    with output.open("w") as f:
        for prompt in prompts:
            f.write(json.dumps({"text": prompt}) + "\n")


def train(tokenizer, name, source, output):
    import numpy as np
    import pyarrow.parquet as pq

    from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder

    writer = IndexedDatasetBuilder(str(output) + ".bin", dtype=np.int32)
    required = (int(os.environ["WARMUP"]) + int(os.environ["STEPS"])) * (2 * int(os.environ["GPUS"]) * 4096) + 1
    total = docs = 0
    columns = {"gsm8k": ["question", "answer"], "pg19": ["text"]}[name]
    for batch in pq.ParquetFile(source).iter_batches(batch_size=16, columns=columns):
        for row in batch.to_pylist():
            text = (
                row["text"]
                if name == "pg19"
                else f"Question: {row['question']}\nAnswer: {row['answer']}"
            )
            # These are corpus documents. GPTDataset reads consecutive 4096-token
            # windows from the index, even for books longer than the context.
            ids = tokenizer.encode(text, add_special_tokens=False, verbose=False) + [
                tokenizer.eos_token_id
            ]
            writer.add_document(np.asarray(ids, dtype=np.int32), [len(ids)])
            total += len(ids)
            docs += 1
        if total >= required:
            break
    if not total:
        raise ValueError("Empty training corpus")
    writer.finalize(str(output) + ".idx")
    print(
        f"Indexed {docs:,} {name} documents, {total:,} tokens for {required - 1:,} training tokens"
    )
    if total < required:
        print("Megatron will repeat this training split across epochs")


if __name__ == "__main__":
    from transformers import AutoTokenizer

    mode, name, model, source, output = sys.argv[1:]
    descriptor = json.loads((Path(model) / "deliverance_model.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        descriptor["tokenizer_model"], local_files_only=True
    )
    if mode == "prefill":
        prefill(
            tokenizer, name, Path(source), Path(output), descriptor["megatron_args"]
        )
    elif mode == "train":
        train(tokenizer, name, Path(source), Path(output))
    else:
        raise ValueError(mode)
