"""Validate independent runs and report timing variability within each process."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from deliverance.methods import COMPUTE_SCHEDULES, METHODS, TRAIN_METHODS


def prefill(root, repeats, model, samples, warmup):
    methods = ("stock", "tbo_prefill", *METHODS[1:])
    path = root / "trials.csv"
    rows = []
    warmups = {}
    profile = root / "calibrate"
    policy = json.loads((profile / "transfer.json").read_text())["policy"]
    if policy != "joint":
        raise ValueError("Unexpected scheduling policy")
    placement = json.loads((profile / "placement.json").read_text())
    context = json.loads((root / "context.json").read_text())
    if len(context["lengths"]) != samples or min(warmup, repeats) < 1:
        raise ValueError("Invalid sample count or run length")
    for name in methods:
        run = root / name
        if json.loads((run / "placement.json").read_text()) != placement:
            raise ValueError(f"Rank placement changed for {name}")
        for file, expected in (
            ("warmup.csv", range(-warmup, 0)),
            ("trials.csv", range(repeats)),
        ):
            with (run / file).open() as f:
                batch = list(csv.DictReader(f))
            if [int(r["rep"]) for r in batch] != list(expected) or any(
                r["method"] != name
                or int(r["forwards"]) != 1
                or int(r["tokens"]) != sum(context["lengths"])
                or not np.isfinite(float(r["ms"]))
                or float(r["ms"]) <= 0
                for r in batch
            ):
                raise ValueError(f"Invalid {file} for {name}")
            if file == "warmup.csv":
                warmups[name] = [float(r["ms"]) for r in batch]
            else:
                rows.extend(batch)
    trials = {(r["method"], int(r["rep"])): r for r in rows}

    def series(m, key):
        return np.array([float(trials[m, i][key]) for i in range(repeats)])

    times = {m: series(m, "ms") for m in methods}
    if any(not np.isfinite(v).all() or v.min() <= 0 for v in times.values()):
        raise ValueError("Invalid timing")
    tokens = int(rows[0]["tokens"])
    routed = {int(r.get("routed_tokens", tokens)) for r in rows}
    if len(routed) != 1 or min(routed) < tokens:
        raise ValueError("Inconsistent routed token counts")
    rng = np.random.default_rng(14026)
    # Separate processes have no paired rounds. Resample each series independently.
    boot = {
        m: np.median(t[rng.integers(0, repeats, size=(4000, repeats))], axis=1)
        for m, t in times.items()
    }
    stock_times = times["stock"]
    results = []
    for m, t in times.items():
        lo, mid, hi = np.percentile(t, [10, 50, 90])
        speed = np.median(stock_times) / mid
        lower, upper = np.percentile(boot["stock"] / boot[m], [2.5, 97.5])
        send, ret = [
            np.median(series(m, key)) for key in ("dispatch_bytes", "return_bytes")
        ]
        outputs = np.array([json.loads(trials[m, i]["output"]) for i in range(repeats)])
        stock = np.array(
            [json.loads(trials["stock", i]["output"]) for i in range(repeats)]
        )
        if outputs.shape != (repeats, samples):
            raise ValueError(f"Expected {samples} first tokens per prefill")
        agreement = round(float((outputs[:, None, :] == stock[None, :, :]).mean()), 5)
        variation = len(np.unique(outputs, axis=0))
        results.append(
            dict(
                model=model,
                workload=path.parent.name,
                baseline=m,
                trials=repeats,
                tokens=tokens,
                routed_tokens=min(routed) if "routed_tokens" in rows[0] else "",
                first_warmup_ms=f"{warmups[m][0]:.3f}",
                last_warmup_ms=f"{warmups[m][-1]:.3f}",
                first_half_ms=f"{np.median(t[: (repeats + 1) // 2]):.3f}",
                second_half_ms=f"{np.median(t[repeats // 2 :]):.3f}",
                p10_ms=f"{lo:.3f}",
                median_ms=f"{mid:.3f}",
                latency_saved_pct_vs_joint=f"{100 * (1 - mid / np.median(times['persistent_mw'])):.2f}",
                p90_ms=f"{hi:.3f}",
                tokens_per_s=f"{tokens * 1000 / mid:.1f}",
                dispatch_GiB=f"{send / 2**30:.4f}",
                return_GiB=f"{ret / 2**30:.4f}",
                payload_GB_per_s=f"{(send + ret) / mid / 1e6:.3f}",
                speedup_vs_stock=f"{np.median(times['stock']) / mid:.4f}",
                stock_speedup_ci_low=f"{lower:.4f}",
                stock_speedup_ci_high=f"{upper:.4f}",
                latency_saved_pct_vs_stock=f"{100 * (1 - 1 / speed):.2f}",
                meets_20pct_vs_stock="yes"
                if mid <= 0.8 * np.median(stock_times)
                else "no",
                first_token_agreement=agreement,
                distinct_token_vectors=variation,
            )
        )
        ref = times["tbo_prefill"]
        target = np.median(ref)
        bounds = np.percentile(boot["tbo_prefill"] / boot[m], [2.5, 97.5])
        results[-1].update(
            speedup_vs_tbo_prefill=f"{target / mid:.4f}",
            tbo_prefill_speedup_ci_low=f"{bounds[0]:.4f}",
            tbo_prefill_speedup_ci_high=f"{bounds[1]:.4f}",
            latency_saved_pct_vs_tbo_prefill=f"{100 * (1 - mid / target):.2f}",
            meets_20pct_vs_tbo_prefill="yes" if mid <= 0.8 * target else "no",
        )
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = path.with_name("results.tsv")
    with out.open("w") as f:
        w = csv.DictWriter(f, list(results[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    effects = {
        "mw": "persistent_mw_serial",
        "scheduling_vs_fixed": "persistent_mw_fixed",
        "persistent_vs_original": "original_mw",
        "persistent_vs_tbo_prefill": "tbo_prefill",
        "persistent_vs_stock": "stock",
    }
    with path.with_name("effects.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(
            [
                "effect",
                "difference_of_medians_ms",
                "ci_low",
                "ci_high",
                "trials_per_method",
            ]
        )
        pairs = [(label, ref, "persistent_mw") for label, ref in effects.items()]
        pairs.extend([
            ("deliverance_vs_joint", "persistent_mw", "deliverance"),
            ("deliverance_vs_tbo", "tbo_prefill", "deliverance"),
        ])
        for label, reference, candidate in pairs:
            delta = np.median(times[reference]) - np.median(times[candidate])
            low, high = np.percentile(
                boot[reference] - boot[candidate], [2.5, 97.5]
            )
            w.writerow([label, f"{delta:.4f}", f"{low:.4f}", f"{high:.4f}", repeats])
    print(path.with_name("effects.tsv").read_text())
    print(out)
    print(out.read_text())


def training(root, reps, warmup, model, corpus):
    times = {}
    loss = {}
    norms = {}
    peaks = {}
    tokens = set()
    flag = "--overlap-moe-expert-parallel-comm"
    stock_args = (root / "stock" / "megatron-args.txt").read_text().splitlines()
    if flag in stock_args or stock_args[-2:] != [
        "--moe-token-dispatcher-type",
        "alltoall",
    ]:
        raise ValueError("Expected stock Megatron alltoall without EP overlap")
    for name in TRAIN_METHODS:
        args = (root / name / "megatron-args.txt").read_text().splitlines()
        expected = (
            stock_args[:-1] + ["deliverance"] if name in COMPUTE_SCHEDULES else stock_args
        )
        if args != expected + ([flag] if name == "megatron_ep_overlap" else []):
            raise ValueError(f"Unmatched Megatron arguments for {name}")
        with (root / name / "steps.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        if len(rows) != reps + warmup or reps < 1:
            raise ValueError(f"Incomplete run for {name}")
        for i, r in enumerate(rows):
            if (
                r["method"] != name
                or int(r["step"]) != i + 1
                or int(r["warmup"]) != int(i < warmup)
                or int(r["microbatches"]) != 2
                or int(r["native_calls"]) != int(name == "megatron_ep_overlap")
            ):
                raise ValueError(f"Invalid step {i + 1} for {name}")
            tokens.add(int(r["tokens"]))
        rows = rows[warmup:]
        peaks[name] = np.max([float(r["peak_allocated_gib"]) for r in rows])
        if not np.isfinite(peaks[name]) or peaks[name] <= 0:
            raise ValueError(f"Invalid peak memory for {name}")
        times[name], loss[name], norms[name] = np.array(
            [[float(r[k]) for r in rows] for k in ("ms", "loss", "grad_norm")]
        )
        if (
            not np.isfinite([times[name], loss[name], norms[name]]).all()
            or min(times[name]) <= 0
        ):
            raise ValueError(f"Invalid measurements for {name}")
    ep = int(stock_args[stock_args.index("--expert-model-parallel-size") + 1])
    if tokens != {2 * ep * 4096}:
        raise ValueError("Unmatched token counts")
    ntokens = tokens.pop()
    stock = np.median(times["stock"])
    native = np.median(times["megatron_ep_overlap"])
    output = []
    for name, values in times.items():
        low, mid, high = np.percentile(values, [10, 50, 90])
        output.append(
            dict(
                model=model,
                workload=corpus + "_optimizer_step",
                baseline=name,
                steps=reps,
                microbatches=2,
                tokens=ntokens,
                peak_allocated_gib=f"{peaks[name]:.3f}",
                p10_ms=f"{low:.3f}",
                median_ms=f"{mid:.3f}",
                latency_saved_pct_vs_joint=f"{100 * (1 - mid / np.median(times['persistent_mw'])):.2f}",
                p90_ms=f"{high:.3f}",
                tokens_per_s=f"{ntokens * 1e3 / mid:.1f}",
                mean_loss=f"{loss[name].mean():.6f}",
                mean_grad_norm=f"{norms[name].mean():.6f}",
                speedup_vs_stock=f"{stock / mid:.4f}",
                speedup_vs_megatron_ep_overlap=f"{native / mid:.4f}",
                latency_saved_pct_vs_megatron_ep_overlap=f"{100 * (1 - mid / native):.2f}",
                meets_20pct_vs_megatron_ep_overlap="yes"
                if mid <= 0.8 * native
                else "no",
            )
        )
    path = root / "results.tsv"
    with path.open("w") as f:
        w = csv.DictWriter(f, list(output[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(output)
    print(path)
    print(path.read_text())


if __name__ == "__main__":
    mode, root, model = sys.argv[1:]
    root = Path(root)
    if mode == "prefill":
        prefill(
            root,
            int(os.environ["FULL_REPS"]),
            model,
            int(os.environ["SAMPLES"]),
            int(os.environ["PREFILL_WARMUP"]),
        )
    elif mode == "train":
        training(
            root, int(os.environ["STEPS"]), int(os.environ["WARMUP"]), model, root.name
        )
    else:
        raise ValueError(mode)
