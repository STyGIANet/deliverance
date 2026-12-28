# Measuring expert-parallel overlap in Megatron

The experiments measure how expert-parallel execution affects the time to process a batch of prompts or complete an optimizer step. Both use the full Qwen3-30B-A3B model on a single node. The model has 48 layers, 128 experts per MoE layer and eight expert assignments per token. For `P` ranks, each rank hosts `128 / P` experts. The model width is 2,048 and the expert intermediate width is 768.

The principal prefill comparison for the effect of overlap is `persistent_mw` against `persistent_mw_serial`. Both use the Deliverance megakernel and maximum-weight decomposition. Comparisons against Megatron and two-batch overlap measure the combined effect of scheduling, transport and expert computation. They cannot identify the contribution of maximum-weight matching alone.

## Experimental conditions

Use a single node satisfying the [backend requirements](../README.md#installation-and-runtime-requirements). The experiments use TP1, BF16 grouped expert projections, FP32 router scores and dropless routing. Every method transfers a separate activation for each remote assignment. Local assignments contribute to computation but do not cross a peer link.

Run the scripts from the repository root, one at a time, with exclusive access to the selected GPUs. Both scripts use the active virtual environment or Conda environment and otherwise load the repository's `.venv`. They install Deliverance from the checkout if the package is missing. The environment must already contain Megatron and its dependencies, pip and Hatchling. Training uses Python 3.12 monitoring to verify the execution schedule.

| Input | Location or format |
|---|---|
| Model | `DELIVERANCE_CKPT_ROOT/qwen3-30b-a3b/` with the converted Megatron checkpoint and `deliverance_model.json` |
| Prepared prompts | `DELIVERANCE_DATASET_ROOT/<workload>.jsonl` with a `text` field per line |
| LongBench source documents | `LONGBENCH/<task>.jsonl` with `context` and `input` fields |
| Training documents | `GSM8K` and `PG19` point to training Parquet files |
| Results | `OUT` selects a new directory. Each script prints the resolved path and rejects an existing directory. |

The [prefill launcher](../scripts/run_inference.sh) and [training launcher](../scripts/run_training.sh) define the default paths. The scripts and benchmark modules are part of the source checkout.

The launchers use one rank per visible GPU. Set `GPUS` to override the process count. The selected group must contain 2-32 mutually peer-accessible GPUs, divide the expert count and have enough memory for the model and workspace. To select a subset of physical devices, set `CUDA_VISIBLE_DEVICES` before launching. The model checkpoint must support the selected parallel layout.

## Comparison methods

| Result identifier | Experiment | Execution |
|---|---|---|
| `stock` | Both | Megatron all-to-all. Prefill uses the collective path of the instrumented dispatcher to record traffic. |
| `tbo_prefill` | Prefill | Two interleaved forward microbatches in the Megatron decoder |
| `megatron_ep_overlap` | Training | Stock training with `--overlap-moe-expert-parallel-comm` enabled |
| `bvn` | Both | Rank-level Birkhoff-von Neumann decomposition on one node. This control omits FAST's inter-server rebalancing. |
| `original_mw` | Both | Stream-based maximum-weight dispatcher with Transformer Engine experts |
| `persistent_mw_serial` | Prefill | Deliverance with dispatch, computation and return serialized on each rank |
| `persistent_mw_fixed` | Prefill | Deliverance with overlap and fixed transfer order |
| `persistent_mw` | Both | Deliverance with maximum-weight decomposition and fixed compute worker assignments |
| `deliverance` | Both | Dynamic compute tile assignment with dedicated transfer workers (default) |

The [prefill controls](../controls.py) use the same assignment representation. The `persistent_mw_fixed` comparison measures the combined effect of transfer ordering and worker scheduling. The training comparison also includes differences in backward execution. Deliverance saves forward intermediates and runs its own backward megakernel. The BvN and original maximum-weight controls use Transformer Engine backward.

## Prefill procedure

```bash
bash deliverance/scripts/run_inference.sh
```

The default experiment replays one fixed batch of `2P` prompts per workload. Prefix caching is disabled. Each request generates one token so the experiment can compare outputs. Each trial must complete in one model forward.

| Workloads | Selection rule |
|---|---|
| `longbench_qasper`, `mixed_short_long` | First `SAMPLES` records from the corresponding prepared JSONL files |
| `longbench_multi_news`, `longbench_gov_report`, `longbench_hotpotqa` | First `SAMPLES` prepared records when available. Otherwise the first `SAMPLES` complete LongBench examples with 3,072-7,680 tokens after task formatting. |

The [input preparation code](../workloads.py) tokenizes complete prompts. Each prompt plus one output token must fit both the model's position limit and the 8,192-position experiment limit. With 16 prompts across eight ranks, the capacity check uses the two longest prompts together. It checks the 16,384-token input budget per rank and a 4 GiB key-value cache per rank with 256-token pages, including one reserved page. The runtime checks actual request lengths again. Each workload records its inputs in `prompts.jsonl` and its capacity bounds in `context.json`.

The two-batch control adapts the [SGLang Qwen3 stage order](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/batch_overlap/operations_strategy.py#L239-L266) to Megatron. It splits the batch before attention, maintains two residual streams and merges them before final normalization. The split favors a prompt boundary within 48-52% of total tokens. If a prompt spans both microbatches, the second part attends to the first through shared cache pages. During the first warmup, the implementation compares first-layer attention with the unsplit computation. A maximum relative L2 error above 0.01 across ranks terminates the run.

Each method loads the same checkpoint in a fresh process group. The method remains fixed for five warmup forwards and 32 measured forwards. The launcher rotates method order across workloads and records it in `order.txt`. To restrict the experiment to the prepared batches, use the following command.

```bash
MODES="longbench_qasper mixed_short_long" SAMPLES=16 PREFILL_WARMUP=5 FULL_REPS=32 bash deliverance/scripts/run_inference.sh
```

### Larger model

The prefill launcher also accepts Qwen3-235B-A22B. Set `DELIVERANCE_CKPT_ROOT` to a writable checkpoint directory before conversion. The BF16 weights alone require approximately 438 GiB of storage. Per-rank device memory also depends on replicated parameters, cache pages, activations and temporary buffers. Verify capacity for the selected checkpoint and batch before comparing models.

```bash
python deliverance/scripts/model_setup.py ensure --model Qwen/Qwen3-235B-A22B --ep 8
MODEL=qwen3-235b-a22b bash deliverance/scripts/run_inference.sh
```

## Training procedure

```bash
bash deliverance/scripts/run_training.sh
```

The training objective is causal language modeling on packed documents with one end-of-sequence token per document. The default sources are the GSM8K training split and the first PG-19 training shard. GSM8K repeats across epochs as needed. Each rank processes two microbatches of one 4,096-token sequence per optimizer step. A step contains `2P` sequences or `8192P` tokens. At eight ranks this gives 65,536 tokens.

Each method starts in a fresh process from the same checkpoint and seed. The default run uses five warmup steps and 32 measured steps. The following command sets these parameters explicitly.

```bash
DATASETS="gsm8k pg19" WARMUP=5 STEPS=32 bash deliverance/scripts/run_training.sh
```

The [training monitor](../training.py) requires one combined forward-backward schedule invocation per native overlap step and zero for other methods. For Deliverance, each layer must execute two forward and two backward launches per step. The report checks the launch arguments, microbatch count, completed steps, loss and gradient norms. Finite values over this short run provide a numerical check. Assessing convergence requires a separate training study.

## Validation and calibration

Run the CPU tests independently from the repository root.

```bash
python -m pytest -q deliverance/tests
```

Both launchers run distributed replay checks before measurement. Training also checks standalone forward values and gradients on ragged and skewed routes. When `TRAIN_TRACE` points to the Qwen3-30B-A3B capture for layers 24 and 40 and the capture matches the process count, the launcher includes real-layer gradient checks.

[Calibration](../calibration.py) uses intermediate and late layers of the workload under study. It compares kernel candidates with a collective reference on fixed routes, selects a grouped GEMM configuration and fixes transfer parameters per layer. The default `joint` policy prioritizes matchings by their largest transfer. The policy remains fixed across all layers during calibration and measurement. Calibration time is excluded. The resulting measurements characterize execution after tuning on the workload itself. The standalone dispatcher uses built-in defaults unless a profile is supplied through `DELIVERANCE_TUNING`.

### Separating compute scheduling and communication overlap

The default schedule assigns tiles dynamically to compute blocks. Each received segment has separate counters for the two projections. A block can claim a second-projection tile after all first-projection tiles in that segment have been claimed. Execution waits for the corresponding first-projection row to complete. Transfer blocks remain dedicated to communication.

Calibration times the static reference and checks the queue output bitwise against it before token reduction. Both forward schedules share the selected settings and backward kernel. `calibrate/expert_counts.npz` records per-layer counts by source, destination and expert. `calibrate/tile_bounds.tsv` compares source-separated row tile counts with an ideal expert-major layout that combines all sources. The latter ignores readiness and repacking costs. The measured kernels retain the source-separated layout.

The column `latency_saved_pct_vs_joint` uses the static joint median as its reference. In prefill `effects.tsv`, `deliverance_vs_joint` measures the effect of dynamic tile assignment and `deliverance_vs_tbo` compares the default schedule with two-batch overlap. A positive difference indicates lower latency for the candidate.

## Reading the results

Each launcher writes a combined tab-separated table to `$OUT/results.tsv` and a separate table per workload. The [reporting code](../report.py) first takes the slowest rank for each trial, then computes the 10th percentile, median and 90th percentile across measured trials.

- **Prefill** uses CUDA events around the full GPT forward after rank synchronization. The interval excludes model loading, tokenization, request handling and sampling. Progress lines report rank 0 only. Use the table for comparisons across methods.
- **Training** uses synchronized wall time for an optimizer step, including forward, backward and the optimizer update. `peak_allocated_gib` is the largest PyTorch peak allocation across ranks and measured steps. Memory allocated outside PyTorch's allocator is excluded.

For a reference median of `T_ref` milliseconds and a method median of `T` milliseconds, speedup is `T_ref / T` and latency reduction is `100 * (1 - T / T_ref)` percent. At equal token counts, a 20% latency reduction corresponds to 1.25x throughput. The `meets_20pct` fields apply this threshold to the observed medians.

| Prefill measurement | Interpretation |
|---|---|
| `tokens`, `routed_tokens` | Useful prompt tokens and tokens entering routing per layer, respectively. The latter includes any routed padding before top-k expansion. |
| `tokens_per_s` | Useful prompt tokens divided by median forward time in seconds |
| `dispatch_GiB`, `return_GiB` | Median remote payload across all ranks and layers. Each remote assignment contributes `2H + 4` bytes on dispatch and `2H` bytes on return for model width `H`. One GiB is 2^30 bytes. |
| `payload_GB_per_s` | Sum of the two median payloads in decimal GB divided by median forward time in seconds. This rate includes computation time and excludes protocol traffic. It cannot establish physical link utilization. |
| `first_token_agreement` | Fraction of matching first tokens across all pairs of method and stock trials for the same prompt. Stock can score below one if its own outputs vary. |

Each prefill method records `warmup.csv`, `trials.csv`, `run.log` and the first measured trial's layer traffic matrices in `demands.npz`. Compare the first and last warmups and the two measured half-run medians for evidence of drift.

In each prefill workload's `effects.tsv`, a positive difference means Deliverance saved time. The `mw` row subtracts the Deliverance median from the serialized median. The `scheduling_vs_fixed` row uses fixed-order overlap as its reference. The report constructs 95% percentile intervals from 4,000 independent bootstrap resamples of each method's trials. These intervals describe timing variation within the measured processes on one fixed batch. They do not capture variation across prompt samples, process restarts or hardware configurations.
