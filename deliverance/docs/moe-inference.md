# Eight-GPU MoE inference

Run from `<MEGATRON_ROOT>` with the venv activated (`source .venv/bin/activate`). The venv's
`activate` sets the shared roots (see [install.md](install.md)).

## Quick start

```bash
# Default: TP=1, PP=1, EP=8 on 8 GPUs. Downloads and converts the model on first use.
bash deliverance/scripts/run_moe_inference.sh \
  --model mistralai/Mixtral-8x7B-v0.1 --dataset gsm8k --samples 4 --max-new-tokens 8

# Same, with MoE phase timing (see moe-timing.md)
bash deliverance/scripts/run_moe_inference.sh \
  --model mistralai/Mixtral-8x7B-v0.1 --dataset gsm8k --samples 4 --max-new-tokens 8 \
  --timing-dir local/moe-timing/$(date +%Y%m%d-%H%M%S)
```

Add `--dry-run` to print what would run, including any download or conversion, without doing it.
`--help` lists every option.

## Model resolution

`--model` is resolved by `deliverance/scripts/model_setup.py`, in this order:

1. **A path** to a Megatron checkpoint directory.
2. **A checkpoint name** under `DELIVERANCE_CKPT_ROOT` (default
   `/depot/shared/megatron-checkpoints`), e.g. `mixtral-8x7b-tp4-pp1-ep1`.
3. **A Hugging Face repo ID** (`org/name`). This needs a model descriptor,
   `deliverance/models/<org>/<name>.toml` (see [Adding a model](#adding-a-model)). The checkpoint
   directory depends on the descriptor's converter:
   - `tools_checkpoint` (legacy format): `<ckpt_root>/<lowercased name>-tp<T>-pp<P>-ep<E>`
   - `bridge` (`torch_dist` format): `<ckpt_root>/<lowercased name>`, no suffix, because
     `torch_dist` reshards at load time

   If that directory exists it is used as is (no download, no conversion). Otherwise the model is
   [prepared](#preparing-checkpoints) first, then inference starts.

Routes 1 and 2 never convert. Hugging Face safetensors directories are rejected; pass the repo ID
instead.

Descriptors available now:

| Descriptor | Converter | Checkpoint |
|---|---|---|
| `mistralai/Mixtral-8x7B-v0.1` | `tools_checkpoint` | `mixtral-8x7b-v0.1-tp1-pp1-ep8` (exists) |
| `Qwen/Qwen3-30B-A3B` | `bridge` | `qwen3-30b-a3b` (exists, 57G) |

## Parallelism

`--tp`, `--pp` and `--ep` default to 1, 1 and 8; `--gpus` defaults to 8.

Legacy (`torch` format) checkpoints cannot be resharded while loading, so their shard directories
(`mp_rank_TT[_PPP][_EEE]`) must match the requested TP/PP/EP exactly; the launcher checks this before
starting. To run another layout of a legacy model, pass the repo ID with the new sizes and it
converts a matching checkpoint. The older EP=1 checkpoints (`mixtral-8x7b-tp{1,4,8}-pp1-ep1`) need
`--ep 1` and the matching `--tp`. `torch_dist` checkpoints accept any layout.

## Model args and tokenizer

Every checkpoint made by `model_setup.py` has a sidecar, `deliverance_model.json`, recording the HF
repo and revision, the converter, the tokenizer, and a frozen copy of the descriptor's
`megatron_args`. The launcher reads it automatically:

- **Legacy checkpoints** store their Megatron args, so the launcher passes `--use-checkpoint-args`
  and the descriptor's `megatron_args` is empty.
- **Bridge (`torch_dist`) checkpoints** store no Megatron args, and `--use-checkpoint-args` would
  restore only a whitelist of them anyway (`megatron/training/checkpointing.py`,
  `load_args_from_checkpoint`). The launcher passes the sidecar's `megatron_args` instead. If the
  descriptor has changed since conversion, the sidecar copy still wins and a warning is printed.

Checkpoints made by the former `prepare_checkpoint.sh` have `deliverance_source.json` instead,
which is read as a legacy checkpoint with that tokenizer. For the older EP=1 checkpoints, which
have no sidecar and whose stored tokenizer path points into a container, pass it explicitly:

```bash
  --tokenizer-type Llama2Tokenizer \
  --tokenizer-model /depot/shared/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model
```

## Strict loading

A parameter that the model has but the checkpoint lacks must not keep its random initial value:
in an MoE that silently corrupts routing, and with it the demand matrix. So no load may fall back
to non-strict:

- **`torch_dist`:** the launcher passes `--dist-ckpt-strictness raise_all`, so a missing or
  unexpected tensor fails before any forward pass. (Megatron's `log_unexpected` would only warn
  and leave the missing tensors random; `megatron/core/dist_checkpointing/validation.py`.)
- **Legacy:** Megatron's legacy loader tries a strict load and, on error, silently retries
  non-strict, printing `load_return:`. The wrapper `deliverance/scripts/offline_inference.py`
  watches stdout during the load and aborts if that marker appears.

What no load check catches: args that change behaviour but no parameter shape (router top-k,
score function, rope base, norm epsilon). Those must be right in the descriptor; take them from an
upstream preset or the model's `config.json`, never guess them.

## Pinned settings and pass-through

The launcher passes `--transformer-impl transformer_engine` and `--moe-token-dispatcher-type`
(`--dispatcher`, default `alltoall`) explicitly so runs compare the same layer implementation;
`--use-checkpoint-args` does not override either. Anything after `--` goes to Megatron unchanged.

## Outputs

- Results JSON: `local/moe-inference-results/<timestamp>.json` by default, or `--output PATH`. An
  existing file is never overwritten.
- `<output>.manifest.json`: command, git commit/branch/dirty flag, model resolution, parallelism,
  package versions and `CUDA_*`/`NCCL_*`/`MOE_*`/`DELIVERANCE_*`/`TORCH_*`/`NVTE_*` environment.
- `<output>.diff`: `git diff HEAD` when the tree has uncommitted tracked changes.

## Preparing checkpoints

`run_moe_inference.sh` calls `model_setup.py ensure`; it can also run alone. `--dry-run` prints the
planned download and conversion without doing either:

```bash
python deliverance/scripts/model_setup.py ensure --model Qwen/Qwen3-30B-A3B --dry-run
python deliverance/scripts/model_setup.py ensure --model mistralai/Mixtral-8x7B-v0.1 --tp 1 --pp 1 --ep 8
```

For a repo ID whose checkpoint does not exist yet:

1. Fetches only `config.json` and checks, before the full download, that its `architectures`
   matches the descriptor and that the converter can handle it (Bridge's `can_handle`, or
   `model_type == mixtral` with experts divisible by EP).
2. Downloads the descriptor's `hf_include` files into the shared HF hub cache (`HF_HUB_CACHE`),
   unless the cached snapshot already has every shard.
3. Converts into `<checkpoint>.incoming`, verifies the result, writes `deliverance_model.json`,
   then renames it into place. An existing `.incoming` is never reused: delete it after a failed
   run.

Files are written with `umask 002` so the shared group can use them.

### `tools_checkpoint` (Mixtral, legacy format)

Runs `tools/checkpoint/convert.py` (`mixtral_hf` loader, `core` saver) in `.venv`, then checks every
shard (the converter ignores the saver's exit status).

- Only Mixtral: it is the only HF MoE loader in `tools/checkpoint`.
- The loader needs **transformers 4.x >= 4.36** (4.57.6 is known good; transformers 5 fused the
  expert weights and renamed the MoE block). The script checks but never changes the venv.
- With EP > 1 every shard holds a full copy of the attention and embedding weights (the legacy
  format writes each rank's complete state dict), so EP=8 Mixtral is 108 GB on disk versus 87 GB.

Verified on 2026-10-27: Mixtral EP=8 conversion, then a 4-prompt gsm8k run produced token IDs
identical to the TP=4/EP=1 checkpoint, with 608 timing rows per rank.

### `bridge` (everything else, `torch_dist` format)

Runs `deliverance/scripts/convert_bridge.py` (Megatron-Bridge `AutoBridge.import_ckpt`) in its own
venv, `DELIVERANCE_BRIDGE_VENV` (default `/depot/deliverance/venvs/bridge`; Bridge needs
transformers 5, `.venv` keeps 4.x for `tools_checkpoint`). It is activated, not just called,
because Bridge needs the venv's cuDNN on `LD_LIBRARY_PATH`. Checks the tracker and
`iter_*/metadata.json` afterwards.

- Bridge has one hand-written bridge class per HF architecture, so "HF format" is not enough: the
  architecture must be one Bridge 0.7.0 supports. Not supported: Mixtral (never had a bridge) and
  DeepSeek V2 (removed in 0.7.0; the V2-Lite attention also cannot be built by core, see
  [bridge-conversion-handoff.md](bridge-conversion-handoff.md)).
- One conversion serves every TP/PP/EP layout.

## Adding a model

1. Check Bridge supports the architecture (`architectures` in the model's `config.json`):

   ```bash
   source /depot/deliverance/venvs/bridge/bin/activate
   python -c "from megatron.bridge import AutoBridge; print(AutoBridge.can_handle('<org>/<name>'))"
   deactivate
   ```

2. Write `deliverance/models/<org>/<name>.toml`:

   ```toml
   hf_repo = "<org>/<name>"
   converter = "bridge"                      # or "tools_checkpoint" (Mixtral only)
   architecture = "<Arch>ForCausalLM"        # must appear in config.json "architectures"
   tokenizer_type = "HuggingFaceTokenizer"   # tokenizer path = the HF snapshot
   hf_include = ["*.json", "*.safetensors", "*.txt"]   # optional; files to download
   # Source: examples/post_training/modelopt/conf/<org>/<name>.sh (architecture flags only)
   megatron_args = ["--num-layers", "...", ...]
   ```

   Take `megatron_args` from the upstream preset in
   `examples/post_training/modelopt/conf/<org>/<name>.sh` where one exists, and check each value
   against `config.json`. Leave out flags the launcher owns (parallel sizes, precision,
   dispatcher, `--transformer-impl`, tokenizer, `--load`, strictness) and training-only flags
   (aux loss, sequence parallel, save interval); `model_setup.py` rejects them.

3. Dry run, then the real run. The first real run downloads and converts:

   ```bash
   bash deliverance/scripts/run_moe_inference.sh --model <org>/<name> --dataset longbench_qasper --dry-run
   bash deliverance/scripts/run_moe_inference.sh --model <org>/<name> --dataset longbench_qasper \
     --samples 4 --max-new-tokens 16
   ```

   A wrong arg that changes a parameter shape or name fails at load (strict loading); check the
   generated text is coherent to catch the rest.

Verified on 2026-12-24: Qwen3-30B-A3B downloaded and converted on first use (57G, 30.53B
parameters), loaded with `raise_all` at TP=1 PP=1 EP=8, and 4 longbench prompts gave coherent,
on-topic answers.

Tests (CPU only):

```bash
python -m pytest -q deliverance/scripts/tests/test_model_setup.py
bash deliverance/scripts/tests/test_run_moe_inference.sh
```

## Stretch goal: Bridge as the only converter

Write a Mixtral bridge so `tools_checkpoint` can be dropped and every checkpoint is `torch_dist`,
loaded with `raise_all` and reshardable (one Mixtral checkpoint for every layout, no legacy
stdout guard, no transformers 4.x requirement in `.venv`).

- Template: Bridge's `megatron/bridge/models/qwen/qwen3_moe_bridge.py` (in the Bridge venv).
  Mixtral is Mistral GQA attention without QK-norm, 8 experts, top-2 softmax routing, no shared
  experts; its HF expert weights are `block_sparse_moe.experts.*.w1/w2/w3` and the router
  `block_sparse_moe.gate`.
- Validate against the existing legacy checkpoint `mixtral-8x7b-v0.1-tp1-pp1-ep8`: the same
  longbench prompts must give identical token IDs (ideally identical tensors after load).
- Then switch the Mixtral descriptor to `converter = "bridge"` and remove the `tools_checkpoint`
  backend from `model_setup.py`.
