"""Deliverance wrapper around examples/inference/offline_inference.py.

Adds --prefill-warmup without modifying the upstream script: it replaces two of the upstream
module's functions (the argument provider and the sync runner), which upstream main() looks up
by name when it runs, then calls upstream main(). Everything else is upstream's.

Run it like the upstream script, from the repository root (run_moe_inference.sh does this):

    python -m torch.distributed.run --nproc-per-node 8 deliverance/scripts/offline_inference.py \
        --load <ckpt> --use-coordinator ... --prefill-warmup

--prefill-warmup: before the timed run, prefill the same prompts (one generated token) in a
separate, throw-away engine session with MoE phase timing paused. See
deliverance/docs/moe-timing.md, "Prefill warmup".

Strict legacy loads: Megatron's legacy (torch format) checkpoint loader retries a failed strict
load non-strictly, printing "load_return: ..." and leaving any parameter the checkpoint lacks at
its random initial value. The wrapper replaces megatron.inference.utils.load_checkpoint with a
version that aborts when that happens. torch_dist loads are made strict by the launcher instead
(--dist-ckpt-strictness raise_all). See deliverance/docs/moe-inference.md, "Strict loading".
"""

import contextlib
import dataclasses
import gc
import io
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
)

import examples.inference.offline_inference as base
import megatron.inference.utils as inference_utils
from examples.inference.utils import get_curr_time
from megatron.core.inference.apis import MegatronLLM
from megatron.core.transformer.moe.moe_timing import set_moe_phase_timing_enabled

# Fail at start-up, not silently without a warmup, if upstream renames what we replace.
for _name in ("add_offline_inference_args", "_run_sync", "_run_async", "main"):
    assert hasattr(base, _name), f"upstream offline_inference.py no longer has {_name}()"
assert hasattr(inference_utils, "load_checkpoint"), (
    "megatron.inference.utils no longer imports load_checkpoint; the strict-load guard needs it"
)
_upstream_add_args = base.add_offline_inference_args
_upstream_run_sync = base._run_sync
_upstream_run_async = base._run_async


# Printed by megatron/training/checkpointing.py (load_model_state_dict) when a strict legacy load
# fails and is retried non-strictly.
NON_STRICT_MARKER = "load_return:"


class _Tee(io.TextIOBase):
    """Writes through to a stream and keeps a copy."""

    def __init__(self, stream):
        self.stream = stream
        self.copy = io.StringIO()

    def write(self, text):
        self.stream.write(text)
        self.copy.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()


def guard_strict_load(load_fn):
    """Wrap a checkpoint-loading function so it raises if the load fell back to non-strict."""

    def guarded(*args, **kwargs):
        tee = _Tee(sys.stdout)
        with contextlib.redirect_stdout(tee):
            result = load_fn(*args, **kwargs)
        if NON_STRICT_MARKER in tee.copy.getvalue():
            raise RuntimeError(
                "checkpoint load fell back to non-strict (see 'load_return:' above): some "
                "parameters would keep their random initial values. Check the model args."
            )
        return result

    return guarded


def add_args(parser):
    """Upstream arguments plus --prefill-warmup."""
    parser = _upstream_add_args(parser)
    group = parser.add_argument_group(title="Deliverance")
    group.add_argument(
        "--prefill-warmup",
        action="store_true",
        default=False,
        help="Before the timed run, prefill the same prompts (one generated token) in a "
        "throw-away engine session, so first-use costs (NCCL connections, kernel caches, "
        "allocator growth) fall outside it. MoE phase timing is paused during the warmup.",
    )
    return parser


def prefill_warmup(args, model, tokenizer, inference_config, prompts_list, sampling_params):
    """Prefill every prompt once in its own engine session, untimed.

    A separate session because in coordinator mode only the primary rank calls generate(): the
    other ranks run the engine loop and only learn that the warmup is over when the session ends,
    which is where MoE phase timing is resumed on every rank. Reuses the timed run's prompts so
    the warmup hits the same shapes and token routing. Assumes prefix caching is off (the
    default); with it on, the timed run would reuse the warmup's KV cache.
    """
    assert not inference_config.enable_prefix_caching, "--prefill-warmup needs prefix caching off"
    set_moe_phase_timing_enabled(False)
    warmup_params = dataclasses.replace(sampling_params, num_tokens_to_generate=1)
    t = get_curr_time(do_broadcast=False)
    with MegatronLLM(
        model=model,
        tokenizer=tokenizer,
        inference_config=inference_config,
        use_coordinator=args.use_coordinator,
        coordinator_host=args.coordinator_host,
        coordinator_port=args.coordinator_port,
    ) as llm:
        if llm.is_primary_rank:
            llm.generate(prompts_list, warmup_params)
            torch.cuda.synchronize()
    # Free the warmup engine's KV cache before the timed session allocates its own. No
    # empty_cache(): the caching allocator keeps the freed blocks, so the timed session reuses
    # them (same KV size, same activation shapes) instead of growing the allocator again.
    del llm
    gc.collect()
    dist.barrier()
    set_moe_phase_timing_enabled(True)
    if dist.get_rank() == 0:
        print(
            f"Prefill warmup: {len(prompts_list)} prompts in "
            f"{get_curr_time(do_broadcast=False) - t:.3f}s (untimed); "
            f"{torch.cuda.memory_allocated() / 1024**3:.1f} GB allocated after teardown"
        )


def run_sync(args, model, tokenizer, inference_config, requests, prompts_list, sampling_params):
    """Upstream sync runner, preceded by the warmup session when --prefill-warmup is given."""
    if os.getenv("DELIVERANCE_FULL_FORWARD"):
        # Upstream resolves max_sequence_length from requests. Check the actual
        # Megatron tokenization against the preflight before launching inference.
        import json
        from pathlib import Path

        from deliverance.prefill import prefill

        directory = Path(os.environ["DELIVERANCE_FULL_FORWARD"])
        report = json.loads((directory / "context.json").read_text())
        if [len(r.prompt_tokens) for r in requests] != report["lengths"]:
            raise ValueError("Megatron prompt lengths differ from preflight")
        if inference_config.max_sequence_length > report["limit"]:
            raise ValueError("Runtime context exceeds the configured position limit")
        inference_config.ep_consensus_interval = 1
        return prefill(model, tokenizer, inference_config, prompts_list, sampling_params)
    if args.prefill_warmup:
        prefill_warmup(args, model, tokenizer, inference_config, prompts_list, sampling_params)
    _upstream_run_sync(args, model, tokenizer, inference_config, requests, prompts_list,
                       sampling_params)


async def run_async(args, *rest):
    if os.getenv("DELIVERANCE_ONLINE_OUT"):
        from deliverance.online import run

        return await run(args, *rest)
    """Upstream async runner; the warmup is only implemented for the sync path."""
    if args.prefill_warmup:
        raise ValueError("--prefill-warmup is not supported with --async-mode")
    await _upstream_run_async(args, *rest)


base.add_offline_inference_args = add_args
inference_utils.load_checkpoint = guard_strict_load(inference_utils.load_checkpoint)
base._run_sync = run_sync
base._run_async = run_async

if __name__ == "__main__":
    base.main()
    if dist.is_initialized():
        dist.destroy_process_group()
