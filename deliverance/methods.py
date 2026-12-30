"""Shared method names for the matched Megatron benchmarks."""

import json


def record_placement(out, hidden):
    """Check the rank mapping independently of scheduling."""
    import torch
    import torch.distributed as dist

    uuids = [None] * dist.get_world_size()
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    dist.all_gather_object(uuids, str(device.uuid))
    if len(set(uuids)) != len(uuids):
        raise RuntimeError("Duplicate GPUs in the benchmark group")
    placement = dict(uuids=uuids, hidden=hidden)
    if dist.get_rank() == 0:
        (out / "placement.json").write_text(json.dumps(placement, indent=2))
    return placement


COMPUTE_SCHEDULES = {
    "persistent_mw": "static",
    "deliverance": "queue",
}


METHODS = ("stock", "bvn", "original_mw", "persistent_mw_serial", "persistent_mw_fixed", *COMPUTE_SCHEDULES)
# Prefill only, and not part of the default comparison. These send each token once per GPU.
UNIQUE_METHOD = "deliverance_unique"
UNIQUE_METHODS = ("stock_unique", "tbo_prefill_unique", UNIQUE_METHOD)
MEGAKERNEL_METHODS = (*METHODS[3:], UNIQUE_METHOD)
TRAIN_METHODS = ("stock", "megatron_ep_overlap", *COMPUTE_SCHEDULES, "bvn", "original_mw")
