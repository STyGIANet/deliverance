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


CUT_RECURSE = "recurse"
BW_RECURSE = "bwrecurse"
ONLINE_METHODS = ("stock", "tbo_prefill", "deliverance", "cyclic", CUT_RECURSE, BW_RECURSE)

COMPUTE_SCHEDULES = {
    "persistent_mw": "static",
    "deliverance": "queue",
    "cyclic": "queue",
    CUT_RECURSE: "queue",
    BW_RECURSE: "queue",
}


METHODS = ("stock", "bvn", "original_mw", "persistent_mw_serial", "persistent_mw_fixed",
           "persistent_mw", "deliverance")
# Prefill only, and not part of the default comparison. These send each token once per GPU.
UNIQUE_METHOD = "deliverance_unique"
# The same kernel with other matchings.
UNIQUE_KERNELS = {
    UNIQUE_METHOD: "max_weight",
    "deliverance_unique_round_robin": "round_robin",
    "deliverance_unique_round_robin_oblivious": "round_robin_oblivious",
    # Max-weight inside each half of the server, then max-weight across the cut between them.
    "deliverance_unique_min_cut": "min_cut",
    # The same matchings, alternating between the cut and the halves to overlap them.
    "deliverance_unique_min_cut_overlap": "min_cut_overlap",
    # Analysis only. Reads the GPU numbering from DELIVERANCE_GPU_ORDER, such as 0,4,1,5,2,6,3,7.
    "deliverance_unique_round_robin_renumbered": "round_robin_oblivious",
}
UNIQUE_METHODS = ("stock_unique", "tbo_prefill_unique", "bvn_unique", *UNIQUE_KERNELS)
MEGAKERNEL_METHODS = (*METHODS[3:], "cyclic", CUT_RECURSE, BW_RECURSE, *UNIQUE_KERNELS)
TRAIN_METHODS = ("stock", "megatron_ep_overlap", "persistent_mw", "deliverance", "bvn", "original_mw")
