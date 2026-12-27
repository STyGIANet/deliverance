"""Shared method names for the matched Megatron benchmarks."""

import os


def scheduling_policy():
    policy = os.environ.get("DELIVERANCE_POLICY", "joint")
    if policy not in ("joint", "joint_cut"):
        raise ValueError("DELIVERANCE_POLICY must be joint or joint_cut")
    return policy


METHODS = (
    "stock",
    "bvn",
    "original_mw",
    "persistent_mw_serial",
    "persistent_mw_fixed",
    "persistent_mw",
)


TRAIN_METHODS = ("stock", "megatron_ep_overlap", "persistent_mw", "bvn", "original_mw")
