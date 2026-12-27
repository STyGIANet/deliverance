"""Extract rank cuts from a saved topology. No GPU calls at import time."""

import json
import re


def cuts_from_text(text, devices):
    """Use reciprocal PIX and same-NUMA equivalence groups. Omit ambiguous groups."""
    if len(devices) != 8 or len(set(devices)) != 8:
        raise ValueError("Expected eight distinct physical GPU indices")
    table = {}
    for line in text.splitlines():
        words = line.split()
        if words and re.fullmatch(r"GPU[0-9]+", words[0]) and "X" in words:
            table[int(words[0][3:])] = words[1:]
    if any(
        d not in table or len(table[d]) <= max(devices) or table[d][d] != "X"
        for d in devices
    ):
        raise ValueError("Topology columns do not match device indices")
    cuts = set()
    for links in ({"X", "PIX"}, {"X", "PIX", "PXB", "PHB", "NODE"}):
        groups = [
            sum(1 << j for j, b in enumerate(devices) if table[a][b] in links)
            for a in devices
        ]
        for mask in groups:
            if 1 < mask.bit_count() < 7 and all(
                groups[j] == mask for j in range(8) if mask >> j & 1
            ):
                cuts.add(min(mask, 255 ^ mask))
    return sorted(cuts)


def pack_cuts(cuts):
    if len(cuts) > 8 or any(not 0 < m < 255 for m in cuts):
        raise ValueError("Invalid directed-cut masks")
    return sum(int(m) << (8 * i) for i, m in enumerate(cuts))


def runtime_cuts(out):
    """Run once outside timing. Translate CUDA rank order via UUID, never index assumptions."""
    import torch
    import torch.distributed as dist

    def normalize(s):
        return str(s).lower().removeprefix("gpu-").replace("-", "").strip()

    uuids = [None] * 8
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    dist.all_gather_object(uuids, normalize(getattr(device, "uuid", "")))
    record = [None]
    if dist.get_rank() == 0:
        try:
            mapping = {}
            for line in (out / "gpu-uuid.csv").read_text().splitlines():
                i, uuid = line.split(",")
                mapping[normalize(uuid.strip())] = int(i)
            devices = [mapping[u] for u in uuids]
            cuts = cuts_from_text((out / "topology.txt").read_text(), devices)
            record[0] = dict(devices=devices, cuts=cuts)
        except (OSError, KeyError, ValueError) as exc:
            record[0] = dict(cuts=[], reason=f"Unverified rank topology: {exc}")
    dist.broadcast_object_list(record, src=0)
    if dist.get_rank() == 0:
        (out / "rank-cuts.json").write_text(json.dumps(record[0], indent=2))
        print("Rank topology", record[0], flush=True)
    return pack_cuts(record[0]["cuts"])
