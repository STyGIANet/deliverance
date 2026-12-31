"""Kernel time of each decomposition under synthetic demand skew.

Routing is synthetic and expert weights are random. The kernel, planner and launch are the
real ones, and every token is sent once per GPU. Run from <MEGATRON_ROOT> on free GPUs:

  python -m deliverance.exclusive python -m torch.distributed.run --nproc-per-node 8 \
    --module deliverance.skew --out local/skew.csv
"""

import argparse
import csv

import numpy as np
import torch
import torch.distributed as dist

PATTERNS = ("uniform", "hot_gpu", "hot_source", "pairs", "random")
STRENGTHS = (0.5, 1, 2, 3, 4)


def demand_bias(pattern, strength, ep, seed):
    """Return ([src, dst] routing bias, relative tokens per source). Same on every rank.

    uniform: no skew, so it shows the noise floor. It has no strength.
    hot_gpu: all sources prefer one GPU. hot_source: some ranks hold more tokens.
    pairs: every source prefers its own partner. random: each pair has its own bias.
    """
    rng = np.random.default_rng(seed)
    bias, tokens = np.zeros((ep, ep)), np.ones(ep)
    if pattern == "uniform":
        pass
    elif pattern == "hot_gpu":
        bias[:, rng.integers(ep)] = strength
    elif pattern == "hot_source":
        tokens = np.exp(strength / 2 * rng.standard_normal(ep))
    elif pattern == "pairs":
        partner = rng.permutation(ep)
        while np.any(partner == np.arange(ep)):  # A local partner needs no transfer.
            partner = rng.permutation(ep)
        bias[np.arange(ep), partner] = strength
    elif pattern == "random":
        bias = strength * rng.standard_normal((ep, ep))
    else:
        raise ValueError(f"Unknown pattern {pattern}")
    return bias, tokens / tokens.mean()


def routing(bias, tokens, experts, topk, generator):
    """Top-k of random scores plus this rank's bias towards each GPU."""
    device = generator.device
    noise = torch.rand((tokens, len(bias) * experts), device=device, generator=generator)
    gumbel = -(-noise.clamp(1e-9, 1 - 1e-7).log()).log()
    score = gumbel + torch.tensor(bias, device=device).float().repeat_interleave(experts)
    return torch.zeros_like(score, dtype=torch.bool).scatter_(1, score.topk(topk).indices, True)


def lockstep(rows, order):
    """Rows sent one after another if every round waits for its largest transfer."""
    return int(sum(rows[np.arange(len(rows)), perm].max() for perm in order))


def skew(rows):
    """(busiest port / mean port, largest pair / mean pair) of the remote rows."""
    remote = rows * (1 - np.eye(len(rows), dtype=rows.dtype))
    ports = np.concatenate((remote.sum(0), remote.sum(1)))
    return ports.max() / ports.mean(), remote.max() * len(rows) * (len(rows) - 1) / remote.sum()


def main():
    from deliverance import Deliverance, configure_kernel
    from deliverance.backend.unique import DECOMPOSITIONS, execute_unique, route_unique

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--patterns", nargs="+", default=PATTERNS, choices=PATTERNS)
    p.add_argument("--strengths", nargs="+", type=float, default=STRENGTHS)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--tokens", type=int, default=8192, help="mean tokens per GPU")
    p.add_argument("--experts", type=int, default=16, help="experts per GPU")
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--ffn", type=int, default=768)
    p.add_argument("--tuning", nargs=5, type=int, default=(64, 4, 4, 4, 4),
                   metavar=("ROWS", "STAGES", "STRIPES", "LANES", "SEGMENTS"))
    a = p.parse_args()
    torch.cuda.set_device(dist.get_node_local_rank())
    dist.init_process_group("nccl")
    ep, rank, group = dist.get_world_size(), dist.get_rank(), dist.group.WORLD
    configure_kernel(tuple(a.tuning))
    g = torch.Generator(device="cuda").manual_seed(rank)
    make = lambda *shape: (torch.randn(shape, device="cuda", generator=g) / a.hidden**0.5).bfloat16()
    weights = make(a.experts, 2 * a.ffn, a.hidden), make(a.experts, a.hidden, a.ffn)
    layer, order, out = Deliverance(), np.random.default_rng(0), []
    points = [
        (p, s, i)
        for p in a.patterns
        for s in ((0,) if p == "uniform" else a.strengths)
        for i in range(a.seeds)
    ]
    for pattern, strength, seed in points:
        bias, share = demand_bias(pattern, strength, ep, seed)
        m = routing(bias[rank], max(1, round(a.tokens * share[rank])), a.experts, a.topk, g)
        weight = torch.rand(m.shape, device="cuda", generator=g) * m
        x = torch.randn((len(m), a.hidden), device="cuda", generator=g).bfloat16()
        times, routes, ref = {d: [] for d in DECOMPOSITIONS}, {}, None
        with torch.inference_mode():
            for repeat in range(-1, a.repeats):  # The first pass warms up and checks outputs.
                for i in order.permutation(len(DECOMPOSITIONS)):
                    name = DECOMPOSITIONS[i]
                    route = routes[name] = route_unique(m, weight, group, tuple(a.tuning), name)
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    start.record()
                    y = execute_unique(layer, x, route, weights)
                    end.record()
                    torch.cuda.synchronize()
                    ms = torch.tensor(start.elapsed_time(end), device="cuda")
                    dist.all_reduce(ms, op=dist.ReduceOp.MAX)
                    if repeat >= 0:
                        times[name].append(ms.item())
                        continue
                    ref = y.clone() if ref is None else ref
                    error = (y.float() - ref.float()).norm() / ref.float().norm()
                    dist.all_reduce(error, op=dist.ReduceOp.MAX)
                    if not error < 5e-3:
                        raise RuntimeError(f"{name} differs by {error.item()} at {pattern}")
        rows = routes["max_weight"].unique
        port, pair = skew(rows)
        row = dict(pattern=pattern, strength=strength, seed=seed)
        row |= dict(port_skew=f"{port:.3f}", pair_skew=f"{pair:.3f}")
        row |= {f"{d}_ms": f"{np.median(v):.3f}" for d, v in times.items()}
        row |= {f"{d}_lockstep_rows": lockstep(rows, routes[d].order) for d in DECOMPOSITIONS}
        out.append(row)
    if rank == 0:
        with open(a.out, "w") as f:
            w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        print(f"Wrote {len(out)} points to {a.out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
