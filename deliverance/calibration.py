"""Calibrate the EP8 backend on the loaded checkpoint before timing."""

import json
import random

import numpy as np
import torch
import torch.distributed as dist

from deliverance.controls import make_bank

# The search is internal. Each complete model run consumes one frozen winner.
CANDIDATES = tuple(
    (m, stages, stripes, lanes, segments)
    for m in (32, 64)
    for stages in (3, 4)
    for stripes, lanes, segments in (
        (16, 1, 1),
        (16, 2, 1),
        (4, 4, 1),
        (8, 4, 1),
        (4, 7, 1),
        (8, 7, 1),
        (4, 4, 2),
        (4, 4, 4),
        (8, 4, 2),
        (8, 4, 4),
    )
)


def timed(call):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    dist.barrier()
    start.record()
    y = call()
    end.record()
    end.synchronize()
    elapsed = torch.tensor(start.elapsed_time(end), device="cuda")
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    del y
    return elapsed.item()


@torch.no_grad()
def tune(inputs, layers, bank):
    """Use two real layers from the first batch. Keep routing fixed during each sweep."""
    from deliverance import configure_kernel

    trials = {c: {i: [] for i in inputs} for c in CANDIDATES}
    for layer, x in inputs.items():
        model = layers[layer]
        probs, mask = model.route(x)

        if dist.get_rank() == 0:
            print(
                f"Checking and timing {len(CANDIDATES)} configurations on layer {layer + 1}",
                flush=True,
            )

        def run(d):
            model.token_dispatcher = d
            packed, weights = model.preprocess(x, probs, mask)
            if d.use_decomposed:
                output = d.dispatch_compute_combine(packed, weights, model.experts)
            else:
                dispatched = model.dispatch(packed, weights)
                expert_output, _ = model.routed_experts_compute(*dispatched)
                output = model.combine(expert_output)
            return model.postprocess(output, None)

        ref = run(bank["stock"][layer])
        d = bank["persistent_mw"][layer]
        # Repeat in independently shuffled blocks on a common seed across ranks.
        # Changing configuration, compilation and the validation call are untimed.
        rng = np.random.default_rng(14026 + layer)
        for block in range(3):
            for i in rng.permutation(len(CANDIDATES)):
                key = CANDIDATES[i]
                configure_kernel(key)
                y = run(d)
                if block == 0:
                    err = (
                        y.float() - ref.float()
                    ).norm() / ref.float().norm().clamp_min(1e-7)
                    dist.all_reduce(err, op=dist.ReduceOp.MAX)
                    if not err.item() < 0.02:
                        raise RuntimeError(
                            f"Layer {layer} configuration {key} relative error {err}"
                        )
                for _ in range(3):
                    trials[key][layer].append(timed(lambda: run(d)))
        model.token_dispatcher = bank["stock"][layer]
    # Equal-weight sum of the two layer medians in ms, maximum rank per trial.
    scores = {
        key: sum(float(np.median(v)) for v in layers.values())
        for key, layers in trials.items()
    }
    if not all(np.isfinite(t) and t > 0 for t in scores.values()):
        raise RuntimeError("Invalid tuning data")
    selected = min(scores, key=scores.get)
    winner = torch.tensor(selected, dtype=torch.int32, device="cuda")
    dist.broadcast(winner, 0)
    selected = tuple(winner.tolist())
    configure_kernel(selected)
    if dist.get_rank() == 0:
        print(
            "Selected rows / pipeline stages / stripes per matching / concurrent matchings / segments",
            selected,
            flush=True,
        )
    return {
        "selected": selected,
        "layers": list(inputs),
        "device": torch.cuda.get_device_name(),
        "candidates": [
            dict(config=k, score_ms=scores[k], layer_trials_ms=v)
            for k, v in trials.items()
        ],
    }


class Calibration:
    """Select one common transfer configuration per layer before measurement."""

    def __init__(self, layers, bank, out):
        self.layers, self.bank, self.out = layers, bank, out
        self.policy = bank["persistent_mw"][0].persistent_policy
        self.probes = make_bank(layers, ("persistent_mw",))
        for probe, dispatcher in zip(
            self.probes["persistent_mw"], bank["persistent_mw"], strict=True
        ):
            if dispatcher.persistent_policy != self.policy:
                raise ValueError("Expected one scheduling policy across all layers")
            probe.persistent_policy = self.policy
            probe.persistent_cuts = dispatcher.persistent_cuts
        self.phase = "capture"
        self.step = 0
        self.jobs = [None]
        self.inputs = {}
        self.hooks = []
        # Mid and late layers, sampled at the actual sequence length and model width.
        for i in sorted({len(layers) // 2, 5 * len(layers) // 6}):

            def capture(module, args, kwargs, index=i):
                x = args[0] if args else kwargs["hidden_states"]
                self.inputs[index] = x.detach().clone()

            self.hooks.append(
                layers[i].register_forward_pre_hook(capture, with_kwargs=True)
            )

    def _start_transfer(self):
        from deliverance import current_tuning

        active = current_tuning()

        configs = [tuple(c["config"]) for c in self.tuning["candidates"]]
        self.configs = [c for c in configs if c[:2] == active[:2]]
        if active not in self.configs:
            raise RuntimeError(
                "Missing active GEMM in validated transfer configurations"
            )
        self.phase = "transfer"
        self.jobs = []
        rng = random.Random(1234)
        for rep in range(-1, 3):
            block = [(rep, c) for c in self.configs]
            rng.shuffle(block)
            self.jobs.extend(block)
        self.step = 0
        self.samples = []
        self.hooks = []
        for layer in self.layers:
            self.hooks.extend(
                (
                    layer.register_forward_pre_hook(self.start_layer),
                    layer.register_forward_hook(self.end_layer),
                )
            )

    def start_layer(self, module, args):
        pair = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        self.events.append(pair)
        pair[0].record()

    def end_layer(self, module, args, result):
        self.events[-1][1].record()

    @property
    def active(self):
        return self.step < len(self.jobs)

    def begin(self):
        if self.phase == "capture":
            for layer, d in zip(self.layers, self.bank["stock"], strict=True):
                layer.token_dispatcher = d
            return
        self.events = []
        _, config = self.jobs[self.step]
        for layer, dispatcher in zip(
            self.layers, self.probes["persistent_mw"], strict=True
        ):
            dispatcher.persistent_tuning = config
            layer.token_dispatcher = dispatcher

    def finish(self):
        if self.phase == "capture":
            if len(self.inputs) != len(self.hooks):
                raise RuntimeError("Missing calibration inputs")
            for hook in self.hooks:
                hook.remove()
            self.tuning = tune(
                self.inputs, self.layers, self.probes | {"stock": self.bank["stock"]}
            )
            self.inputs.clear()
            if dist.get_rank() == 0:
                (self.out / "tuning.json").write_text(json.dumps(self.tuning, indent=2))
            self._start_transfer()
            return
        if len(self.events) != len(self.layers):
            raise RuntimeError("Calibration requires one pass through all layers")
        torch.cuda.synchronize()
        self.samples.append([s.elapsed_time(e) for s, e in self.events])
        self.step += 1
        if dist.get_rank() == 0 and self.step % 10 == 0:
            print(f"{self.phase} calibration {self.step}/{len(self.jobs)}", flush=True)
        if self.active:
            return
        times = torch.tensor(self.samples, device="cuda")
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        times = times.cpu()
        if not torch.isfinite(times).all() or (times <= 0).any():
            raise RuntimeError("Invalid calibration sample")
        scores = torch.stack(
            [
                times[
                    [
                        i
                        for i, (rep, key) in enumerate(self.jobs)
                        if rep >= 0 and key == config
                    ]
                ]
                .median(0)
                .values
                for config in self.configs
            ]
        )
        choices = [self.configs[i] for i in scores.argmin(0).tolist()]
        if dist.get_rank() == 0:
            (self.out / "transfer.json").write_text(
                json.dumps(
                    dict(
                        policy=self.policy,
                        jobs=self.jobs,
                        max_rank_ms=times.tolist(),
                        selected=choices,
                    ),
                    indent=2,
                )
            )
        for name, dispatchers in self.bank.items():
            if name.startswith("persistent_"):
                for dispatcher, config in zip(dispatchers, choices, strict=True):
                    dispatcher.persistent_tuning = config
        for hook in self.hooks:
            hook.remove()
        self.probes.clear()
        if dist.get_rank() == 0:
            print(
                f"Deliverance MW uses {self.policy} on every layer. Transfer settings frozen.",
                flush=True,
            )
