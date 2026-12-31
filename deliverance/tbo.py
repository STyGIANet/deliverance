"""Qwen3 prefill TBO using Megatron's dynamic attention, alltoall and grouped experts."""

from copy import copy
from itertools import accumulate
from types import SimpleNamespace

import torch
import torch.distributed as dist


def request_cut(lengths):
    """Prefer a whole-request cut within 48-52%, otherwise chunk a long request."""
    total = sum(lengths)
    if total < 2 or min(lengths) <= 0:
        raise ValueError("TBO requires at least two useful prefill tokens on each rank")
    cuts = list(accumulate(lengths))[:-1]
    boundary = min(cuts, key=lambda x: abs(2 * x - total), default=0)
    return boundary if 48 * total <= 100 * boundary <= 52 * total else total // 2


def split_context(parent):
    """Make attention views once per prefill. The parent owns all KV pages."""
    active = slice(parent.paused_request_count, parent.total_request_count)
    lengths = parent.request_query_lengths[active].tolist()
    offsets = parent.request_kv_length_offsets[active].tolist()
    if (
        parent.using_cuda_graph_this_step()
        or parent.num_prefill_requests != len(lengths)
        or parent.active_token_count != sum(lengths)
        or parent.cache_mla_latent
    ):
        raise ValueError("TBO requires eager, prefill-only dynamic MHA")
    cut = request_cut(lengths)
    ends = list(accumulate(lengths))
    table = parent.active_attn_metadata["mha_metadata"].state_data["block_table"]
    parts = []
    for lo, hi, padded_end in (
        (0, cut, cut),
        (cut, ends[-1], parent.padded_active_token_count),
    ):
        queries, keys, rows = [], [], []
        for i, (end, n, prefix) in enumerate(zip(ends, lengths, offsets, strict=True)):
            start = end - n
            left, right = max(start, lo), min(end, hi)
            if left < right:
                rows.append(i)
                queries.append(right - left)
                # A split request reuses its page table. B sees A's prefix and
                # its own causal suffix. A cannot read future positions from B.
                keys.append(prefix + right - start)
        child = copy(parent)
        child.active_token_count = hi - lo
        child.padded_active_token_count = padded_end - lo
        child.padding_slice = slice(hi - lo, padded_end - lo)
        child.num_prefill_requests = len(rows)
        child.total_request_count = len(rows)
        child.paused_request_count = 0
        child.padded_active_request_count = len(rows)
        child.gpu_view = copy(parent.gpu_view)
        for name in (
            "token_to_pos_ids",
            "token_to_position_in_request",
            "token_to_block_idx",
            "token_to_local_position_within_kv_block",
        ):
            setattr(child.gpu_view, name, getattr(parent.gpu_view, name)[lo:padded_end])
        # One small H2D transfer for all varlen fields per child. No GPU readback.
        cpu = torch.tensor(
            [
                list(accumulate(queries, initial=0)),
                list(accumulate(keys, initial=0)),
                [0, *keys],
            ],
            dtype=torch.int32,
            pin_memory=table.is_cuda,
        )
        meta = cpu.to(table.device, non_blocking=True)
        child.request_query_lengths = cpu[0].diff()
        child.request_kv_length_offsets = cpu[2, 1:] - child.request_query_lengths
        state = dict(
            cu_query_seq_lengths=meta[0],
            cu_kv_seq_lengths=meta[1],
            kv_seq_lengths=meta[2, 1:],
            max_seqlen_q=max(queries),
            max_seqlen_k=max(keys),
            block_table=table[rows[0] : rows[-1] + 1],
        )
        child.active_attn_metadata = {"mha_metadata": SimpleNamespace(state_data=state)}
        parts.append((slice(lo, padded_end), child))
    return parts


class TwoBatchLayer:
    def __init__(self, block, first, second, comm):
        self.block = block
        self.layer = block.mlp
        if self.layer.use_shared_expert or self.layer.config.moe_latent_size:
            raise ValueError("Expected routed experts without latent projections")
        self.dispatchers = first, second
        self.comm = comm
        self.completed = 0

    @property
    def demand(self):
        a, b = self.dispatchers
        return a.demand + b.demand

    @property
    def unique(self):
        """Transferred rows. None if every expert gets its own row."""
        a, b = (getattr(d, "unique", None) for d in self.dispatchers)
        return None if a is None else a + b

    @property
    def list_bytes(self):
        return self.dispatchers[0].list_bytes

    def __call__(self, states, kwargs):
        layer, comm = self.layer, self.comm
        main = torch.cuda.current_stream()
        received, returned, outputs = [], [], []
        # Attention B follows the KV append for A on main, concurrent with
        # dispatch A on comm. All ranks submit D0,D1,C0,C1 in that order.
        for d, hidden, kw in zip(self.dispatchers, states, kwargs, strict=True):
            layer.token_dispatcher = d
            x, _ = self.block._forward_attention(hidden, **kw)
            x, residual, mlp_state = self.block._pre_mlp_layernorm_and_residual(x)
            probs, mapping = layer.route(x, kw.get("padding_mask"), kw.get("input_ids"))
            x, probs = layer.preprocess(x, probs, mapping)
            comm.wait_stream(main)
            with torch.cuda.stream(comm):
                x.record_stream(comm)
                probs.record_stream(comm)
                payload = layer.dispatch(x, probs)
                received.append((payload, comm.record_event(), residual, mlp_state))

        for d, (payload, ready, residual, mlp_state) in zip(self.dispatchers, received):
            layer.token_dispatcher = d
            main.wait_event(ready)
            for tensor in payload:
                tensor.record_stream(main)
            y, bias = layer.routed_experts_compute(*payload)
            if bias is not None:
                raise RuntimeError("Unexpected expert bias")
            comm.wait_stream(main)
            with torch.cuda.stream(comm):
                y.record_stream(comm)
                returned.append(
                    (layer.combine(y), comm.record_event(), residual, mlp_state)
                )

        for d, (y, ready, residual, mlp_state) in zip(self.dispatchers, returned):
            layer.token_dispatcher = d
            main.wait_event(ready)
            y.record_stream(main)
            y = layer.postprocess(y, None)
            outputs.append(
                self.block._apply_mlp_bda_step((y, None), residual, mlp_state)
            )
        self.completed += 1
        return outputs


def prefill_decoder(decoder, schedules, hidden_states, inference_context, **kwargs):
    """Keep two residual streams across the entire stack. Merge once before final norm."""
    if torch.is_grad_enabled() or decoder.training or not decoder.pre_process:
        raise RuntimeError("Expected single-stage inference")
    if any(
        kwargs.get(k) is not None
        for k in ("attention_mask", "packed_seq_params", "context", "attention_bias")
    ):
        raise ValueError("TBO expects causal attention with dynamic KV metadata")
    dummy = getattr(inference_context, "_bookkeeping_no_real_work", False)
    decode = kwargs.pop("dynamic_inference_decode_only", False)
    if kwargs.pop("extract_layer_indices", None) or (decode and not dummy):
        raise ValueError("Expected prefill without intermediate extraction")
    if not isinstance(hidden_states, torch.Tensor):
        hidden_states = hidden_states.unwrap()
    if hidden_states.shape[:2] != (inference_context.padded_active_token_count, 1):
        raise ValueError("Expected packed dynamic prefill")
    states, children = [], []
    # Idle EP ranks get one masked dummy token. They must still participate
    # in both dispatches and combines while other ranks process a prompt.
    single = inference_context.active_token_count == 1
    parts = [(slice(None), inference_context)] * 2 if single else split_context(inference_context)
    for span, ctx in parts:
        states.append(hidden_states[span])
        kw = dict(kwargs, inference_context=ctx)
        for name in ("padding_mask", "input_ids"):
            if kw.get(name) is not None:
                kw[name] = kw[name][:, span]
        children.append(kw)
    if single:
        children[1]["padding_mask"] = torch.ones(
            (1, hidden_states.size(0)), dtype=torch.bool, device=hidden_states.device
        )
    for i, schedule in enumerate(schedules):
        if i == 0 and schedule.completed == 0:
            # Warmup only. Re-run attention on exactly the same parent input.
            # Compare before residual addition, excluding alignment padding.
            captured = []

            def capture(module, args, output):
                captured.append(output[0].detach().clone())

            hook = schedule.block.self_attention.register_forward_hook(capture)
            try:
                states = schedule(states, children)
                schedule.block._forward_attention(
                    hidden_states, inference_context=inference_context, **kwargs
                )
            finally:
                hook.remove()
            if len(captured) != 3:
                raise RuntimeError(
                    "Expected two child attention outputs and one stock output"
                )
            n = inference_context.active_token_count
            observed = torch.cat(captured[:2])[:n].float()
            expected = captured[2][:n].float()
            error = (observed - expected).norm() / expected.norm().clamp_min(1e-12)
            error = torch.nan_to_num(error, nan=float("inf"))
            dist.all_reduce(error, op=dist.ReduceOp.MAX)
            value = error.item()
            if dist.get_rank() == 0:
                print(
                    f"TBO first-layer attention max rank relative L2 {value:.6g}",
                    flush=True,
                )
            if value > 0.01:
                raise RuntimeError(f"TBO attention mismatch {value}")
            del captured, observed, expected
        else:
            states = schedule(states, children)
        if single:
            states[1] = states[0]
    merged = states[0] if single else torch.cat(states, dim=0)
    return (
        decoder.final_layernorm(merged)
        if decoder.final_layernorm is not None
        else merged
    )
