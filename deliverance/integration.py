"""Megatron adapter. Only legacy controls use the Transformer Engine backward below."""

import torch
import torch.distributed as dist

from .backend.execution import execute


def expert_weights(experts, n):
    """Get TE BF16 matrices, preserving the Parameter objects for autograd."""

    def extract(module):
        if getattr(module, "single_grouped_weight", False):
            return [module.weight]
        return [getattr(module, f"weight{i}") for i in range(n)]

    return tuple(extract(experts.linear_fc1) + extract(experts.linear_fc2))


class _ControlRouted(torch.autograd.Function):
    """First-order VJP via grouped TE recomputation and the inverse bulk exchanges."""

    @staticmethod
    def forward(ctx, d, experts, x, p, *weights):
        ctx.dispatcher = d
        ctx.experts = experts
        ctx.counts = d.tokens_per_src_expert.copy()
        ctx.send = d.demand[d.ep_rank].tolist()
        ctx.recv = d.demand[:, d.ep_rank].tolist()
        ctx.save_for_backward(x, p, *weights)
        return d.dispatch_compute_combine(x, p, experts)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        d = ctx.dispatcher
        x, p, *weights = ctx.saved_tensors

        def exchange(t, inverse=False):
            send, recv = (ctx.recv, ctx.send) if inverse else (ctx.send, ctx.recv)
            y = t.new_empty((sum(recv), *t.shape[1:]))
            dist.all_to_all_single(y, t.contiguous(), recv, send, group=d.ep_group)
            return y

        tx, tp, dy = exchange(x), exchange(p), exchange(grad)
        trainable = [w for w in weights if w.requires_grad]
        if len(tx):
            with torch.enable_grad():
                tx.requires_grad_(True)
                tp.requires_grad_(True)
                y = d._run_experts(ctx.experts, tx, tp, ctx.counts)
                dx, dp, *dw = torch.autograd.grad(
                    y, (tx, tp, *trainable), dy, allow_unused=True
                )
        else:
            dx, dp, dw = tx, tp, [None] * len(trainable)
        grad_iter = iter(dw)
        grads = []
        for w in weights:
            g = next(grad_iter) if w.requires_grad else None
            grads.append(torch.zeros_like(w) if g is None and w.requires_grad else g)
        return None, None, exchange(dx, True), exchange(dp, True), *grads


def _check(d):
    c = d.config
    if (
        not c.moe_grouped_gemm
        or not c.gated_linear_unit
        or c.activation_func is not torch.nn.functional.silu
        or c.add_bias_linear
        or c.moe_apply_probs_on_input
        or c.moe_mlp_glu_interleave_size is not None
        or c.activation_func_clamp_value is not None
        or c.fp8
        or c.fp4
        or c.moe_pad_expert_input_to_capacity
        or c.moe_shared_expert_overlap
        or c.moe_latent_size
        or c.moe_router_padding_for_quantization
        or c.moe_expert_capacity_factor is not None
        or d.ep_size != dist.get_world_size(d.ep_group)
        or d.tp_size != 1
        or c.moe_decomposed_coalesce_tokens != 0
        or not c.bf16
        or c.moe_router_dtype != "fp32"
    ):
        raise ValueError(
            "Deliverance forward needs EP/TP1 unpadded BF16 grouped bias-free SwiGLU with FP32 routing"
        )


def routed_unique(d, x, route, experts):
    """Inference with each token sent once per GPU. The result is borrowed."""
    from .backend.unique import execute_unique

    _check(d)
    return execute_unique(d, x, route, expert_weights(experts, d.num_local_experts))


def routed(d, x, p, experts, *, borrow_output=False):
    _check(d)
    c = d.config
    weights = expert_weights(experts, d.num_local_experts)
    if torch.is_grad_enabled():
        if c.gradient_accumulation_fusion:
            raise ValueError(
                "Disable gradient accumulation fusion for explicit weight gradients"
            )
        if c.moe_token_dispatcher_type == "deliverance":
            from .backend.backward import RoutedSwiGLU

            return RoutedSwiGLU.apply(d, x, p, *weights)
        return _ControlRouted.apply(d, experts, x, p, *weights)
    return execute(d, x, p, weights, borrow_output=borrow_output)
