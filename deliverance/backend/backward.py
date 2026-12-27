"""One cooperative EP8 backward launch for the saved training-forward plan."""

import ctypes as ct

import torch

from .execution import bind_weights, execute, reset_state
from .runtime import HEADER, _TrainArgs, check, training_library, workspace


def _parameter_gradients(weights, first, second, n):
    """Map two contiguous expert stacks to stacked or individual TE parameters."""
    offset = 0
    for weight in weights:
        gradient = first if offset < n else second
        if not weight.requires_grad:
            yield None
        elif weight.ndim == 3:
            yield gradient
        else:
            yield gradient[offset % n]
        offset += weight.shape[0] if weight.ndim == 3 else 1


class RoutedSwiGLU(torch.autograd.Function):
    """Save rank-local activations and immutable plan storage per microbatch."""

    @staticmethod
    def forward(ctx, layer, x, p, *weights):
        return execute(layer, x, p, weights, ctx=ctx)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        table, saved_x, activation, jac, *weights = ctx.saved_tensors
        layer, tuning, n = ctx.layer, ctx.tuning, ctx.experts
        count, h = saved_x.shape
        f = activation.shape[1]
        tile, _, comm, lanes, segments = tuning
        grad = grad.contiguous()
        if grad.data_ptr() % 16:
            grad = grad.clone()
        a = workspace(layer.ep_group, h, f, ctx.peak)
        lib, _, grid = training_library(a, tuning)
        bind_weights(layer, a, grad, weights, n, h, f)
        reset_state(a, grad, tuning, n)
        a.epoch += 1
        if a.epoch >= 2**32:
            raise OverflowError("Peer epochs exhausted")

        # No persistent scratch allocation may alias a retained forward tensor.
        # Nonempty backing storage also covers a rank receiving zero assignments.
        rows = max(1, count)
        sorted_dy = grad.new_empty((rows, h))
        dz = grad.new_empty((rows, 2 * f))
        partial = jac.new_empty((rows, f // tile))
        dp = jac.new_empty(rows)
        split = 1 if weights[0].ndim == 3 else n
        dw1 = (
            grad.new_empty((n, 2 * f, h))
            if any(w.requires_grad for w in weights[:split])
            else None
        )
        dw2 = (
            grad.new_empty((n, h, f))
            if any(w.requires_grad for w in weights[split:])
            else None
        )
        args = _TrainArgs(
            a.peers.data_ptr(),
            table.data_ptr(),
            layer._table.data_ptr(),
            grad.data_ptr(),
            None,
            activation.data_ptr(),
            a.result.data_ptr(),
            a.output.data_ptr(),
            a.state.data_ptr(),
            a.rank,
            a.cap,
            h,
            f,
            n,
            comm,
            a.epoch,
            0,
            lanes,
            segments,
            ctx.ready,
            ctx.dispatch_first,
            saved_x.data_ptr(),
            jac.data_ptr(),
            sorted_dy.data_ptr(),
            dz.data_ptr(),
            partial.data_ptr(),
            dp.data_ptr(),
            None if dw1 is None else dw1.data_ptr(),
            None if dw2 is None else dw2.data_ptr(),
        )
        check(lib.launch_backward(a.stream.cuda_stream, grid, ct.byref(args)))
        layer.deliverance_backwards = getattr(layer, "deliverance_backwards", 0) + 1
        # Peer stores complete at kernel exit. Copy only requested gradients out
        # of the symmetric arena before it is reused by another layer.
        dx = a.output[: len(grad)].clone() if ctx.needs_input_grad[1] else None
        scores = a.buf[HEADER + a.cap * 4 * h :].view(torch.float32)
        probs = (
            scores[: len(grad)].view(ctx.p_shape).clone()
            if ctx.needs_input_grad[2]
            else None
        )
        return None, dx, probs, *_parameter_gradients(weights, dw1, dw2, n)
