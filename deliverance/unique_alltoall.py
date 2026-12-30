"""Stock all-to-all that sends each token once per GPU. A matched prefill control.

It keeps the stock phases, so ordinary Megatron and TBO both run it unchanged. Packing and
count exchange are the ones the megakernel uses.
"""

import torch

from deliverance.backend.unique import INDEX, NativePack, exchange_counts, reduce_tokens
from megatron.core.tensor_parallel import all_to_all
from megatron.core.transformer.moe.token_dispatcher import MoEDecomposedAlltoAllDispatcher


class UniqueAlltoAllDispatcher(MoEDecomposedAlltoAllDispatcher):
    """Send distinct rows, expand them to one row per expert, and sum before returning."""

    list_bytes = 8  # Weight and row of each assignment.

    def dispatch_preprocess(self, hidden_states, routing_map, probs):
        if torch.is_grad_enabled() and (hidden_states.requires_grad or probs.requires_grad):
            raise NotImplementedError("Sending a token once per GPU supports inference only")
        if self.shared_experts is not None or self.config.moe_router_padding_for_quantization:
            raise ValueError("Expected routed experts without padding")
        self.hidden_shape, self.routing_map = hidden_states.shape, routing_map
        ep, me = self.ep_size, self.ep_rank
        pack = NativePack(routing_map, probs, ep, me, 1)
        _, self.unique, counts = exchange_counts(pack, self.ep_group)
        counts = counts[:, :, 0]  # [src, dst, local expert]
        self.demand = counts.sum(2, dtype="int64")
        self.received = counts[:, me]
        self.tokens, lists = pack.lists(int(self.unique[me].sum()), int(self.demand[me].sum()))
        self.use_decomposed = False  # Take the stock phases below.
        rows = hidden_states.view(-1, hidden_states.size(-1)).index_select(0, self.tokens)
        return rows, lists[: INDEX + 1].T.contiguous()

    def token_dispatch(self, rows, lists):
        me = self.ep_rank
        send, recv = self.unique[me].tolist(), self.unique[:, me].tolist()
        rows = all_to_all(self.ep_group, rows, recv, send, self.use_nccl_stream)
        send, recv = self.demand[me].tolist(), self.demand[:, me].tolist()
        return rows, all_to_all(self.ep_group, lists, recv, send, self.use_nccl_stream)

    def dispatch_postprocess(self, rows, lists):
        """Order assignments by expert, then copy each one's row once."""
        unique = self.unique[:, self.ep_rank]
        ep, experts = self.received.shape
        # Row numbers are relative to their source. Shift them to the received buffer.
        blocks = lists[:, 1].split(self.received.sum(1).tolist())
        torch._foreach_add_(blocks, (unique.cumsum() - unique).tolist())
        chunks = lists.split(self.received.ravel().tolist())
        lists = torch.cat([chunks[s * experts + e] for e in range(experts) for s in range(ep)])
        weight, self.index = lists.T.contiguous()
        self.received_rows = len(rows)
        tokens_per_expert = torch.from_numpy(self.received.sum(0, dtype="int64"))
        return rows.index_select(0, self.index), tokens_per_expert, weight.view(torch.float32)

    def combine_preprocess(self, hidden_states):
        """Sum the outputs of each received row."""
        rows = hidden_states.new_zeros((self.received_rows, hidden_states.size(1)))
        return rows.index_add_(0, self.index, hidden_states)

    def token_combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        me = self.ep_rank
        send, recv = self.unique[:, me].tolist(), self.unique[me].tolist()
        return all_to_all(self.ep_group, hidden_states, recv, send, self.use_nccl_stream)

    def combine_postprocess(self, rows):
        count = self.routing_map.size(0)
        return reduce_tokens(rows, self.tokens, count).view(self.hidden_shape)
