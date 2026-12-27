# Deliverance

Deliverance is a CUDA backend for expert-parallel mixture-of-experts (MoE) layers. It overlaps the transfer of routed activations with expert computation on eight GPUs. A forward megakernel dispatches assignments to their experts, evaluates the experts and returns weighted outputs. A backward megakernel computes gradients from the state saved during the forward pass.

The [experiment guide](docs/persistent.md) describes the full-model Megatron benchmarks, comparison methods and interpretation of the reported measurements.

## Execution model

An assignment is one token routed to one expert. A token routed to eight experts contributes eight rows, including when several experts reside on the same GPU. The source rank retains the mapping from assignment rows to tokens.

The planner sums assignment counts over experts to form an 8 x 8 traffic matrix. Entry `[s, d]` counts rows sent from source rank `s` to destination rank `d`. Diagonal entries represent local work and require no peer transfer. The planner repeatedly selects a maximum-weight matching of the remaining off-diagonal edges. Each of the seven matchings assigns each rank one outgoing peer and one incoming peer.

The default `joint` policy prioritizes matchings in descending order of their largest transfer. Ties retain decomposition order. The optional `joint_cut` policy reorders these same matchings to balance cumulative traffic across specified groups of GPUs. The execution policy remains the same across layers. The matching sequence can change with the routing matrix.

Local inputs are available immediately. Remote expert work depends on the arrival of its inputs, and a return depends on the corresponding expert output. Shared communication workers prioritize eligible dispatches and issue ready returns when no dispatch is eligible. These dependencies allow computation and communication to proceed concurrently. The amount of overlap depends on the distribution of assignments and the relative costs of computation and transfer.

## Installation and runtime requirements

Install the package from the repository root in a CUDA-enabled PyTorch environment.

```bash
python -m pip install ./deliverance
```

The package includes the C++ and CUDA sources. PyTorch compiles and caches the extension on first use. Compilation requires Linux, a C++17 compiler, a CUDA toolkit with `nvcc` support for the target architecture and CUTLASS headers. Set `CUDA_HOME` to the toolkit root and `CUTLASS_INCLUDE` to the directory containing `cutlass/` if automatic discovery fails.

The runtime requires PyTorch symmetric memory, SM80 or later, cooperative launch support and peer access between every pair of GPUs on one node. Use one process per GPU with the same visible device order. Select the local CUDA device before initializing the NCCL process group. All eight ranks must invoke the layers in the same order, including ranks with no outgoing assignments.

## PyTorch interface

Let `R` denote the number of assignments originating on this rank, `E` the number of experts per rank, `H` the model width and `F` the intermediate width of one expert. The implementation requires `H` divisible by 128 and `F` divisible by 64. All CUDA tensors must be contiguous on the current device.

| Argument | Type and shape | Interpretation |
|---|---|---|
| `x` | CUDA BF16 `[R, H]` | Assignment rows ordered by destination rank, then by local expert |
| `probabilities` | CUDA FP32 `[R]` | Router weight for each row in the same order |
| `gate_up` | CUDA BF16 `[E, 2F, H]` | Local gate projection followed by the up projection |
| `down` | CUDA BF16 `[E, H, F]` | Local down projection |
| `counts` | CPU integer `[8, 8, E]` | Global assignment counts indexed by source, destination and local expert |

The caller exchanges counts so every rank supplies the same tensor values. For source rank `s`, the sum of `counts[s]` must equal `R`. The sum of `counts[:, s, :]` gives the number of assignments its experts receive.

Construct one module per layer after process group initialization. Here `ep_group` is the eight-rank expert group. Omitting `cuts` selects `joint`. Passing a nonempty sequence of rank bitmasks through `cuts` selects `joint_cut`.

```python
import torch
from deliverance import Deliverance

layer = Deliverance(group=ep_group)
with torch.inference_mode():
    weighted_rows = layer(x, probabilities, gate_up, down, counts)
```

For an assignment with router weight `p`, the expert applies the down projection to `p * silu(gate) * up` after conversion of this intermediate to BF16. The returned tensor has shape `[R, H]` in the original assignment order. Sum the rows assigned to each source token exactly once. Applying the router weights again would change the model.

## Training and memory use

Register the expert weights as BF16 parameters in the parent model and retain the connection between the router and `probabilities`. In the following step, `source_token_index` maps each assignment row to a token in the local batch. Every rank must participate in backward with at least one differentiable input or weight.

```python
optimizer.zero_grad(set_to_none=True)
weighted_rows = layer(x, probabilities, gate_up, down, counts)
output = weighted_rows.new_zeros(num_tokens, x.size(1))
output.index_add_(0, source_token_index, weighted_rows)
loss = loss_fn(output, targets)
loss.backward()
optimizer.step()
```

Each outstanding microbatch retains its routing plan. Backward dispatches output gradients along the forward routes, returns input and router-weight gradients as tiles finish, and reduces expert weight gradients in a fixed source order with one writer per weight tile. The implementation supports first-order gradients. Routing indices and assignment counts are discrete.

The forward pass saves the BF16 expert input, the BF16 weighted intermediate and three FP32 partial derivatives. This avoids reevaluating the expert projections and SwiGLU in backward. The saved tensors occupy `2H + 14F` bytes per **received assignment**. At `H = 2048` and `F = 768`, this is 14.5 KiB per assignment, or 464 MiB for 32,768 received assignments in one layer on one rank. Size memory for the busiest rank across all outstanding layers and microbatches. This estimate excludes plans, communication buffers, parameters, gradients and optimizer state. Inference under `torch.no_grad()` or `torch.inference_mode()` omits these saves.

## Megatron integration

This Megatron checkout supports a single expert-parallel group of eight ranks (EP8), tensor parallelism of one (TP1), dropless routing and bias-free BF16 SwiGLU experts. Select the following options in the model configuration.

```text
--moe-token-dispatcher-type deliverance
--moe-grouped-gemm
--moe-router-dtype fp32
--no-gradient-accumulation-fusion
```

The Python dispatcher setting is `TransformerConfig.moe_token_dispatcher_type = "deliverance"`. Megatron handles routing, count exchange, permutation and reconstruction of token outputs. The adapter passes Transformer Engine parameters to Deliverance and receives explicit parameter gradients. The single launch per direction covers expert computation and peer transfers. Planning, buffer preparation and copies from shared buffers remain outside the megakernels.

## Implementation reference

| Component | Source |
|---|---|
| Matching and topology ordering | [Python planner](backend/planner.py), [C++ planner](backend/planner.cpp) |
| Compilation, symmetric memory and launch preparation | [Runtime](backend/runtime.py), [execution](backend/execution.py) |
| Forward grid, communication and grouped CUTLASS projections | [CUDA entry point](backend/deliverance.cu), [transport](backend/transport.cuh), [experts](backend/experts.cuh) |
| Backward grid and PyTorch differentiation | [Gradient kernel](backend/backward.cuh), [autograd binding](backend/backward.py) |
| Megatron parameter and dispatcher integration | [Adapter](integration.py) |
