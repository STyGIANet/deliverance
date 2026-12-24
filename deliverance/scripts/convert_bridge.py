"""Convert a Hugging Face checkpoint to a Megatron torch_dist checkpoint with Megatron-Bridge.

Run it with the Bridge venv's Python, not .venv (Bridge needs transformers 5.x):

    source /depot/deliverance/venvs/bridge/bin/activate
    umask 002   # the checkpoint root is shared with depotUser
    python deliverance/scripts/convert_bridge.py deepseek-ai/DeepSeek-V2-Lite \
        "$DELIVERANCE_CKPT_ROOT/deepseek-v2-lite"

The source is a Hugging Face repo ID (resolved through the HF cache, $HF_HOME) or a local
directory. The output is a torch_dist checkpoint, which Megatron reshards when loading, so one
conversion serves every tp/pp/ep layout.

Gradient accumulation fusion is switched off for every model (see
_disable_gradient_accumulation_fusion). It is a training-only option: the converted weights do
not depend on it.

Megatron-Bridge 0.7.0 dropped its DeepSeek-V2 bridge. Importing this script registers the
v0.6.0 bridge again (below; changes are marked); its weight mappings
(megatron.bridge.models.deepseek.common) are identical in both versions.
"""

import argparse
import os
import sys
from functools import partial

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.deepseek.common import get_common_mapping_list
from megatron.bridge.models.mla_provider import MLAModelProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel

try:
    import transformer_engine  # noqa: F401

    HAVE_TE = True
except ImportError:
    HAVE_TE = False


# --- DeepSeek-V2 bridge, from Megatron-Bridge v0.6.0 ---------------------------------------
# Source: NVIDIA-NeMo/Megatron-Bridge, tag v0.6.0,
#         src/megatron/bridge/models/deepseek/deepseek_v2_bridge.py
# Copyright (c) 2025, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0.
# Only the HF -> Megatron direction is kept; megatron_to_hf_config (export) is left out.
@MegatronModelBridge.register_bridge(
    source="DeepseekV2ForCausalLM",
    target=GPTModel,
    provider=MLAModelProvider,
    model_type="deepseek_v2",
)
class DeepSeekV2Bridge(MegatronModelBridge):
    """Megatron Bridge for DeepSeek-V2."""

    def provider_bridge(self, hf_pretrained):
        provider = super().provider_bridge(hf_pretrained)
        hf_config = hf_pretrained.config

        provider.transformer_layer_spec = partial(
            get_gpt_decoder_block_spec, use_transformer_engine=HAVE_TE
        )
        provider.normalization = "RMSNorm"
        provider.gated_linear_unit = True
        provider.add_bias_linear = False
        provider.share_embeddings_and_output_weights = False
        provider.qk_layernorm = True
        provider.multi_latent_attention = True

        provider.moe_grouped_gemm = True
        provider.moe_router_pre_softmax = True
        provider.moe_token_dispatcher_type = "alltoall"
        provider.moe_router_load_balancing_type = "seq_aux_loss"
        provider.moe_shared_expert_overlap = True
        provider.moe_router_dtype = "fp32"
        provider.moe_permute_fusion = True

        provider.apply_rope_fusion = False
        provider.gradient_accumulation_fusion = True  # switched off for all models, see below
        provider.bias_activation_fusion = True
        provider.bias_dropout_fusion = True
        provider.cross_entropy_fusion_impl = "te"
        provider.cross_entropy_loss_fusion = True
        provider.masked_softmax_fusion = True
        provider.persist_layer_norm = True

        provider.hidden_dropout = 0.0
        provider.attention_softmax_in_fp32 = False

        provider.make_vocab_size_divisible_by = 3200
        provider.seq_length = 4096

        provider.moe_layer_freq = [0] * hf_config.first_k_dense_replace + [1] * (
            hf_config.num_hidden_layers - hf_config.first_k_dense_replace
        )
        provider.moe_shared_expert_intermediate_size = (
            hf_config.moe_intermediate_size * hf_config.n_shared_experts
        )
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        return MegatronMappingRegistry(*get_common_mapping_list(hf_config=self.hf_config))


# --- end of v0.6.0 bridge -----------------------------------------------------------------


def _disable_gradient_accumulation_fusion() -> None:
    """Switch off gradient accumulation fusion in every config Bridge builds for conversion.

    Bridge 0.7.0 turns it on whenever TransformerEngine imports
    (megatron.bridge.utils.fusions.can_enable_gradient_accumulation_fusion), but the fork's core
    also builds non-TE ColumnParallelLinear layers (the output layer), which require APEX's
    fused_weight_gradient_mlp_cuda for it (megatron/core/tensor_parallel/layers.py) and fail at
    construction without it. The fusion only affects the backward pass, so it plays no part in
    converting weights. Patched here rather than in Bridge or core.
    """
    to_provider = AutoBridge.to_megatron_provider
    get_model_config = AutoBridge.get_model_config

    def provider_without_fusion(self, *args, **kwargs):
        provider = to_provider(self, *args, **kwargs)
        provider.gradient_accumulation_fusion = False
        return provider

    def model_config_without_fusion(self, *args, **kwargs):
        model_config = get_model_config(self, *args, **kwargs)
        model_config.transformer.gradient_accumulation_fusion = False
        return model_config

    AutoBridge.to_megatron_provider = provider_without_fusion
    AutoBridge.get_model_config = model_config_without_fusion


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="Hugging Face repo ID or local HF checkpoint directory")
    parser.add_argument("out", help="Output directory for the Megatron checkpoint (must not exist)")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16",
        help="Precision the HF weights are loaded in (default: bfloat16)",
    )
    args = parser.parse_args()

    if os.path.exists(args.out):
        print(f"Error: {args.out} already exists", file=sys.stderr)
        return 2

    _disable_gradient_accumulation_fusion()
    AutoBridge.import_ckpt(args.source, args.out, torch_dtype=getattr(torch, args.dtype))
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
