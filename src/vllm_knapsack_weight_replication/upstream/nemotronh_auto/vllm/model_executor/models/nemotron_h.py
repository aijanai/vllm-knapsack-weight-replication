# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from https://github.com/vllm-project/vllm/blob/94d8ec8d2bcb4ec55e33022b313c7e978edf05e1/vllm/model_executor/models/bamba.py
# Copyright 2024 HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only NemotronH model."""

from collections.abc import Iterable, Mapping
from itertools import islice

import torch
from torch import nn
from transformers import NemotronHConfig

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CacheConfig,
    ModelConfig,
    VllmConfig,
)
from vllm.config.parallel import ParallelConfig
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.layers import tp_replication_planner
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    RoutedScaleMode,
    activation_without_mul,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.tp_replication import (
    HeadGroupSplit,
    group_prefixes,
    log_tp_replication,
)
from vllm.model_executor.layers.tp_replication_planner import should_replicate
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    SupportsEagle,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
    SupportsQuant,
    SupportsReplaySSM,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors


class NemotronHMLP(nn.Module):
    def __init__(
        self,
        config: NemotronHConfig | None,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
        *,
        hidden_act: str = "relu2",
        output_size: int | None = None,
    ) -> None:
        super().__init__()

        self.up_proj = ColumnParallelLinear(
            input_size=hidden_size,
            output_size=intermediate_size,
            bias=bias,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size if output_size is None else output_size,
            bias=bias,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = get_act_fn(hidden_act)

    def forward(self, x: torch.Tensor):
        x, _ = self.up_proj(x)
        x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
        x, _ = self.down_proj(x)
        return x


class NemotronHMoE(nn.Module):
    def __init__(
        self,
        config: NemotronHConfig,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        assert parallel_config is not None
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = config.routed_scaling_factor

        self.ep_group = get_ep_group().device_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts
        self.use_latent_moe: bool = getattr(config, "moe_latent_size", None) is not None
        self.moe_hidden_size: int = (
            config.moe_latent_size if self.use_latent_moe else config.hidden_size
        )

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )

        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        # Load balancing settings.
        self.enable_eplb = parallel_config.enable_eplb

        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts  # noqa: E501
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        if config.n_shared_experts is None or config.n_shared_experts == 0:
            self.shared_experts = None
        else:
            intermediate_size = (
                config.moe_shared_expert_intermediate_size * config.n_shared_experts
            )

            self.shared_experts = NemotronHMLP(
                config=config,
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                quant_config=quant_config,
                reduce_results=False,
                is_sequence_parallel=self.is_sequence_parallel,
                prefix=f"{prefix}.shared_experts",
            )

        self.fc1_latent_proj: ReplicatedLinear | None
        self.fc2_latent_proj: ReplicatedLinear | None
        if self.use_latent_moe:
            self.fc1_latent_proj = ReplicatedLinear(
                input_size=config.hidden_size,
                output_size=self.moe_hidden_size,
                bias=config.mlp_bias,
                quant_config=quant_config,
                disable_tp=self.is_sequence_parallel,
                prefix=f"{prefix}.fc1_latent_proj",
            )
            self.fc2_latent_proj = ReplicatedLinear(
                input_size=self.moe_hidden_size,
                output_size=config.hidden_size,
                bias=config.mlp_bias,
                quant_config=quant_config,
                disable_tp=self.is_sequence_parallel,
                prefix=f"{prefix}.fc2_latent_proj",
            )
            # A bias-free, unquantized linear commutes with the TP sum
            # (sum_r W x_r == W sum_r x_r), so one reduce after the transform
            # suffices. Test the layer, not the model-wide `quant_config`: ModelOpt
            # excludes the latent projections, so quantized checkpoints still get
            # an UnquantizedLinearMethod here.
            self.fc2_latent_proj.reduce_commutative = (
                not config.mlp_bias
                and isinstance(
                    self.fc2_latent_proj.quant_method, UnquantizedLinearMethod
                )
            )
        else:
            self.fc1_latent_proj = None
            self.fc2_latent_proj = None

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=self.moe_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            ckpt_names=("up_proj", "down_proj", None),
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.gate.e_score_correction_bias,
            activation=activation_without_mul(config.mlp_hidden_act),
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            routed_input_transform=self.fc1_latent_proj,
            routed_output_transform=self.fc2_latent_proj,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.OUTPUT,
            router_logits_dtype=self.gate.out_dtype,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if self.is_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)

        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=router_logits
        )

        if self.is_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]

        return final_hidden_states.view(num_tokens, hidden_dim)


class NemotronHMLPDecoderLayer(nn.Module):
    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config

        hybrid_override_pattern = config.hybrid_override_pattern
        mlp_index = hybrid_override_pattern[: layer_idx + 1].count("-") - 1
        # Get per-layer config for heterogeneous models if exist
        get_layer_config = getattr(config, "get_nemotron_h_config_for_layer", None)
        layer_config = get_layer_config(layer_idx) if get_layer_config else config
        config = layer_config

        if isinstance(config.intermediate_size, list):
            if len(config.intermediate_size) == 1:
                intermediate_size = config.intermediate_size[0]
            else:
                intermediate_size = config.intermediate_size[mlp_index]
        else:
            intermediate_size = config.intermediate_size

        self.mixer = NemotronHMLP(
            config,
            hidden_size=config.hidden_size,
            intermediate_size=intermediate_size,
            quant_config=quant_config,
            bias=config.mlp_bias,
            prefix=f"{prefix}.mixer",
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        **kwargs,
    ):
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)

        hidden_states = self.mixer(hidden_states)
        return hidden_states, residual


class NemotronHMoEDecoderLayer(nn.Module):
    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config

        # Get per-layer config for heterogeneous models if exists
        get_layer_config = getattr(config, "get_nemotron_h_config_for_layer", None)
        layer_config = get_layer_config(layer_idx) if get_layer_config else config

        self.mixer = NemotronHMoE(
            layer_config,
            quant_config=quant_config,
            parallel_config=parallel_config,
            prefix=f"{prefix}.mixer",
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        **kwargs,
    ):
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)

        hidden_states = self.mixer(hidden_states)
        return hidden_states, residual


class NemotronHMambaDecoderLayer(nn.Module):
    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        replicate = replicate_mixer(MAMBA_KIND, layer_idx, config)
        # Under a plan a replicated mixer keeps TP-rank state sub-layers (head
        # groups); the switch alone keeps one full state, as before.
        tp_size = get_tensor_model_parallel_world_size()
        split = replicate and bool(tp_replication_planner.mode()) and tp_size > 1
        if split and mamba_in_proj_row_blocked(config, quant_config, f"{prefix}.mixer"):
            tp_replication_planner.logger.warning(
                "TP replication: %s.mixer stays plain TP: its in_proj is "
                "block-quantized, and the head-group row permutation would cross "
                "the scale blocks.",
                prefix,
            )
            replicate = split = False
        self.mixer = MambaMixer2(
            hidden_size=config.hidden_size,
            ssm_state_size=config.ssm_state_size,
            conv_kernel_size=config.conv_kernel,
            intermediate_size=config.mamba_num_heads * config.mamba_head_dim,
            use_conv_bias=config.use_conv_bias,
            use_bias=config.use_bias,
            n_groups=config.n_groups,
            num_heads=config.mamba_num_heads,
            head_dim=config.mamba_head_dim,
            rms_norm_eps=config.layer_norm_epsilon,
            activation=config.mamba_hidden_act,
            model_config=model_config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.mixer",
            replicate=replicate,
            head_groups=tp_size if split else 0,
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        **kwargs,
    ):
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)

        output = self.mixer(hidden_states)
        return output, residual


# Plan kinds (VLLM_KNAPSACK_PLAN), one per mixer type.
ATTN_KIND = "nemotronh_attn"
MAMBA_KIND = "nemotronh_mamba"


def _replication_supported(parallel_config) -> bool:
    # These turn the TP-synced autotune off: replicated mixers would drift.
    return not (
        parallel_config.use_sequence_parallel_moe
        or parallel_config.enable_expert_parallel
        or parallel_config.decode_context_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
    )


def replicate_mixer(kind: str, layer_idx: int, config) -> bool:
    """Whether layer `layer_idx`'s mixer of `kind` is built whole on every rank.

    Unset plan: VLLM_KNAPSACK_NEMOTRON_H_MIXER for every mixer. Under a plan
    (other than "none") the switch means every layer, split into head groups;
    else the plan decides. MTP layers are never split.
    """
    legacy = envs.VLLM_KNAPSACK_NEMOTRON_H_MIXER
    m = tp_replication_planner.mode()
    if not m:
        return legacy
    if layer_idx >= config.num_hidden_layers or m == "none":
        return False
    return legacy or should_replicate(kind, layer_idx, legacy)


def _layer_config(config, layer_idx: int):
    get_layer_config = getattr(config, "get_nemotron_h_config_for_layer", None)
    return get_layer_config(layer_idx) if get_layer_config else config


def _attn_head_dim(config) -> int:
    head_dim = getattr(config, "head_dim", None)
    return head_dim or config.hidden_size // config.num_attention_heads


def attn_head_groups(config, tp_size: int) -> HeadGroupSplit:
    return HeadGroupSplit(
        config.num_attention_heads, config.num_key_value_heads, tp_size
    )


def _attn_kv_bytes_per_token(vllm_config, config, tp_size: int) -> int:
    """KV bytes per token one TP rank caches for one plain-TP attention layer."""
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    cache_dtype = vllm_config.cache_config.cache_dtype
    dtype = (
        STR_DTYPE_TO_TORCH_DTYPE[cache_dtype]
        if cache_dtype != "auto"
        else vllm_config.model_config.dtype
    )
    block = 16
    spec = AttentionSpec(
        block_size=block,
        num_kv_heads=max(1, config.num_key_value_heads // tp_size),
        head_size=_attn_head_dim(config),
        dtype=dtype,
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
    )
    return spec.page_size_bytes // block


def _attn_proj_bytes(config, quant_config, prefix: str, whole: bool) -> int:
    """Weight bytes of one attention layer's qkv/o projections on one rank."""
    head_dim = _attn_head_dim(config)
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    try:
        # Built on meta, with the quantization the real layer gets.
        with torch.device("meta"):
            projs = (
                QKVParallelLinear(
                    config.hidden_size, head_dim, heads, kv_heads, bias=False,
                    quant_config=quant_config, prefix=f"{prefix}.qkv_proj",
                    disable_tp=whole,
                ),
                RowParallelLinear(
                    heads * head_dim, config.hidden_size, bias=False,
                    quant_config=quant_config, prefix=f"{prefix}.o_proj",
                    disable_tp=whole,
                ),
            )  # fmt: skip
        return sum(p.numel() * p.element_size() for m in projs for p in m.parameters())
    except Exception:  # A quant method that cannot build on meta.
        tp = 1 if whole else get_tensor_model_parallel_world_size()
        kv = max(1, kv_heads // tp)
        rows = (heads // tp + 2 * kv) * head_dim + config.hidden_size
        return rows * config.hidden_size * torch.get_default_dtype().itemsize


def scales_block_rows(params, rows: int) -> bool:
    """Whether a weight scale groups output rows in blocks (FP8 128x128: shape
    [rows / 128, cols / 128]); per-tensor, per-row and NVFP4/MXFP8 do not."""
    return any(
        "scale" in name and p.dim() == 2 and 1 < p.shape[0] < rows for name, p in params
    )


def mamba_in_proj_row_blocked(config, quant_config, prefix: str) -> bool:
    """Whether a Mamba2 in_proj's quantization blocks its output rows, which
    the head-group split permutes (shard-major [z, x, B, C, dt])."""
    if quant_config is None:
        return False
    inter = config.mamba_num_heads * config.mamba_head_dim
    rows = 2 * inter + 2 * config.n_groups * config.ssm_state_size
    rows += config.mamba_num_heads
    try:
        with torch.device("meta"):
            proj = ColumnParallelLinear(
                config.hidden_size, rows, bias=config.use_bias,
                quant_config=quant_config, prefix=f"{prefix}.in_proj",
                disable_tp=True,
            )  # fmt: skip
    except Exception:  # A quant method that cannot build on meta.
        return bool(getattr(quant_config, "weight_block_size", None))
    return scales_block_rows(proj.named_parameters(), rows)


def _mamba_state_bytes(vllm_config) -> int:
    """Mamba2 state bytes per sequence of one layer on one rank."""
    import math

    shapes = NemotronHForCausalLM.get_mamba_state_shape_from_config(vllm_config)
    dtypes = NemotronHForCausalLM.get_mamba_state_dtype_from_config(vllm_config)
    return sum(math.prod(s) * d.itemsize for s, d in zip(shapes, dtypes))


def _mamba_weight_bytes(config, quant_config, prefix: str, tp: int, whole: bool) -> int:
    """Weight bytes of one Mamba2 mixer on one rank: whole with head groups
    (shard-major in_proj, B/C repeated when n_groups < tp), or a TP shard."""
    from vllm.model_executor.layers.mamba.mamba_mixer2_groups import (
        mamba2_group_rows,
    )

    heads, inter = (
        config.mamba_num_heads,
        config.mamba_num_heads * config.mamba_head_dim,
    )
    dims = (inter, config.n_groups, config.ssm_state_size, heads)
    in_rows = mamba2_group_rows(*dims, tp).numel()
    conv_rows = mamba2_group_rows(*dims, tp, conv=True).numel()
    share = 1 if whole else tp
    itemsize = torch.get_default_dtype().itemsize
    # conv1d (+ bias) and the norm at the model dtype; A, D, dt_bias in fp32.
    small = (conv_rows * (config.conv_kernel + 1) + inter) * itemsize + 3 * heads * 4
    try:
        with torch.device("meta"):
            projs = (
                ColumnParallelLinear(
                    config.hidden_size, in_rows, bias=config.use_bias,
                    quant_config=quant_config, prefix=f"{prefix}.in_proj",
                    disable_tp=whole,
                ),
                RowParallelLinear(
                    inter, config.hidden_size, bias=config.use_bias,
                    quant_config=quant_config, prefix=f"{prefix}.out_proj",
                    disable_tp=whole,
                ),
            )  # fmt: skip
        big = sum(p.numel() * p.element_size() for m in projs for p in m.parameters())
    except Exception:  # A quant method that cannot build on meta.
        big = (in_rows + inter) * config.hidden_size * itemsize // share
    return big + small // share


def _plan_nemotronh_replication(vllm_config, config, prefix: str) -> None:
    """Offer this PP stage's attention and Mamba2 layers to the "auto" planner.

    A replicated layer adds its whole-minus-shard weights and g - 1 more TP-rank
    KV ("attn") or state ("mamba") sub-layers; the KV grouping holds the
    plain-TP attention (MTP included) and Mamba2 counts, so padding is charged.
    """
    from vllm.distributed.utils import get_pp_indices

    tp = get_tensor_model_parallel_world_size()
    if tp == 1:
        return
    pattern = config.hybrid_override_pattern
    pp = get_pp_group()
    start, end = get_pp_indices(len(pattern), pp.rank_in_group, pp.world_size)
    attn_idx = [i for i in range(start, end) if pattern[i] == "*"]
    mamba_idx = [i for i in range(start, end) if pattern[i] == "M"]
    sc = vllm_config.speculative_config
    verify = 1 + (sc.num_speculative_tokens if sc is not None else 0)
    itemsize = torch.get_default_dtype().itemsize
    ar_bytes = envs.VLLM_KNAPSACK_DECODE_BS * verify * config.hidden_size * itemsize
    quant_config = vllm_config.quant_config
    blocks = []
    layer_kv = 0
    for i in attn_idx:
        cfg = _layer_config(config, i)
        try:
            split = attn_head_groups(cfg, tp)
        except ValueError:
            continue  # kv heads do not split into TP-rank groups
        kv = _attn_kv_bytes_per_token(vllm_config, cfg, tp)
        layer_kv = max(layer_kv, kv)
        layer_prefix = f"{prefix}.layers.{i}.mixer"
        extra = _attn_proj_bytes(cfg, quant_config, layer_prefix, True) - (
            _attn_proj_bytes(cfg, quant_config, layer_prefix, False)
        )
        blocks.append(
            tp_replication_planner.Block(
                ATTN_KIND,
                i,
                extra,
                ar_bytes,
                kv_bytes_per_token=int((split.kv_mult - 1) * kv),
                kv_bucket="attn",
                kv_layers_added=split.groups - 1,
            )
        )
    num_mamba = sum(1 for c in pattern if c == "M")
    mamba_state = _mamba_state_bytes(vllm_config) if num_mamba else 0
    for i in mamba_idx:
        cfg = _layer_config(config, i)
        layer_prefix = f"{prefix}.layers.{i}.mixer"
        if mamba_in_proj_row_blocked(cfg, quant_config, layer_prefix):
            continue  # stays plain TP (logged when the layer is built)
        try:
            extra = _mamba_weight_bytes(cfg, quant_config, layer_prefix, tp, True)
        except ValueError:
            continue  # heads or B/C groups do not split into TP-rank groups
        extra -= _mamba_weight_bytes(cfg, quant_config, layer_prefix, tp, False)
        blocks.append(
            tp_replication_planner.Block(
                MAMBA_KIND,
                i,
                extra,
                ar_bytes,
                state_bytes=(tp - 1) * mamba_state,
                kv_bucket="mamba",
                kv_layers_added=tp - 1,
            )
        )
    if not blocks:
        return
    num_attn = sum(1 for c in pattern if c == "*")
    if sc is not None and sc.method == "mtp":
        mtp = getattr(config, "mtp_hybrid_override_pattern", "") or ""
        num_attn += mtp.count("*") * max(
            1, getattr(config, "num_nextn_predict_layers", 1) or 1
        )
    grouping = tp_replication_planner.KVGrouping(
        layers={"attn": num_attn, "mamba": num_mamba},
        kv_bytes_per_token={"attn": layer_kv},
        state_bytes={"mamba": mamba_state},
    )
    # The budget counts KV per token; the stage's Mamba2 state of a session
    # is spread over its tokens.
    tokens = envs.VLLM_KNAPSACK_SESSION_TOKENS or vllm_config.model_config.max_model_len
    stage_mamba = sum(1 for i in range(start, end) if pattern[i] == "M")
    kv_per_token = layer_kv * len(attn_idx) + -(-stage_mamba * mamba_state // tokens)
    tp_replication_planner.plan_blocks(
        blocks, vllm_config, kv_per_token, layer_kv, grouping
    )


class NemotronHAttention(nn.Module):
    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        replicate: bool = False,
        head_groups: HeadGroupSplit | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        # replicate: every rank holds all Q/KV heads, o_proj output is complete.
        # head_groups: the KV is kept as TP-rank-sized sub-layers (one per group).
        replicate = replicate or head_groups is not None
        self.head_groups = head_groups
        tp_size = 1 if replicate else get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        if hasattr(config, "head_dim") and config.head_dim is not None:
            self.head_dim = config.head_dim
        else:
            self.head_dim = config.hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            disable_tp=replicate,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            disable_tp=replicate,
        )

        # Get per-layer sliding window from config (for heterogeneous models)
        sliding_window = getattr(config, "sliding_window", None)

        if head_groups is None:
            self.attn = Attention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.attn",
                per_layer_sliding_window=sliding_window,
            )
        else:
            # Module path "<prefix>.attn.g<i>" equals each sub-layer's KV name.
            self.attn = nn.ModuleDict(
                {
                    name.rpartition(".")[2]: Attention(
                        head_groups.q_heads,
                        self.head_dim,
                        self.scaling,
                        num_kv_heads=head_groups.kv_heads,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=name,
                        per_layer_sliding_window=sliding_window,
                    )
                    for name in group_prefixes(f"{prefix}.attn", head_groups.groups)
                }
            )
            self.group_slices = [
                head_groups.qkv_slices(i, self.head_dim)
                for i in range(head_groups.groups)
            ]

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if self.head_groups is None:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            attn_output = self.attn(q, k, v)
        else:
            # One kernel per head group, as on the TP ranks, concatenated in
            # head order for the whole o_proj.
            attn_output = torch.cat(
                [
                    attn(qkv[:, qs], qkv[:, ks], qkv[:, vs])
                    for attn, (qs, ks, vs) in zip(self.attn.values(), self.group_slices)
                ],
                dim=-1,
            )
        output, _ = self.o_proj(attn_output)
        return output


class NemotronHAttentionDecoderLayer(nn.Module):
    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        # Get per-layer config for heterogeneous models if exists
        get_layer_config = getattr(config, "get_nemotron_h_config_for_layer", None)
        layer_config = get_layer_config(layer_idx) if get_layer_config else config

        replicate = replicate_mixer(ATTN_KIND, layer_idx, config)
        # Under a plan a replicated layer keeps TP-rank KV specs (head groups);
        # the switch alone builds one all-heads layer, as before.
        head_groups = None
        tp_size = get_tensor_model_parallel_world_size()
        if replicate and tp_replication_planner.mode() and tp_size > 1:
            head_groups = attn_head_groups(layer_config, tp_size)
        self.mixer = NemotronHAttention(
            layer_config,
            layer_idx,
            model_config,
            cache_config,
            quant_config,
            prefix=f"{prefix}.mixer",
            replicate=replicate,
            head_groups=head_groups,
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        **kwargs,
    ):
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)

        hidden_states = self.mixer(hidden_states=hidden_states)
        return hidden_states, residual


ALL_DECODER_LAYER_TYPES = {
    "M": NemotronHMambaDecoderLayer,
    "-": NemotronHMLPDecoderLayer,
    "*": NemotronHAttentionDecoderLayer,
    "E": NemotronHMoEDecoderLayer,
}


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class NemotronHModel(nn.Module, EagleModelMixin):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layer_types: Mapping[str, type[nn.Module]] | None = None,
    ):
        super().__init__()

        config: NemotronHConfig = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.config = config
        supported = _replication_supported(parallel_config)
        legacy = envs.VLLM_KNAPSACK_NEMOTRON_H_MIXER
        if supported and tp_replication_planner.mode() == "auto":
            if legacy:
                tp_replication_planner.logger.warning(
                    "TP replication: VLLM_KNAPSACK_NEMOTRON_H_MIXER under "
                    'VLLM_KNAPSACK_PLAN="auto" replicates every layer; not planned.'
                )
            else:
                _plan_nemotronh_replication(vllm_config, config, prefix)
        kinds = {"*": ATTN_KIND, "M": MAMBA_KIND}
        replicating = any(
            replicate_mixer(kinds[c], i, config)
            for i, c in enumerate(config.hybrid_override_pattern)
            if c in kinds
        )
        if replicating and not supported:
            raise NotImplementedError(
                "VLLM_KNAPSACK_NEMOTRON_H_MIXER (or a VLLM_KNAPSACK_PLAN that "
                "replicates Nemotron-H layers) is not supported with expert "
                "parallelism, sequence-parallel MoE or context parallelism."
            )
        if replicating:
            # Nothing re-syncs ranks after a replicated block: autotune must agree.
            from vllm.triton_utils.tp_synced_autotune import install

            install()
            # Same for the kernels torch.compile generates: Inductor benchmarks
            # configs that change numerics per process unless told not to.
            import torch._inductor.config as inductor_config

            inductor_config.deterministic = True

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.has_moe = "E" in config.hybrid_override_pattern

        layer_types = decoder_layer_types or ALL_DECODER_LAYER_TYPES

        def get_layer(prefix: str):
            layer_idx = int(prefix.rsplit(".", 1)[1])
            layer_type = config.hybrid_override_pattern[layer_idx]
            if layer_type not in layer_types:
                raise ValueError(
                    f"Unsupported layer type {layer_type!r} at layer {layer_idx}"
                )
            layer_class = layer_types[layer_type]
            return layer_class(
                config=config,
                layer_idx=layer_idx,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                parallel_config=parallel_config,
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(config.hybrid_override_pattern), get_layer, prefix=f"{prefix}.layers"
        )
        if tp_replication_planner.mode():
            stage = self.layers[self.start_layer : self.end_layer]
            for what, cls in (
                ("Nemotron-H attention", NemotronHAttentionDecoderLayer),
                ("Nemotron-H Mamba2", NemotronHMambaDecoderLayer),
            ):
                log_tp_replication(
                    what, [m for m in stage if isinstance(m, cls)], ("mixer",)
                )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        if get_pp_group().is_last_rank:
            self.norm_f = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        else:
            self.norm_f = PPMissingLayer()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm_f(hidden_states, residual)

        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _get_max_n_routed_experts(self) -> int:
        """Get max n_routed_experts from config or block_configs for puzzle models.

        For heterogeneous models with varying expert counts per layer,
        returns the MAX to ensure all expert weights can be loaded.
        """
        # First try top-level attribute
        n_routed_experts = getattr(self.config, "n_routed_experts", None)
        if n_routed_experts is not None:
            return n_routed_experts

        # For puzzle models, get MAX from all MoE blocks in block_configs
        # (different layers may have different expert counts)
        max_experts = 0
        block_configs = getattr(self.config, "block_configs", None)
        if block_configs:
            for block in block_configs:
                if isinstance(block, dict):
                    if block.get("block_type") == "moe":
                        max_experts = max(max_experts, block.get("n_routed_experts", 0))
                else:
                    # HF converts dicts to objects with attributes
                    if getattr(block, "block_type", "") == "moe":
                        max_experts = max(
                            max_experts, getattr(block, "n_routed_experts", 0)
                        )
        return max_experts

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Consumed by `get_moe_expert_mapping` (bitsandbytes / LoRA); the main
        # weight load is self-served by each `RoutedExperts` layer. Sized to the
        # MAX expert count so heterogeneous puzzle models load every expert.
        if self.has_moe:
            # (param_name, weight_name, expert_id, shard_id)
            return fused_moe_make_expert_params_mapping(
                # - FusedMoe.w1 (aka gate_proj) should be up_proj since that's
                #   what the activation is applied to
                # - FusedMoe.w3 (aka up_proj) should be ignored since we're
                #   using non-gated MoE
                self,
                ckpt_gate_proj_name="up_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name=None,
                num_experts=self._get_max_n_routed_experts(),
                num_redundant_experts=getattr(self, "num_redundant_experts", 0),
            )

        return []


class NemotronHForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsLoRA,
    SupportsPP,
    SupportsEagle,
    SupportsEagle3,
    IsHybrid,
    SupportsQuant,
    MixtureOfExperts,
    SupportsReplaySSM,
):
    # Relevant only if self.has_moe is True
    is_non_gated_moe = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"backbone": "model", "mtp": None},
        orig_to_new_substr={"A_log": "A", "embeddings": "embed_tokens"},
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        },
    )

    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
    }

    # LoRA specific attributes
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    # Skip MTP (Multi-Token Prediction) layers during LoRA loading
    lora_skip_prefixes = ["mtp."]

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, ...]:
        cache_config = vllm_config.cache_config
        base_dtype = MambaStateDtypeCalculator.mamba2_state_dtype(
            vllm_config.model_config.dtype,
            cache_config.mamba_cache_dtype,
            cache_config.mamba_ssm_cache_dtype,
        )
        if cache_config.use_replayssm:
            return MambaStateDtypeCalculator.append_replayssm_ring(
                base_dtype,
                vllm_config.model_config.dtype,
            )
        return base_dtype

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> MambaStateShapes:
        """Calculate shapes for Mamba's convolutional and state caches.

        Args:
            vllm_config: vLLM config

        Returns:
            Tuple containing:
            - conv_state_shape: Shape for convolutional state cache
            - temporal_state_shape: Shape for state space model cache
            - x_cache/dt_cache/B_cache ring-buffer shapes (use_replayssm only)

        """
        parallel_config = vllm_config.parallel_config
        cache_config = vllm_config.cache_config
        hf_config = vllm_config.model_config.hf_config
        intermediate_size = hf_config.mamba_num_heads * hf_config.mamba_head_dim

        # Replicated Mamba2 mixers keep the full conv/SSM state on every rank;
        # under a plan they keep TP-rank head-group sub-layers instead.
        tp_size = (
            1
            if envs.VLLM_KNAPSACK_NEMOTRON_H_MIXER and not tp_replication_planner.mode()
            else parallel_config.tensor_parallel_size
        )
        base_shape = MambaStateShapeCalculator.mamba2_state_shape(
            intermediate_size=intermediate_size,
            tp_world_size=tp_size,
            n_groups=hf_config.n_groups,
            num_heads=hf_config.mamba_num_heads,
            head_dim=hf_config.mamba_head_dim,
            state_size=hf_config.ssm_state_size,
            conv_kernel=hf_config.conv_kernel,
            num_spec=vllm_config.num_speculative_tokens,
        )
        if cache_config.use_replayssm:
            return MambaStateShapeCalculator.append_replayssm_ring(
                base_shapes=base_shape,
                n_groups=hf_config.n_groups,
                tp_world_size=tp_size,
                logical_window=cache_config.replayssm_buffer_len,
                backend=vllm_config.mamba_config.backend,
                num_speculative_tokens=vllm_config.num_speculative_tokens,
            )
        return base_shape

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.mamba2_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        scheduler_config = vllm_config.scheduler_config

        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = NemotronHModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Set MoE hyperparameters
        if self.model.has_moe:
            self.num_expert_groups = config.n_group

            self.moe_layers = []
            example_moe = None
            for layer in self.model.layers:
                if isinstance(layer, NemotronHMoEDecoderLayer):
                    # Pick last one layer since the first ones
                    # may be dense layers.
                    example_moe = layer.mixer
                    self.moe_layers.append(layer.mixer.experts)

            self.num_moe_layers = len(self.moe_layers)
            assert example_moe is not None
            self.num_logical_experts = example_moe.n_logical_experts
            self.num_physical_experts = example_moe.n_physical_experts
            self.num_local_physical_experts = example_moe.n_local_physical_experts  # noqa: E501
            self.num_routed_experts = example_moe.n_routed_experts
            self.num_shared_experts = example_moe.n_shared_experts
            self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer, NemotronHMoEDecoderLayer):
                moe = layer.mixer
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
