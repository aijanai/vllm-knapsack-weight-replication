# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_KNAPSACK_QWEN3_5_FFN: every TP rank holds each dense MLP whole.

Shared by the CUDA model (`vllm.models.qwen3_5.nvidia.model`) and the generic one
(`vllm.model_executor.models.qwen3_5`).
"""

from typing import Any


def setup_replicated_ffn(config: Any, parallel_config: Any) -> None:
    """Checks and cross-rank determinism for VLLM_KNAPSACK_QWEN3_5_FFN."""
    if config.model_type != "qwen3_5_text":
        raise NotImplementedError(
            "VLLM_KNAPSACK_QWEN3_5_FFN applies to dense Qwen3.5 models only."
        )
    # The layouts where tp_synced_autotune.configure() turns syncing off: ranks
    # would tune the replicated MLP each on their own.
    unsynced = [
        name
        for name, active in (
            ("expert parallelism", parallel_config.enable_expert_parallel),
            ("sequence-parallel MoE", parallel_config.use_sequence_parallel_moe),
            (
                "context parallelism",
                parallel_config.decode_context_parallel_size > 1
                or parallel_config.prefill_context_parallel_size > 1,
            ),
        )
        if active
    ]
    if unsynced:
        raise NotImplementedError(
            "VLLM_KNAPSACK_QWEN3_5_FFN is not supported with "
            + ", ".join(unsynced)
            + "."
        )
    # Nothing re-syncs ranks after a replicated MLP: autotune must agree.
    from vllm.triton_utils.tp_synced_autotune import install

    install()
    # Same for kernels torch.compile generates: Inductor benchmarks configs that
    # change numerics per process unless told not to.
    import torch._inductor.config as inductor_config

    inductor_config.deterministic = True


def replicate_ffn(layer_idx: int, vllm_config: Any) -> bool:
    """Whether layer `layer_idx` keeps its dense MLP whole on every TP rank.

    VLLM_KNAPSACK_PLAN decides when set (kind "qwen35_ffn"), else the switch;
    a planned layer runs the switch's setup itself.
    """
    import vllm.envs as envs

    if not envs.VLLM_KNAPSACK_PLAN.strip():
        return envs.VLLM_KNAPSACK_QWEN3_5_FFN
    from vllm.model_executor.layers.tp_replication_planner import should_replicate

    if not should_replicate("qwen35_ffn", layer_idx, envs.VLLM_KNAPSACK_QWEN3_5_FFN):
        return False
    setup_replicated_ffn(
        vllm_config.model_config.hf_text_config, vllm_config.parallel_config
    )
    return True


def kv_bytes_per_token(vllm_config: Any, start: int, end: int) -> tuple[int, int]:
    """KV bytes per token of layers [start, end) on a TP rank, and of one
    full-attention layer. GDN states are per request: spread over the tokens
    a session holds. FFN replication changes neither."""
    import math

    import vllm.envs as envs
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase

    mc, cc = vllm_config.model_config, vllm_config.cache_config
    config = mc.hf_text_config
    tp = vllm_config.parallel_config.tensor_parallel_size
    itemsize = 1 if "fp8" in str(cc.cache_dtype) else mc.dtype.itemsize
    kv_heads = max(1, config.num_key_value_heads // tp)
    attn = 2 * kv_heads * config.head_dim * itemsize
    shapes = Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config(vllm_config)
    dtypes = Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config(vllm_config)
    state = sum(math.prod(s) * d.itemsize for s, d in zip(shapes, dtypes))
    tokens = envs.VLLM_KNAPSACK_SESSION_TOKENS or mc.max_model_len
    types = config.layer_types[start:end]
    n_attn = sum(1 for t in types if t == "full_attention")
    n_gdn = sum(1 for t in types if t == "linear_attention")
    return n_attn * attn + n_gdn * state // max(tokens, 1), attn


def plan_ffn_replication(vllm_config: Any, first: Any, start: int, end: int) -> None:
    """Offer the dense MLPs of PP stage [start, end) after `first` to the planner.

    `first` is the stage's first layer, built plain TP: its MLP shards give the
    extra bytes of a replicated MLP.
    """
    import torch

    import vllm.envs as envs
    from vllm.model_executor.layers import tp_replication_planner as planner

    pc = vllm_config.parallel_config
    tp = pc.tensor_parallel_size
    if (
        tp == 1
        or planner.mode() != "auto"
        or vllm_config.model_config.hf_text_config.model_type != "qwen3_5_text"
        # Layouts setup_replicated_ffn refuses.
        or pc.enable_expert_parallel
        or pc.use_sequence_parallel_moe
        or pc.decode_context_parallel_size > 1
        or pc.prefill_context_parallel_size > 1
    ):
        return
    shard = sum(p.numel() * p.element_size() for p in first.mlp.parameters())
    # The loader builds the model under its activation dtype.
    itemsize = torch.get_default_dtype().itemsize
    sc = vllm_config.speculative_config
    verify = 1 + (sc.num_speculative_tokens if sc is not None else 0)
    hidden = vllm_config.model_config.hf_text_config.hidden_size
    ar_bytes = envs.VLLM_KNAPSACK_DECODE_BS * verify * hidden * itemsize
    planner.plan_blocks(
        [
            planner.Block("qwen35_ffn", i, shard * (tp - 1), ar_bytes)
            for i in range(first.layer_idx + 1, end)
        ],
        vllm_config,
        *kv_bytes_per_token(vllm_config, start, end),
    )


def chain_partial_outputs(layers: list[Any]) -> frozenset[int]:
    """CUDA model with deferred all-reduces: each input norm reduces the previous
    layer's MLP output only if that one is partial (a plan mixes them).

    Returns the indices of hidden states left partial, as aux captures count them.
    """
    for prev, layer in zip(layers, layers[1:]):
        layer.input_layernorm.reduce_inputs = prev.mlp_output_is_partial
    return frozenset(x.layer_idx + 1 for x in layers if x.mlp_output_is_partial)
