# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The planner on GLM-5.x-Next: per-layer MLA plans, KDA on the switch.

From amassidda/tp-auto-pkg-glm5next (tests/models/glm5next/test_replicate_mixer.py).
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Glm5NextTextConfig
from vllm.model_executor import parameter
from vllm.model_executor.layers import canonical_topk, linear
from vllm.model_executor.layers.mamba.gdn import base as gdn_base
from vllm.model_executor.model_loader import weight_utils
from vllm.models.glm5next.common import model as glm_model
from vllm.triton_utils import tp_synced_autotune

HIDDEN, TP_SIZE = 32, 2


def _fake_tensor_parallel_world(monkeypatch) -> None:
    """Pretend to be rank 1 of a TP=2 group whose all-reduce must never run."""

    def _forbidden_all_reduce(*args, **kwargs):
        raise AssertionError("tensor-parallel all-reduce after a replicated mixer")

    for module in (linear, parameter, gdn_base, weight_utils):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: TP_SIZE
        )
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(
        linear, "tensor_model_parallel_all_reduce", _forbidden_all_reduce
    )


class _Mixer(nn.Module):
    """Stands in for both mixers and records the `replicate` it was built with."""

    def __init__(self, *args, replicate: bool, **kwargs) -> None:
        super().__init__()
        self.replicate = replicate
        self.o_proj = SimpleNamespace(reduce_results=True)


def _decoder_layers(monkeypatch, value: str) -> list[glm_model.Glm5NextDecoderLayer]:
    _fake_tensor_parallel_world(monkeypatch)
    monkeypatch.setenv("VLLM_KNAPSACK_GLM5NEXT_MIXER", value)
    monkeypatch.setattr(glm_model, "Glm5NextLinearAttention", _Mixer)
    monkeypatch.setattr(glm_model, "Glm5NextMLAAttention", _Mixer)
    config = Glm5NextTextConfig(
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=2,
        first_k_dense_replace=2,
        n_routed_experts=4,
        layer_types=["linear_attention", "deepseek_sparse_attention"],
        mhc=False,
        mla_use_nope=False,
    )
    vllm_config = SimpleNamespace(
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
    )
    return [
        glm_model.Glm5NextDecoderLayer(vllm_config, config, layer_idx=i)
        for i in range(2)
    ]


# GLM-5.3-Flash: three KDA layers, then one MLA layer, repeated (45 layers).
FLASH_LAYER_TYPES = [
    "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(45)
]


@pytest.mark.parametrize(
    ("switch", "plan", "kda", "mla"),
    [
        # Unset plan: the switch alone, as before the planner.
        ("all", "", True, True),
        ("kda", "", True, False),
        # A plan decides the MLA layers; KDA keeps the switch.
        ("all", "none", True, False),
        ("0", "glm5next_mla:1", False, True),
        ("kda", "glm5next_mla:0", True, False),
        ("0", "*:0-100", False, True),
    ],
)
def test_plan_picks_mla_layers_and_kda_keeps_the_switch(
    monkeypatch, default_vllm_config, switch: str, plan: str, kda: bool, mla: bool
):
    from vllm.model_executor.layers import tp_replication_planner as planner

    monkeypatch.setattr(tp_synced_autotune, "install", lambda: None)
    monkeypatch.setattr(canonical_topk, "require_deterministic_sparse_topk", print)
    monkeypatch.setattr(planner, "_plan", {})
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", plan)

    kda_layer, mla_layer = _decoder_layers(monkeypatch, switch)

    assert (kda_layer.self_attn.replicate, mla_layer.self_attn.replicate) == (kda, mla)
    assert (kda_layer.replicate_mixer, mla_layer.replicate_mixer) == (kda, mla)


def _flash_first_mla(tp_shard_numel: int, hidden: int):
    proj = SimpleNamespace(
        parameters=lambda: [torch.empty(tp_shard_numel, dtype=torch.bfloat16)]
    )
    attn = SimpleNamespace(q_lora_rank=1536, q_b_proj=proj, kv_b_proj=proj, o_proj=proj)
    return SimpleNamespace(
        self_attn=attn, layer_idx=3, hidden_size=hidden, is_sequence_parallel=False
    )


@pytest.mark.parametrize("num_spec", [0, 3])
def test_auto_plan_offers_every_mla_layer(monkeypatch, num_spec: int):
    from vllm.model_executor.layers import tp_replication_planner as planner

    calls = []
    monkeypatch.setattr(planner, "plan_blocks", lambda *a: calls.append(a))
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", "8")
    monkeypatch.setenv("VLLM_KNAPSACK_SESSION_TOKENS", "1000")
    monkeypatch.setattr(glm_model, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(glm_model, "_mla_kv_bytes_per_token", lambda *a: 700)
    monkeypatch.setattr(glm_model, "_kda_state_bytes", lambda *a: 10_000)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(layer_types=FLASH_LAYER_TYPES),
            max_model_len=4096,
        ),
        speculative_config=(
            SimpleNamespace(num_speculative_tokens=num_spec) if num_spec else None
        ),
    )
    first = _flash_first_mla(tp_shard_numel=100, hidden=4096)

    glm_model._plan_mla_replication(vllm_config, first, 0, 45)

    ((blocks, _, kv_bytes, layer_kv_bytes),) = calls
    # 11 MLA layers (3, 7, ..., 43); layer 3 sizes the others and is offered too
    # (rebuilt whole if the plan takes it).
    assert [b.layer_idx for b in blocks] == list(range(3, 45, 4))
    assert {b.kind for b in blocks} == {"glm5next_mla"}
    # q_b, kv_b and o_proj shards, 3 more per rank at TP=4.
    assert {b.extra_bytes for b in blocks} == {3 * 100 * 2 * 3}
    itemsize = torch.get_default_dtype().itemsize
    assert {b.ar_bytes for b in blocks} == {8 * (1 + num_spec) * 4096 * itemsize}
    # MLA latent and indexer per token; 34 KDA states spread over 1000 tokens.
    assert kv_bytes == 11 * 700 + 34 * 10_000 // 1000
    assert layer_kv_bytes == 700


@pytest.mark.parametrize(
    ("plan", "parallel"),
    [
        ("", {}),
        ("glm5next_mla:7", {}),
        ("auto", {"enable_expert_parallel": True}),
        ("auto", {"decode_context_parallel_size": 2}),
    ],
)
def test_no_auto_plan_without_auto_or_with_ep_cp(monkeypatch, plan, parallel):
    from vllm.model_executor.layers import tp_replication_planner as planner

    calls = []
    monkeypatch.setattr(planner, "plan_blocks", lambda *a: calls.append(a))
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", plan)
    monkeypatch.setattr(glm_model, "get_tensor_model_parallel_world_size", lambda: 4)
    pc = dict(
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    pc.update(parallel)
    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(**pc))
    glm_model._plan_mla_replication(vllm_config, _flash_first_mla(1, 4096), 0, 45)
    assert calls == []


def test_kda_state_bytes_of_glm53_flash_at_tp4(monkeypatch):
    hf_config = SimpleNamespace(
        linear_num_heads=64, linear_head_dim=128, linear_conv_kernel_dim=4
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        model_config=SimpleNamespace(hf_text_config=hf_config, dtype=torch.bfloat16),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto"
        ),
        speculative_config=None,
    )
    monkeypatch.setenv("VLLM_KNAPSACK_GLM5NEXT_MIXER", "0")
    sharded = glm_model._kda_state_bytes(vllm_config)
    # 16 heads x 128 x 128 recurrent state per rank, plus the q|k|v conv window.
    assert sharded >= 16 * 128 * 128 * 2
    monkeypatch.setenv("VLLM_KNAPSACK_GLM5NEXT_MIXER", "kda")
    assert glm_model._kda_state_bytes(vllm_config) == 4 * sharded


def test_disable_shardq_turns_off_every_mla_layer():
    def layer(indexer: bool):
        k_cache = SimpleNamespace(use_shardq=True)
        return SimpleNamespace(
            self_attn=SimpleNamespace(
                mla_attn=SimpleNamespace(mla_attn=SimpleNamespace(use_shardq=True)),
                indexer=(
                    SimpleNamespace(indexer_op=SimpleNamespace(k_cache=k_cache))
                    if indexer
                    else None
                ),
            )
        )

    layers = [layer(True), layer(False)]
    glm_model._disable_shardq(layers)
    assert not any(x.self_attn.mla_attn.mla_attn.use_shardq for x in layers)
    assert not layers[0].self_attn.indexer.indexer_op.k_cache.use_shardq
