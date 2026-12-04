# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The planner on DeepSeek-V4.1: KV sizing and the plan-aware gates."""

from types import SimpleNamespace

import vllm.envs as envs
from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn, model


def _config(**kw):
    hf = SimpleNamespace(
        index_head_dim=128,
        compress_ratios=[0, 1, 2, 2, 0, 1],
        kv_source_layer_ids=[1, 2, 5],
        index_source_layer_ids=[1, 5],
        num_hidden_layers=6,
        **kw,
    )
    return SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))


def test_kv_counts_only_kv_sources_scaled_by_ratio(monkeypatch):
    monkeypatch.setattr(model, "_indexer_uses_fp4", lambda cfg: False)
    attn = SimpleNamespace(
        compressed_bytes_per_token=288, _uses_fp8_ds_mla_layout=lambda: True
    )
    first = SimpleNamespace(attn=attn, layer_idx=0)
    keys = 128 + 4  # fp8 keys plus one fp32 scale per 128
    total, layer = model._kv_bytes_per_token(first, _config(), 6)
    assert total == int((288 + keys) / 1 + 288 / 2 + (288 + keys) / 1)
    assert layer == 288 + keys
    # A later PP stage sees only its own sources.
    first.layer_idx = 3
    assert model._kv_bytes_per_token(first, _config(), 6)[0] == 288 + keys


def test_mega_attention_is_chosen_for_tp_under_a_plan(monkeypatch):
    """Under a plan the layers mix: the class must serve the sharded layers."""
    monkeypatch.setattr(
        flash_mla_mega_attn, "is_flashmla_mega_attn_supported", lambda: (True, "")
    )
    monkeypatch.setattr(flash_mla_mega_attn, "WV_GROUP_SIZE", 8)
    monkeypatch.setattr(envs, "VLLM_DSV41_REPLICATE_MIXER", True, raising=False)
    cfg = _config(num_attention_heads=64, o_groups=8)
    # TP16 leaves 4 heads per rank: unservable sharded, servable whole.
    cfg.parallel_config = SimpleNamespace(tensor_parallel_size=16)
    is_available = flash_mla_mega_attn.DeepseekV4MegaAttnAttention.is_available_for
    monkeypatch.setattr(envs, "VLLM_TP_REPLICATION_PLAN", "", raising=False)
    assert is_available(cfg)
    monkeypatch.setattr(envs, "VLLM_TP_REPLICATION_PLAN", "auto", raising=False)
    assert not is_available(cfg)
