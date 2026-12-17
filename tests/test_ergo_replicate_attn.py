# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention replicated across TP ranks (VLLM_KNAPSACK_ERGO_ATTN).

Under a fake TP=2 rank 1, a replicated layer must hold every head, load whole
checkpoint tensors and never all-reduce; `replicates_attention` must refuse the
layouts that shard heads, tokens or KV on their own. Ergo ships only in the
amazon-fmr-ergo image, so elsewhere this file is skipped.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("vllm.models.ergo.nvidia.model")

import vllm.envs as envs  # noqa: E402
import vllm.models.ergo.nvidia.attention as ergo_attention  # noqa: E402
import vllm.models.ergo.nvidia.model as ergo_model  # noqa: E402
from vllm.model_executor import parameter  # noqa: E402
from vllm.model_executor.layers import linear  # noqa: E402
from vllm.triton_utils import tp_synced_autotune  # noqa: E402

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, TP_SIZE = 128, 4, 2, 32, 2
Q_ROWS, KV_ROWS = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM


def _forbidden_all_reduce(*args, **kwargs):
    raise AssertionError("all-reduce in a replicated attention layer")


def _fake_tp_rank_1(monkeypatch) -> None:
    """Pretend to be rank 1 of a TP=2 group whose all-reduce must never run."""
    for module in (linear, parameter):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: TP_SIZE
        )
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(
        linear, "tensor_model_parallel_all_reduce", _forbidden_all_reduce
    )
    monkeypatch.setattr(
        ergo_attention, "tensor_model_parallel_all_reduce", _forbidden_all_reduce
    )


def _fake_attention(num_heads, head_size, scale, num_kv_heads=None, **kwargs):
    backend = SimpleNamespace(
        supports_kv_cache_update_bypass=False, forward_includes_kv_cache_update=True
    )
    return SimpleNamespace(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        attn_backend=backend,
        kv_cache_dtype="auto",
        query_quant=None,
        kv_cache_update_bypass=False,
        **kwargs,
    )


def _build_attention(monkeypatch, replicate: bool) -> nn.Module:
    monkeypatch.setattr(ergo_attention, "Attention", _fake_attention)
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=1e-12,
        max_position_embeddings=4096,
        rope_theta=1e6,
        global_attention_scale=None,
        local_attention_window=512,
        # A global layer: no RoPE table to build.
        is_local_layer=lambda layer_id: False,
    )
    return ergo_attention.ErgoAttention(
        config,
        layer_id=3,
        cache_config=None,
        quant_config=None,
        prefix="model.layers.3.attention",
        replicate=replicate,
    )


def _checkpoint(rows: int, cols: int, shard_id: str) -> torch.Tensor:
    # Distinct values per row, so a rank-1 slice can't pass for the whole.
    weight = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    weight.shard_id = shard_id
    return weight


def _load_qkv(attn: nn.Module) -> dict[str, torch.Tensor]:
    ckpt = {
        "q": _checkpoint(Q_ROWS, HIDDEN, "q"),
        "k": _checkpoint(KV_ROWS, HIDDEN, "k"),
        "v": _checkpoint(KV_ROWS, HIDDEN, "v"),
    }
    param = attn.wqkv.weight
    for name, weight in ckpt.items():
        param.weight_loader(param, weight, name)
    return ckpt


def test_replicated_attention_holds_and_loads_every_head(
    monkeypatch, default_vllm_config
):
    _fake_tp_rank_1(monkeypatch)
    attn = _build_attention(monkeypatch, replicate=True)

    qkv = attn.wqkv
    assert (qkv.tp_rank, qkv.tp_size) == (0, 1)
    assert (qkv.num_heads, qkv.num_kv_heads) == (HEADS, KV_HEADS)
    assert (attn.attn.num_heads, attn.attn.num_kv_heads) == (HEADS, KV_HEADS)
    assert (attn.q_size, attn.kv_size) == (Q_ROWS, KV_ROWS)
    assert qkv.weight.shape == (Q_ROWS + 2 * KV_ROWS, HIDDEN)

    ckpt = _load_qkv(attn)
    q, k, v = qkv.weight.data.split([Q_ROWS, KV_ROWS, KV_ROWS])
    for got, name in ((q, "q"), (k, "k"), (v, "v")):
        torch.testing.assert_close(got, ckpt[name].to(got.dtype), rtol=0, atol=0)


def test_sharded_attention_still_loads_its_rank_shard(monkeypatch, default_vllm_config):
    # Control: without replicate the same fake world gives rank 1 its half.
    _fake_tp_rank_1(monkeypatch)
    attn = _build_attention(monkeypatch, replicate=False)

    qkv = attn.wqkv
    assert (qkv.num_heads, qkv.num_kv_heads) == (HEADS // 2, KV_HEADS // 2)
    assert (qkv.tp_rank, attn.wo.tp_size) == (1, TP_SIZE)
    ckpt = _load_qkv(attn)
    q = qkv.weight.data[: Q_ROWS // 2]
    torch.testing.assert_close(q, ckpt["q"][Q_ROWS // 2 :].to(q.dtype), rtol=0, atol=0)


def test_replicated_wo_is_whole_and_never_reduces(monkeypatch, default_vllm_config):
    _fake_tp_rank_1(monkeypatch)
    wo = _build_attention(monkeypatch, replicate=True).wo

    assert (wo.tp_rank, wo.tp_size) == (0, 1)
    assert wo.weight.shape == (HIDDEN, Q_ROWS)
    full = torch.randn(HIDDEN, Q_ROWS).to(wo.weight.dtype)
    wo.weight.weight_loader(wo.weight, full)
    torch.testing.assert_close(wo.weight.data, full, rtol=0, atol=0)

    # A forward reaching the all-reduce would raise; the output is complete.
    x = torch.randn(3, Q_ROWS).to(wo.weight.dtype)
    out, _ = wo(x)
    torch.testing.assert_close(out, x @ full.T)


def _vllm_config(**overrides) -> SimpleNamespace:
    parallel = dict(
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        tensor_parallel_size=TP_SIZE,
    )
    parallel.update(overrides.pop("parallel", {}))
    config = dict(
        parallel_config=SimpleNamespace(**parallel),
        kernel_config=SimpleNamespace(moe_backend="auto"),
        additional_config={},
        kv_transfer_config=None,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


@pytest.fixture
def installs(monkeypatch) -> list[bool]:
    calls: list[bool] = []
    monkeypatch.setattr(tp_synced_autotune, "install", lambda: calls.append(True))
    return calls


def test_replicates_attention_follows_the_flag(monkeypatch, installs):
    monkeypatch.setattr(envs, "VLLM_KNAPSACK_ERGO_ATTN", False)
    # Off: refusable layouts don't matter and nothing is installed.
    off = _vllm_config(parallel=dict(enable_expert_parallel=True))
    assert ergo_model.replicates_attention(off) is False
    assert installs == []

    monkeypatch.setattr(envs, "VLLM_KNAPSACK_ERGO_ATTN", True)
    # TP=1 has nothing to replicate.
    tp1 = _vllm_config(parallel=dict(tensor_parallel_size=1))
    assert ergo_model.replicates_attention(tp1) is False
    assert ergo_model.replicates_attention(_vllm_config()) is True
    assert installs == [True]


@pytest.mark.parametrize(
    ("overrides", "what"),
    [
        (
            dict(
                parallel=dict(enable_expert_parallel=True),
                kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
            ),
            "sequence parallelism",
        ),
        (dict(parallel=dict(decode_context_parallel_size=2)), "context parallel"),
        (dict(parallel=dict(prefill_context_parallel_size=2)), "context parallel"),
        (dict(parallel=dict(enable_expert_parallel=True)), "expert parallelism"),
        (
            dict(additional_config={"decode_backend": "latency_specialized"}),
            "latency_specialized",
        ),
        (dict(kv_transfer_config=object()), "KV transfer"),
    ],
)
def test_replicates_attention_refuses(monkeypatch, installs, overrides, what):
    monkeypatch.setattr(envs, "VLLM_KNAPSACK_ERGO_ATTN", True)
    with pytest.raises(NotImplementedError, match=what):
        ergo_model.replicates_attention(_vllm_config(**overrides))
    assert installs == []
