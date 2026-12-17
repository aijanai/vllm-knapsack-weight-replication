# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling 2 attention replicated across TP ranks (VLLM_KNAPSACK_INKLING2_ATTN).

Under a fake TP=2 rank 1, a replicated layer must hold every head, load whole
checkpoint tensors (projections, q/r scales, K/V short convs) and give the conv
state every KV head; the model forward must not all-reduce the attention output,
while the MoE output still goes through its own all-reduce.
`replicates_attention` must refuse the layouts it cannot honor.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("vllm.models.inkling2.nvidia.model")

import vllm.envs as envs  # noqa: E402
import vllm.models.inkling2.nvidia.attention as ink_attention  # noqa: E402
import vllm.models.inkling2.nvidia.model as ink_model  # noqa: E402
import vllm.models.inkling2.nvidia.sconv as ink_sconv  # noqa: E402
from vllm.model_executor import parameter  # noqa: E402
from vllm.model_executor.layers import linear  # noqa: E402
from vllm.models.inkling2.configs import Inkling2ModelConfig  # noqa: E402
from vllm.triton_utils import tp_synced_autotune  # noqa: E402

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, D_REL, TP_SIZE = 128, 4, 2, 32, 4, 2
Q_ROWS, KV_ROWS, KERNEL = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, 4
# qkvr shards: q, r, gate, sinks, k, v.
SHARD_ROWS = [Q_ROWS, HEADS * D_REL, Q_ROWS, HEADS, KV_ROWS, KV_ROWS]


def _forbidden_all_reduce(*args, **kwargs):
    raise AssertionError("all-reduce of a replicated attention output")


def _config(num_layers: int = 2) -> Inkling2ModelConfig:
    # Layer 0 local (static K/V convs), layer 1 full (dynamic K/V convs).
    return Inkling2ModelConfig(
        vocab_size=256,
        hidden_size=HIDDEN,
        num_hidden_layers=num_layers,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        d_rel=D_REL,
        rel_extent=64,
        local_layer_ids=[0],
        sliding_window_size=64,
        sconv_kernel_size=KERNEL,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=64,
        n_layers_per_attn_res_block=2,
    )


@pytest.fixture
def tp2(monkeypatch, default_vllm_config):
    """Rank 1 of a fake TP=2 group whose attention all-reduce must never run."""
    for module in (linear, parameter, ink_attention, ink_sconv):
        if hasattr(module, "get_tensor_model_parallel_rank"):
            monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 1)
        if hasattr(module, "get_tensor_model_parallel_world_size"):
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_world_size", lambda: TP_SIZE
            )
    monkeypatch.setattr(
        ink_model, "get_tensor_model_parallel_world_size", lambda: TP_SIZE
    )
    monkeypatch.setattr(
        default_vllm_config.parallel_config, "tensor_parallel_size", TP_SIZE
    )
    monkeypatch.setattr(tp_synced_autotune, "install", lambda: None)
    return default_vllm_config


def _conv_state(num_kv_heads: int) -> SimpleNamespace:
    return SimpleNamespace(num_kv_heads=num_kv_heads, prefix="conv_state")


def _attention(is_local: bool, replicate: bool, layer: int = 0) -> nn.Module:
    return ink_attention.Inkling2Attention(
        _config(),
        is_local,
        _conv_state(KV_HEADS),
        prefix=f"model.layers.{layer}.attn",
        replicate=replicate,
    )


def _rows(rows: int, cols: int) -> torch.Tensor:
    # Distinct values per row, so a rank-1 slice can't pass for the whole.
    return torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)


def _load_qkvr(attn: nn.Module) -> list[torch.Tensor]:
    param = attn.qkvr.weight
    ckpt = [_rows(rows, HIDDEN) for rows in SHARD_ROWS]
    for shard_id, weight in enumerate(ckpt):
        param.weight_loader(param, weight, shard_id)
    return ckpt


def _exact(got: torch.Tensor, want: torch.Tensor) -> None:
    torch.testing.assert_close(got, want.to(got.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("is_local", [True, False])
def test_replicated_attention_holds_and_loads_every_head(tp2, is_local):
    attn = _attention(is_local, replicate=True)

    assert (attn.num_heads, attn.num_kv_heads) == (HEADS, KV_HEADS)
    assert (attn.qkvr.tp_rank, attn.qkvr.tp_size) == (0, 1)
    assert (attn.wo_ud.tp_rank, attn.wo_ud.tp_size) == (0, 1)
    assert attn.split_sizes[:6] == SHARD_ROWS
    assert attn.wo_ud.weight.shape == (HIDDEN, Q_ROWS)

    ckpt = _load_qkvr(attn)
    rows = attn.qkvr.weight.data[: sum(SHARD_ROWS)]
    for got, want in zip(rows.split(SHARD_ROWS), ckpt):
        _exact(got, want)
    wo = _rows(HIDDEN, Q_ROWS)
    attn.wo_ud.weight.weight_loader(attn.wo_ud.weight, wo)
    _exact(attn.wo_ud.weight.data, wo)

    for param, cols in ((attn.q_scale, HEAD_DIM), (attn.r_scale, D_REL)):
        full = _rows(HEADS, cols)
        param.weight_loader(param, full)
        _exact(param.data, full)

    for conv in (attn.k_sconv, attn.v_sconv):
        assert conv.tp_rank == 0
        if is_local:
            full = _rows(KV_ROWS, KERNEL).unsqueeze(1)
            conv.weight.weight_loader(conv.weight, full)
            _exact(conv.weight.data, full)
        else:
            static = _rows(KERNEL, KV_ROWS)
            proj = _rows(KV_HEADS * KERNEL, HIDDEN)
            conv.static_w.weight_loader(conv.static_w, static)
            conv.weight_proj.weight_loader(conv.weight_proj, proj)
            _exact(conv.static_w.data, static)
            _exact(conv.weight_proj.data, proj)


@pytest.mark.parametrize("is_local", [True, False])
def test_sharded_attention_still_loads_its_rank_shard(tp2, is_local):
    # Control: without replicate the same fake world gives rank 1 its half.
    attn = _attention(is_local, replicate=False)

    assert (attn.num_heads, attn.num_kv_heads) == (HEADS // 2, KV_HEADS // 2)
    assert (attn.qkvr.tp_rank, attn.wo_ud.tp_size) == (1, TP_SIZE)
    ckpt = _load_qkvr(attn)
    q = attn.qkvr.weight.data[: Q_ROWS // 2]
    _exact(q, ckpt[0][Q_ROWS // 2 :])

    full = _rows(HEADS, HEAD_DIM)
    attn.q_scale.weight_loader(attn.q_scale, full)
    _exact(attn.q_scale.data, full[HEADS // 2 :])

    conv = attn.k_sconv
    if is_local:
        full = _rows(KV_ROWS, KERNEL).unsqueeze(1)
        conv.weight.weight_loader(conv.weight, full)
        _exact(conv.weight.data, full[KV_ROWS // 2 :])
    else:
        static = _rows(KERNEL, KV_ROWS)
        conv.static_w.weight_loader(conv.static_w, static)
        _exact(conv.static_w.data, static[:, KV_ROWS // 2 :])


class _Recorder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.kwargs = args, kwargs
        self.num_kv_heads = kwargs.get("num_kv_heads")
        self.prefix = kwargs.get("prefix", "")


@pytest.mark.parametrize("flag", [True, False])
def test_decoder_layer_follows_the_flag(monkeypatch, tp2, flag):
    monkeypatch.setattr(envs, "VLLM_KNAPSACK_INKLING2_ATTN", flag)
    monkeypatch.setattr(ink_model, "InklingConvState", _Recorder)
    monkeypatch.setattr(ink_model, "Inkling2MoE", _Recorder)

    layer = ink_model.Inkling2DecoderLayer(_config(), 1, None, "model.layers.1")

    assert layer.replicate_attn is flag
    assert layer.attn.replicate is flag
    heads = (HEADS, KV_HEADS) if flag else (HEADS // 2, KV_HEADS // 2)
    assert (layer.attn.num_heads, layer.attn.num_kv_heads) == heads
    # The conv state divides by TP: replicated, it must still see every KV head.
    assert layer.conv_state.num_kv_heads == KV_HEADS * (TP_SIZE if flag else 1)


class _Norm:
    weight, eps = None, 0.0

    def __call__(self, x, index=0):
        return x


class _StubLayer(nn.Module):
    """A decoder layer of identities: attention adds 1, the MoE adds 2."""

    def __init__(self, layer_id: int):
        super().__init__()
        self.is_local = True
        self.num_attn_inputs = 1
        self.conv_state = None
        self.attn_norm = self.mlp_norm = _Norm()
        self.attn_sconv = lambda x, positions: x
        self.moe_reduces = 0

    def attention(self, positions, inputs, tau, out=None):
        return inputs[0] + 1

    def mlp(self, x):
        self.moe_reduces += 1  # Inkling2MoE all-reduces inside, as here.
        return x + 2

    def mlp_sconv(self, x, positions, addend, residual, out):
        acc = addend if residual is None else residual + addend
        return out.copy_(acc + x)


def _stub_model(replicate: bool, num_layers: int = 4) -> nn.Module:
    model = object.__new__(ink_model.Inkling2Model)
    nn.Module.__init__(model)
    model.block_size = 2
    model.normalize_values = True
    model.layers = nn.ModuleList(_StubLayer(i) for i in range(num_layers))
    model.attn_res = SimpleNamespace(
        attn_queries=[None] * num_layers,
        mlp_queries=[None] * num_layers,
        output_query=None,
    )
    model.norm = SimpleNamespace(weight=None, eps=0.0)
    model.config = SimpleNamespace(log_scaling_n_floor=None)
    model.allreduce_workspace = None
    model.seq_parallel = None
    model.replicate_attn = replicate
    model.aux_hidden_state_layers = ()
    return model


@pytest.mark.parametrize("replicate", [True, False])
def test_forward_skips_only_the_attention_all_reduce(monkeypatch, replicate):
    calls = []

    def all_reduce(x):
        calls.append(x.shape)
        return x

    monkeypatch.setattr(
        ink_model,
        "tensor_model_parallel_all_reduce",
        _forbidden_all_reduce if replicate else all_reduce,
    )
    monkeypatch.setattr(ink_model, "conv_metadata", lambda owner: None)
    # The AttnRes mix: the running partial (plus the addend), as a 1-input list.
    monkeypatch.setattr(
        ink_model,
        "attn_res",
        lambda stack, last, addend, *args: [last if addend is None else last + addend],
    )
    model = _stub_model(replicate)
    out = model(torch.zeros(3), torch.zeros(3, HIDDEN))

    assert out.shape == (3, HIDDEN)
    assert len(calls) == (0 if replicate else len(model.layers))
    assert [layer.moe_reduces for layer in model.layers] == [1] * len(model.layers)


def _vllm_config(**overrides) -> SimpleNamespace:
    parallel = dict(
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=1,
        tensor_parallel_size=TP_SIZE,
    )
    parallel.update(overrides.pop("parallel", {}))
    config = dict(
        parallel_config=SimpleNamespace(**parallel),
        kv_transfer_config=None,
        lora_config=None,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


@pytest.fixture
def installs(monkeypatch) -> list[bool]:
    calls: list[bool] = []
    monkeypatch.setattr(tp_synced_autotune, "install", lambda: calls.append(True))
    return calls


def test_replicates_attention_follows_the_flag(monkeypatch, installs):
    monkeypatch.setattr(envs, "VLLM_KNAPSACK_INKLING2_ATTN", False)
    # Off: refusable layouts don't matter and nothing is installed.
    off = _vllm_config(parallel=dict(enable_expert_parallel=True))
    assert ink_attention.replicates_attention(off) is False
    assert installs == []

    monkeypatch.setattr(envs, "VLLM_KNAPSACK_INKLING2_ATTN", True)
    # TP=1 has nothing to replicate.
    tp1 = _vllm_config(parallel=dict(tensor_parallel_size=1))
    assert ink_attention.replicates_attention(tp1) is False
    assert ink_attention.replicates_attention(_vllm_config()) is True
    assert installs == [True]


@pytest.mark.parametrize(
    ("overrides", "what"),
    [
        (dict(parallel=dict(decode_context_parallel_size=2)), "context parallel"),
        (dict(parallel=dict(prefill_context_parallel_size=2)), "context parallel"),
        (dict(parallel=dict(pipeline_parallel_size=2)), "pipeline parallel"),
        (dict(parallel=dict(enable_expert_parallel=True)), "expert parallelism"),
        (dict(kv_transfer_config=object()), "KV transfer"),
        (dict(lora_config=object()), "LoRA"),
    ],
)
def test_replicates_attention_refuses(monkeypatch, installs, overrides, what):
    monkeypatch.setattr(envs, "VLLM_KNAPSACK_INKLING2_ATTN", True)
    with pytest.raises(NotImplementedError, match=what):
        ink_attention.replicates_attention(_vllm_config(**overrides))
    assert installs == []
