# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron-H with VLLM_KNAPSACK_NEMOTRON_H_MIXER under a fake TP=2.

Rank 1 must build every Mamba2 / attention mixer whole (all heads, no
all-reduce) and size its Mamba state and attention KV cache for all heads.
Under VLLM_KNAPSACK_PLAN, planned attention and Mamba2 layers keep whole
weights and TP-rank KV/state sub-layers (head groups).
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import NemotronHConfig

from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.mamba import mamba_mixer2
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.models import nemotron_h
from vllm.platforms import interface

TP_SIZE = 2
HIDDEN, HEADS, HEAD_DIM, GROUPS, STATE, CONV = 16, 4, 4, 2, 8, 4
INTERMEDIATE = HEADS * HEAD_DIM
CONV_DIM = INTERMEDIATE + 2 * GROUPS * STATE
ATTN_HEADS, KV_HEADS, ATTN_HEAD_DIM = 4, 2, 4
ENV = "VLLM_KNAPSACK_NEMOTRON_H_MIXER"


def _tiny_config(**kwargs) -> NemotronHConfig:
    return NemotronHConfig(
        **kwargs,
        vocab_size=32,
        hidden_size=HIDDEN,
        mamba_num_heads=HEADS,
        mamba_head_dim=HEAD_DIM,
        n_groups=GROUPS,
        ssm_state_size=STATE,
        conv_kernel=CONV,
        num_attention_heads=ATTN_HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=ATTN_HEAD_DIM,
    )


class _Attention(nn.Module):
    """Records what the attention mixer asks the KV cache to hold.

    Its forward is head-local GQA: query head h gets q_h + v of its kv head,
    so splitting heads into groups must give the same output as one call.
    """

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_size, self.prefix = head_size, kwargs.get("prefix")

    def forward(self, q, k, v):
        q = q.reshape(q.shape[0], self.num_heads, self.head_size)
        v = v.reshape(v.shape[0], self.num_kv_heads, self.head_size)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        return (q + v).reshape(q.shape[0], -1)


@pytest.fixture
def fake_tp_rank1(monkeypatch, default_vllm_config):
    """Pretend to be rank 1 of a TP=2 group whose all-reduce must never run."""

    def _forbidden_all_reduce(*args, **kwargs):
        raise AssertionError("tensor-parallel all-reduce in a replicated mixer")

    for module in (linear, parameter, mamba_mixer2, weight_utils):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: TP_SIZE
        )
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(
        nemotron_h, "get_tensor_model_parallel_world_size", lambda: TP_SIZE
    )
    monkeypatch.setattr(
        linear, "tensor_model_parallel_all_reduce", _forbidden_all_reduce
    )
    monkeypatch.setattr(nemotron_h, "Attention", _Attention)


def _mamba_layer(monkeypatch, replicate: bool, prefix: str):
    monkeypatch.setenv(ENV, "1" if replicate else "0")
    return nemotron_h.NemotronHMambaDecoderLayer(_tiny_config(), 0, prefix=prefix)


def _state_shape_from_config(monkeypatch, replicate: bool):
    monkeypatch.setenv(ENV, "1" if replicate else "0")
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=TP_SIZE),
        cache_config=SimpleNamespace(use_replayssm=False),
        model_config=SimpleNamespace(hf_config=_tiny_config()),
        num_speculative_tokens=0,
    )
    return nemotron_h.NemotronHForCausalLM.get_mamba_state_shape_from_config(
        vllm_config
    )


def _full_state_shape(tp_world_size: int):
    return MambaStateShapeCalculator.mamba2_state_shape(
        tp_world_size=tp_world_size,
        intermediate_size=INTERMEDIATE,
        n_groups=GROUPS,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        state_size=STATE,
        conv_kernel=CONV,
    )


def test_replicated_mamba_mixer_holds_all_heads(monkeypatch, fake_tp_rank1):
    # Control: without the flag, rank 1 holds half of every head-sharded tensor.
    sharded = _mamba_layer(monkeypatch, False, "sharded").mixer
    assert sharded.A.shape == (HEADS // TP_SIZE,)
    assert sharded.get_state_shape() == _full_state_shape(TP_SIZE)

    mixer = _mamba_layer(monkeypatch, True, "replicated").mixer
    assert mixer.replicate and mixer.tp_size == 1
    assert mixer.in_proj.weight.shape == (
        2 * INTERMEDIATE + 2 * GROUPS * STATE + HEADS,
        HIDDEN,
    )
    assert mixer.conv1d.weight.shape == (CONV_DIM, 1, CONV)
    assert mixer.out_proj.weight.shape == (HIDDEN, INTERMEDIATE)
    assert mixer.norm.weight.shape == (INTERMEDIATE,)
    for name in ("A", "D", "dt_bias"):
        assert getattr(mixer, name).shape == (HEADS,), name

    # Rank 1 must load the whole checkpoint tensor, not narrow to its shard.
    full = torch.arange(1, HEADS + 1, dtype=torch.float32)
    for name in ("D", "dt_bias"):
        getattr(mixer, name).weight_loader(getattr(mixer, name), full)
        torch.testing.assert_close(getattr(mixer, name).data, full)
    mixer.A.weight_loader(mixer.A, full)
    torch.testing.assert_close(mixer.A.data, -torch.exp(full))

    # Mixer state and the cache NemotronHForCausalLM allocates: all heads.
    assert mixer.get_state_shape() == _full_state_shape(1)
    assert mixer.get_state_shape()[1] == (HEADS, HEAD_DIM, STATE)
    assert _state_shape_from_config(monkeypatch, True) == mixer.get_state_shape()
    assert _state_shape_from_config(monkeypatch, False) == sharded.get_state_shape()


def test_replicated_out_projections_do_not_reduce(monkeypatch, fake_tp_rank1):
    x = torch.randn(3, INTERMEDIATE)
    sharded = _mamba_layer(monkeypatch, False, "sharded").mixer
    with pytest.raises(AssertionError, match="all-reduce"):
        sharded.out_proj(x[:, : INTERMEDIATE // TP_SIZE])

    mixer = _mamba_layer(monkeypatch, True, "replicated").mixer
    mixer.out_proj.weight.data.normal_()
    out, _ = mixer.out_proj(x)
    torch.testing.assert_close(out, x @ mixer.out_proj.weight.T)

    attn = nemotron_h.NemotronHAttentionDecoderLayer(
        _tiny_config(), 0, prefix="attn"
    ).mixer
    attn.o_proj.weight.data.normal_()
    y = torch.randn(3, ATTN_HEADS * ATTN_HEAD_DIM)
    out, _ = attn.o_proj(y)
    torch.testing.assert_close(out, y @ attn.o_proj.weight.T)


def test_replicated_attention_caches_all_kv_heads(monkeypatch, fake_tp_rank1):
    monkeypatch.setenv(ENV, "0")
    sharded = nemotron_h.NemotronHAttentionDecoderLayer(_tiny_config(), 0).mixer
    assert sharded.attn.num_kv_heads == KV_HEADS // TP_SIZE

    monkeypatch.setenv(ENV, "1")
    attn = nemotron_h.NemotronHAttentionDecoderLayer(_tiny_config(), 0).mixer
    assert (attn.num_heads, attn.num_kv_heads) == (ATTN_HEADS, KV_HEADS)
    assert (attn.attn.num_heads, attn.attn.num_kv_heads) == (ATTN_HEADS, KV_HEADS)
    qkv_rows = (ATTN_HEADS + 2 * KV_HEADS) * ATTN_HEAD_DIM
    assert attn.qkv_proj.weight.shape == (qkv_rows, HIDDEN)

    # The platform's KV page sizing must agree with the layer, for Nemotron-H only.
    def vllm_config(model_type: str):
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type),
            get_total_num_kv_heads=lambda: KV_HEADS,
            get_num_kv_heads=lambda parallel_config: KV_HEADS // TP_SIZE,
        )
        return SimpleNamespace(model_config=model_config, parallel_config=None)

    assert interface._attn_kv_heads_per_rank(vllm_config("nemotron_h")) == KV_HEADS
    assert interface._attn_kv_heads_per_rank(vllm_config("llama")) == 1
    monkeypatch.setenv(ENV, "0")
    assert interface._attn_kv_heads_per_rank(vllm_config("nemotron_h")) == 1


@pytest.mark.parametrize(
    "parallel",
    [
        {"enable_expert_parallel": True},
        {"use_sequence_parallel_moe": True},
        {"decode_context_parallel_size": 2},
        {"prefill_context_parallel_size": 2},
    ],
)
def test_replication_refuses_ep_sp_cp(monkeypatch, parallel):
    monkeypatch.setenv(ENV, "1")
    parallel_config = SimpleNamespace(
        **{
            "enable_expert_parallel": False,
            "use_sequence_parallel_moe": False,
            "decode_context_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            **parallel,
        }
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=_tiny_config()),
        cache_config=None,
        quant_config=None,
        parallel_config=parallel_config,
    )
    with pytest.raises(NotImplementedError, match=ENV):
        nemotron_h.NemotronHModel(vllm_config=vllm_config)


# Per-layer plans (VLLM_KNAPSACK_PLAN): attention only, in TP-rank head groups.
PLAN = "VLLM_KNAPSACK_PLAN"


@pytest.fixture
def fresh_plan(monkeypatch):
    from vllm.model_executor.layers import tp_replication_planner as P

    monkeypatch.setattr(P, "_plan", {})
    monkeypatch.setattr(P, "_budget_used", 0)
    monkeypatch.setattr(P, "_assumed", {})


def _attn_layer(idx: int = 0, config=None, prefix: str = "model.layers.0"):
    return nemotron_h.NemotronHAttentionDecoderLayer(
        config or _tiny_config(), idx, prefix=prefix
    ).mixer


def test_planned_attention_splits_into_tp_rank_groups(
    monkeypatch, fake_tp_rank1, fresh_plan
):
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setenv(PLAN, "nemotronh_attn:0")
    attn = _attn_layer(0, prefix="model.layers.0")
    # Weights whole, as with the switch: no all-reduce after o_proj.
    qkv_rows = (ATTN_HEADS + 2 * KV_HEADS) * ATTN_HEAD_DIM
    assert attn.qkv_proj.weight.shape == (qkv_rows, HIDDEN)
    assert attn.o_proj.weight.shape == (HIDDEN, ATTN_HEADS * ATTN_HEAD_DIM)
    # KV: one sub-layer per TP rank's heads, named "<prefix>.attn.g<i>".
    assert list(attn.attn) == ["g0", "g1"]
    for i, sub in enumerate(attn.attn.values()):
        assert sub.prefix == f"model.layers.0.mixer.attn.g{i}"
        assert (sub.num_heads, sub.num_kv_heads) == (
            ATTN_HEADS // TP_SIZE,
            KV_HEADS // TP_SIZE,
        )

    # A layer the plan leaves out stays plain TP.
    plain = _attn_layer(1, prefix="model.layers.1")
    assert plain.head_groups is None
    assert plain.attn.num_kv_heads == KV_HEADS // TP_SIZE


def test_head_groups_match_one_all_heads_call(monkeypatch, fake_tp_rank1, fresh_plan):
    monkeypatch.setenv(PLAN, "nemotronh_attn:0")
    split = _attn_layer(0, prefix="split.0")
    monkeypatch.setenv(PLAN, "")
    monkeypatch.setenv(ENV, "1")
    whole = _attn_layer(0, prefix="whole.0")
    assert whole.head_groups is None and whole.attn.num_heads == ATTN_HEADS
    for p in (*split.parameters(), *whole.parameters()):
        p.data.normal_()
    whole.load_state_dict(split.state_dict())
    x = torch.randn(5, HIDDEN)
    torch.testing.assert_close(split(x), whole(x))


def test_plan_leaves_mtp_alone_and_the_switch_means_all(
    monkeypatch, fake_tp_rank1, fresh_plan
):
    config = _tiny_config()
    attn, mamba = nemotron_h.ATTN_KIND, nemotron_h.MAMBA_KIND
    monkeypatch.setenv(PLAN, "*:0-1000000")
    monkeypatch.setenv(ENV, "0")
    # MTP layers sit past num_hidden_layers: never split.
    mtp = _attn_layer(config.num_hidden_layers, config, "mtp.layers.0")
    assert mtp.head_groups is None and mtp.attn.num_kv_heads == 1
    assert not nemotron_h.replicate_mixer(mamba, config.num_hidden_layers, config)
    # Under a plan Mamba2 follows it, split into TP-rank head groups.
    assert _mamba_layer(monkeypatch, False, "m0").mixer.head_groups == TP_SIZE

    def reset(plan: str):
        monkeypatch.setenv(PLAN, plan)
        nemotron_h.tp_replication_planner._plan.clear()  # parsed once per process

    # The switch under a plan: every (non-MTP) layer of both kinds, split.
    reset("nemotronh_attn:5")
    monkeypatch.setenv(ENV, "1")
    assert all(nemotron_h.replicate_mixer(k, 0, config) for k in (attn, mamba))
    assert not nemotron_h.replicate_mixer(attn, config.num_hidden_layers, config)
    assert _mamba_layer(monkeypatch, True, "m1").mixer.head_groups == TP_SIZE
    # "none" replicates nothing, the switch included.
    reset("none")
    assert not any(nemotron_h.replicate_mixer(k, 0, config) for k in (attn, mamba))
    # Unset plan: the switch's own path (one full state, no groups).
    reset("")
    mixer = _mamba_layer(monkeypatch, True, "m2").mixer
    assert mixer.replicate and mixer.head_groups == 0


def test_platform_kv_heads_under_a_plan(monkeypatch):
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="nemotron_h"),
        get_total_num_kv_heads=lambda: KV_HEADS,
        get_num_kv_heads=lambda parallel_config: KV_HEADS // TP_SIZE,
    )
    cfg = SimpleNamespace(model_config=model_config, parallel_config=None)
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv(PLAN, "")
    assert interface._attn_kv_heads_per_rank(cfg) == KV_HEADS
    # Split layers keep TP-rank KV specs, like the unreplicated ones.
    monkeypatch.setenv(PLAN, "auto")
    assert interface._attn_kv_heads_per_rank(cfg) == KV_HEADS // TP_SIZE


def _plan_inputs(monkeypatch, pattern: str, mtp: bool = False, tp: int = TP_SIZE):
    """Blocks and grouping _plan_nemotronh_replication hands the planner."""
    from vllm.model_executor.layers import tp_replication_planner as P

    names = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}
    config = _tiny_config(
        layers_block_type=[names[c] for c in pattern],
        mtp_layers_block_type=["attention", "moe"],
        num_nextn_predict_layers=1,
    )
    seen: dict = {}

    def plan_blocks(blocks, vllm_config, kv, layer_kv=0, grouping=None):
        seen.update(blocks=blocks, kv=kv, layer_kv=layer_kv, grouping=grouping)

    monkeypatch.setattr(P, "plan_blocks", plan_blocks)
    monkeypatch.setattr(
        nemotron_h,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    monkeypatch.setattr(nemotron_h, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", "4")
    monkeypatch.setenv("VLLM_KNAPSACK_SESSION_TOKENS", "100")
    vllm_config = SimpleNamespace(
        speculative_config=(
            SimpleNamespace(method="mtp", num_speculative_tokens=1) if mtp else None
        ),
        quant_config=None,
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            use_replayssm=False,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=1000, hf_config=config
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        num_speculative_tokens=1 if mtp else 0,
    )
    nemotron_h._plan_nemotronh_replication(vllm_config, config, "model")
    return seen


def test_plan_offers_attention_blocks_with_kv_and_grouping(
    monkeypatch, fake_tp_rank1, fresh_plan
):
    torch.set_default_dtype(torch.bfloat16)
    try:
        seen = _plan_inputs(monkeypatch, "M*MM*M", mtp=True)
    finally:
        torch.set_default_dtype(torch.float32)
    blocks = [b for b in seen["blocks"] if b.kind == "nemotronh_attn"]
    assert [(b.kind, b.layer_idx) for b in blocks] == [
        ("nemotronh_attn", 1),
        ("nemotronh_attn", 4),
    ]
    # Rank KV per token per layer: 1 kv head x head_dim x (K, V) x bf16.
    layer_kv = 1 * ATTN_HEAD_DIM * 2 * 2
    assert seen["layer_kv"] == layer_kv
    # qkv rows x hidden, plus o_proj hidden x its input (sharded by heads).
    shard = (ATTN_HEADS // 2 + 2 + ATTN_HEADS // 2) * ATTN_HEAD_DIM * HIDDEN * 2
    whole = (ATTN_HEADS + 2 * KV_HEADS + ATTN_HEADS) * ATTN_HEAD_DIM * HIDDEN * 2
    for b in blocks:
        assert b.extra_bytes == whole - shard
        # bs 4 x (1 + 1 draft token) x hidden x bf16.
        assert b.ar_bytes == 4 * 2 * HIDDEN * 2
        # Two head groups: one more TP-rank KV sub-layer, in the "attn" bucket.
        assert (b.kv_bucket, b.kv_layers_added) == ("attn", 1)
        assert b.kv_bytes_per_token == layer_kv and b.state_bytes == 0
    g = seen["grouping"]
    # Plain-TP counts: 2 attention + 1 MTP attention, 4 Mamba2.
    assert g.layers == {"attn": 3, "mamba": 4}
    assert g.kv_bytes_per_token == {"attn": layer_kv}
    # Rank Mamba2 state at the model dtype: conv (kernel - 1 + 1 draft token
    # rows of half the conv channels) + SSM of half the heads.
    conv = CONV * CONV_DIM // TP_SIZE
    ssm = HEADS // TP_SIZE * HEAD_DIM * STATE
    state = (conv + ssm) * 2
    assert g.state_bytes == {"mamba": state}
    # The budget's KV per token: 2 attention layers, and 4 Mamba2 states over
    # the 100 session tokens.
    assert seen["kv"] == 2 * layer_kv + -(-4 * state // 100)


def test_plan_skips_without_tp(monkeypatch, fake_tp_rank1, fresh_plan):
    assert _plan_inputs(monkeypatch, "M*M", tp=1) == {}
    assert _plan_inputs(monkeypatch, "--") == {}
    # Mamba2 alone is still offered.
    blocks = _plan_inputs(monkeypatch, "MMMM")["blocks"]
    assert {b.kind for b in blocks} == {"nemotronh_mamba"}
