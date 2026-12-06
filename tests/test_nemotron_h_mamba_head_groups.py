# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron-H Mamba2 mixers split into TP-rank head groups (VLLM_KNAPSACK_PLAN).

On CPU, with fake TP ranks: the shard-major rows each group loads equal what
MambaMixer2's own TP loaders give that rank (including n_groups = 1 < TP, where
every rank repeats the one B/C group); the split mixer's names, state shapes
and weights; and the planner blocks Nemotron-H offers for Mamba2.
"""

from types import SimpleNamespace

import pytest
import torch
from transformers import NemotronHConfig
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers import tp_replication_planner as P
from vllm.model_executor.layers.mamba import mamba_mixer2
from vllm.model_executor.layers.mamba.mamba_mixer2_groups import (
    MambaMixer2Group,
    mamba2_group_rows,
)
from vllm.model_executor.layers.tp_replication import (
    inverse_permutation,
    shard_major_index,
    shard_major_permutation,
)
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.models import nemotron_h

HIDDEN, HEADS, HEAD_DIM, STATE, CONV = 16, 8, 4, 8, 4
INTER = HEADS * HEAD_DIM
PLAN, ENV = "VLLM_KNAPSACK_PLAN", "VLLM_KNAPSACK_NEMOTRON_H_MIXER"


def _fake_tp(monkeypatch, size: int, rank: int) -> None:
    def _forbidden_all_reduce(*args, **kwargs):
        raise AssertionError("tensor-parallel all-reduce in a replicated mixer")

    for module in (linear, parameter, mamba_mixer2, weight_utils):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: size
        )
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(
        nemotron_h, "get_tensor_model_parallel_world_size", lambda: size
    )
    monkeypatch.setattr(
        linear, "tensor_model_parallel_all_reduce", _forbidden_all_reduce
    )


@pytest.fixture
def fresh_plan(monkeypatch):
    monkeypatch.setattr(P, "_plan", {})
    monkeypatch.setattr(P, "_budget_used", 0)
    monkeypatch.setattr(P, "_assumed", {})


def _mixer(n_groups: int, prefix: str, **kwargs) -> mamba_mixer2.MambaMixer2:
    return mamba_mixer2.MambaMixer2(
        hidden_size=HIDDEN, ssm_state_size=STATE, conv_kernel_size=CONV,
        intermediate_size=INTER, use_conv_bias=True, use_bias=False,
        n_groups=n_groups, num_heads=HEADS, head_dim=HEAD_DIM, prefix=prefix,
        **kwargs,
    )  # fmt: skip


def _checkpoint(n_groups: int) -> dict[str, torch.Tensor]:
    conv_dim = INTER + 2 * n_groups * STATE
    g = torch.Generator().manual_seed(n_groups)
    return {
        "in_proj.weight": torch.randn(INTER + conv_dim + HEADS, HIDDEN, generator=g),
        "conv1d.weight": torch.randn(conv_dim, 1, CONV, generator=g),
        "conv1d.bias": torch.randn(conv_dim, generator=g),
        "A": torch.randn(HEADS, generator=g),
        "D": torch.randn(HEADS, generator=g),
        "dt_bias": torch.randn(HEADS, generator=g),
        "norm.weight": torch.randn(INTER, generator=g),
        "out_proj.weight": torch.randn(HIDDEN, INTER, generator=g),
    }


def _load(mixer, ckpt) -> None:
    params = dict(mixer.named_parameters())
    for name, w in ckpt.items():
        p = params[name]
        getattr(p, "weight_loader", weight_utils.default_weight_loader)(p, w)


def test_shard_major_index():
    sections = [8, 4, 4, 2]
    perm = shard_major_permutation(sections, 2)
    assert perm.tolist() == [0, 1, 2, 3, 8, 9, 12, 13, 16,
                             4, 5, 6, 7, 10, 11, 14, 15, 17]  # fmt: skip
    x = torch.randn(sum(sections), 3)
    torch.testing.assert_close(x[perm][inverse_permutation(perm)], x)
    assert sorted(perm.tolist()) == list(range(sum(sections)))
    # A whole part is repeated in every group (B/C at n_groups = 1 < TP).
    idx = shard_major_index([4, 2, 2], 2, whole=(1, 2))
    assert idx.tolist() == [0, 1, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        shard_major_index([4, 3], 2)


@pytest.mark.parametrize(
    "tp,n_groups", [(2, 2), (2, 4), (4, 4), (4, 8), (2, 1), (4, 1), (8, 1)]
)
def test_group_rows_equal_tp_loader_shards(
    monkeypatch, default_vllm_config, tp, n_groups
):
    """Group r's rows of the split mixer equal rank r's shard as loaded by the
    TP mixer, for in_proj, conv1d and the per-head parameters."""
    ckpt = _checkpoint(n_groups)
    _fake_tp(monkeypatch, tp, 0)
    split = _mixer(n_groups, f"split{tp}_{n_groups}", head_groups=tp)
    _load(split, ckpt)
    rows_in = split.in_proj.weight.shape[0] // tp
    rows_conv = split.conv1d.weight.shape[0] // tp
    for rank in range(tp):
        _fake_tp(monkeypatch, tp, rank)
        shard = _mixer(n_groups, f"tp{tp}_{n_groups}_{rank}")
        _load(shard, ckpt)
        assert shard.in_proj.weight.shape[0] == rows_in
        group = split.groups[rank]
        sl = slice(rank * rows_in, (rank + 1) * rows_in)
        torch.testing.assert_close(split.in_proj.weight[sl], shard.in_proj.weight)
        torch.testing.assert_close(group.conv_weights, shard.conv_weights)
        torch.testing.assert_close(group.conv1d.bias, shard.conv1d.bias)
        assert group.conv_weights.shape[0] == rows_conv
        for name in ("A", "D", "dt_bias"):
            torch.testing.assert_close(getattr(group, name), getattr(shard, name))
        # The group runs as rank `rank`: same split sizes and state.
        assert group.get_state_shape() == shard.get_state_shape()
        assert (group.tped_conv_size, group.tped_dt_size) == (
            shard.tped_conv_size,
            shard.tped_dt_size,
        )
        assert group.n_groups // group.tp_size == shard.n_groups // shard.tp_size
        # Gated norm: the whole weight, in head order.
        torch.testing.assert_close(
            split.norm.weight[rank * INTER // tp : (rank + 1) * INTER // tp],
            shard.norm.weight,
        )
    torch.testing.assert_close(split.out_proj.weight, ckpt["out_proj.weight"])


def test_rows_negative_control(monkeypatch, default_vllm_config):
    # Plain checkpoint order is not what rank 1 loads.
    _fake_tp(monkeypatch, 2, 1)
    ckpt = _checkpoint(2)
    shard = _mixer(2, "neg_tp")
    _load(shard, ckpt)
    rows = shard.in_proj.weight.shape[0]
    assert not torch.equal(ckpt["in_proj.weight"][rows:], shard.in_proj.weight)
    index = mamba2_group_rows(INTER, 2, STATE, HEADS, 2)
    torch.testing.assert_close(
        ckpt["in_proj.weight"][index][rows:], shard.in_proj.weight
    )


def test_split_mixer_names_and_state(monkeypatch, default_vllm_config):
    from vllm.config import get_current_vllm_config

    _fake_tp(monkeypatch, 2, 1)
    mixer = _mixer(2, "model.layers.3.mixer", head_groups=2)
    ctx = get_current_vllm_config().compilation_config.static_forward_context
    names = ["model.layers.3.mixer.g0", "model.layers.3.mixer.g1"]
    assert list(mixer.group_prefixes) == names
    assert "model.layers.3.mixer" not in ctx
    assert all(isinstance(ctx[n], MambaMixer2Group) for n in names)
    # Not submodules: no duplicate parameters, no checkpoint names.
    assert not any("g0" in n for n, _ in mixer.named_parameters())
    sharded = _mixer(2, "plain.mixer")
    for g in mixer.groups:
        assert g.get_state_shape() == sharded.get_state_shape()
        assert (g.model_config, g.cache_config) == (
            mixer.model_config,
            mixer.cache_config,
        )
        assert not g.is_kv_cache_tp_replicated
    # Whole projections, no all-reduce after out_proj.
    x = torch.randn(3, INTER)
    mixer.out_proj.weight.data.normal_()
    torch.testing.assert_close(mixer.out_proj(x)[0], x @ mixer.out_proj.weight.T)


def test_config_state_shape_under_a_plan(monkeypatch):
    config = NemotronHConfig(
        hidden_size=HIDDEN, mamba_num_heads=HEADS, mamba_head_dim=HEAD_DIM,
        n_groups=2, ssm_state_size=STATE, conv_kernel=CONV,
    )  # fmt: skip
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        cache_config=SimpleNamespace(use_replayssm=False),
        model_config=SimpleNamespace(hf_config=config),
        num_speculative_tokens=0,
    )
    shape = nemotron_h.NemotronHForCausalLM.get_mamba_state_shape_from_config
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv(PLAN, "")
    full = shape(vllm_config)
    assert full[1][0] == HEADS
    # Under a plan, even with the switch: a TP rank's state per sub-layer.
    monkeypatch.setenv(PLAN, "auto")
    assert shape(vllm_config)[1][0] == HEADS // 2


def _plan_mamba_blocks(monkeypatch, tp: int, n_groups: int):
    names = {"M": "mamba", "*": "attention", "-": "mlp"}
    config = NemotronHConfig(
        vocab_size=32, hidden_size=HIDDEN, mamba_num_heads=HEADS,
        mamba_head_dim=HEAD_DIM, n_groups=n_groups, ssm_state_size=STATE,
        conv_kernel=CONV, num_attention_heads=4, num_key_value_heads=2,
        head_dim=4, layers_block_type=[names[c] for c in "M-M*M"],
    )  # fmt: skip
    seen: dict = {}

    def plan_blocks(blocks, vllm_config, kv, layer_kv=0, grouping=None):
        seen.update(blocks=blocks, kv=kv, grouping=grouping)

    monkeypatch.setattr(P, "plan_blocks", plan_blocks)
    monkeypatch.setattr(
        nemotron_h,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", "4")
    monkeypatch.setenv("VLLM_KNAPSACK_SESSION_TOKENS", "100")
    monkeypatch.setenv(PLAN, "auto")
    vllm_config = SimpleNamespace(
        speculative_config=None,
        quant_config=None,
        cache_config=SimpleNamespace(
            cache_dtype="auto", use_replayssm=False,
            mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto",
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=1000, hf_config=config
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        num_speculative_tokens=0,
    )  # fmt: skip
    torch.set_default_dtype(torch.bfloat16)
    try:
        nemotron_h._plan_nemotronh_replication(vllm_config, config, "model")
    finally:
        torch.set_default_dtype(torch.float32)
    return seen


@pytest.mark.parametrize("tp,n_groups", [(2, 2), (4, 4), (4, 1)])
def test_plan_offers_mamba_blocks(monkeypatch, fresh_plan, tp, n_groups):
    _fake_tp(monkeypatch, tp, 1)
    seen = _plan_mamba_blocks(monkeypatch, tp, n_groups)
    mamba = [b for b in seen["blocks"] if b.kind == "nemotronh_mamba"]
    assert [b.layer_idx for b in mamba] == [0, 2, 4]
    ext = n_groups + (tp - n_groups if n_groups % tp else 0)  # B/C groups per TP
    conv_dim = INTER + 2 * ext * STATE
    # TP-rank state at bf16: conv (kernel - 1 rows) + SSM of HEADS/tp heads.
    state = ((CONV - 1) * conv_dim // tp + HEADS // tp * HEAD_DIM * STATE) * 2
    in_rows = INTER + conv_dim + HEADS  # all groups' rows, B/C repeated
    whole = (in_rows * HIDDEN + INTER * HIDDEN) * 2
    small = (conv_dim * (CONV + 1) + INTER) * 2 + 3 * HEADS * 4
    extra = (whole + small) * (tp - 1) // tp
    for b in mamba:
        assert b.state_bytes == (tp - 1) * state and b.kv_bytes_per_token == 0
        assert (b.kv_bucket, b.kv_layers_added) == ("mamba", tp - 1)
        assert b.ar_bytes == 4 * HIDDEN * 2
        assert abs(b.extra_bytes - extra) <= 8
    assert seen["grouping"].layers == {"attn": 1, "mamba": 3}
    assert seen["grouping"].state_bytes == {"mamba": state}


def test_planner_state_term_empties_plan_at_long_context(monkeypatch):
    """The state read per decode step and the max_num_seqs states held both
    count; a large state cost leaves the Mamba2 block out."""
    block = P.Block("nemotronh_mamba", 0, 1 << 20, 4096, state_bytes=8 << 20,
                    kv_bucket="mamba", kv_layers_added=1)  # fmt: skip
    cal = P.Calibration(ar_s={4096: 20e-6}, hbm_bytes_per_s=1e12, state_seqs=4)
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", "1")
    assert P.block_bytes(block, cal) == (1 << 20) + 4 * (8 << 20)
    gain_bs1 = P.block_gain_s(block, cal)
    assert gain_bs1 == pytest.approx(20e-6 - (1 << 20) / 1e12 - (8 << 20) / 1e12)
    chosen, _, _ = P.solve([block], cal, 1 << 30)
    assert chosen == {("nemotronh_mamba", 0)}
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", "4")
    assert P.block_gain_s(block, cal) < 0
    assert P.solve([block], cal, 1 << 30)[0] == frozenset()
