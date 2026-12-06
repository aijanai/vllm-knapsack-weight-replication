# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 replicated attention (VLLM_KNAPSACK_MINIMAX_M3_ATTN, or the
VLLM_KNAPSACK_PLAN kind "minimax_attn"): head-group layout, planner blocks, plan
parsing, sub-layer names and the per-group weight loading. CPU-only.
"""

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers import tp_replication_planner as P
from vllm.model_executor.layers.tp_replication import group_prefixes
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.minimax_m3.common.replicate import (
    KIND,
    AttentionSplit,
    attention_blocks,
    qkv_head_rows,
    replication_requested,
    unsupported_layout,
)
from vllm.utils.network_utils import get_open_port

HD = 128


# (q, kv, tp) -> (groups, q heads per group, rank q heads, q_parts, rank kv, mult)
SPLITS = {
    (64, 4, 2): (2, 32, 32, 1, 2, 2.0),
    (64, 4, 4): (4, 16, 16, 1, 1, 4.0),
    (64, 4, 8): (4, 16, 8, 2, 1, 4.0),
    (64, 8, 2): (2, 32, 32, 1, 4, 2.0),
    (64, 8, 4): (4, 16, 16, 1, 2, 4.0),
    (64, 8, 8): (8, 8, 8, 1, 1, 8.0),
}


@pytest.mark.parametrize("shape, expected", SPLITS.items())
def test_attention_split(shape, expected):
    s = AttentionSplit(*shape)
    got = (
        s.groups,
        s.heads.q_heads,
        s.rank_q_heads,
        s.q_parts,
        s.rank_kv_heads,
        s.heads.kv_mult,
    )
    assert got == expected
    # Every group's KV spec is a TP rank's.
    assert s.heads.kv_heads == s.rank_kv_heads
    # The kernel calls tile the full q projection in head order.
    cols = [s.q_part_slice(g, p, HD) for g in range(s.groups) for p in range(s.q_parts)]
    assert cols[0].start == 0 and cols[-1].stop == shape[0] * HD
    assert all(a.stop == b.start for a, b in zip(cols, cols[1:]))
    # A group's calls are its q heads.
    for g in range(s.groups):
        q = s.heads.q_slice(g, HD)
        assert (cols[g * s.q_parts].start, cols[(g + 1) * s.q_parts - 1].stop) == (
            q.start,
            q.stop,
        )


def test_attention_split_rejects_bad_layouts():
    with pytest.raises(ValueError):
        AttentionSplit(64, 4, 3)
    with pytest.raises(ValueError):
        AttentionSplit(64, 4, 6)


@pytest.mark.parametrize("shape", SPLITS)
def test_qkv_head_rows(shape):
    q, kv, tp = shape
    s = AttentionSplit(*shape)
    rkv = s.rank_kv_heads
    assert qkv_head_rows(s, False, False) == q // tp + 2 * rkv
    assert qkv_head_rows(s, True, False) == q // tp + 3 * rkv + 1
    assert qkv_head_rows(s, False, True) == q + 2 * kv
    # Sparse, split: one [q_g | k | v | index_q | index_k] projection per group.
    g = s.groups
    assert qkv_head_rows(s, True, True) == g * (q // g + 3 * (kv // g) + 1)


@pytest.mark.parametrize("shape", SPLITS)
def test_attention_blocks(shape):
    q, kv, tp = shape
    s = AttentionSplit(*shape)
    row, o_rank, main, ar = 1000.0, 5000, 512, 6144 * 2
    blocks = attention_blocks(range(1, 5), {1, 2, 3}, s, row, o_rank, main, ar)
    assert [(b.kind, b.layer_idx) for b in blocks] == [(KIND, i) for i in range(1, 5)]
    rkv = s.rank_kv_heads
    sparse_rows = (q + 3 * kv + s.groups) - (q // tp + 3 * rkv + 1)
    dense_rows = (q + 2 * kv) - (q // tp + 2 * rkv)
    o_extra = o_rank * (tp - 1)
    assert [b.extra_bytes for b in blocks] == [sparse_rows * 1000 + o_extra] * 3 + [
        dense_rows * 1000 + o_extra
    ]
    # Extra KV: (kv_mult - 1) x a rank's main K/V; the index keys do not grow.
    assert {b.kv_bytes_per_token for b in blocks} == {
        round((s.heads.kv_mult - 1) * main)
    }
    assert {b.ar_bytes for b in blocks} == {ar}
    assert {(b.kv_bucket, b.kv_layers_added, b.state_bytes) for b in blocks} == {
        ("", 0, 0)
    }


def test_attention_blocks_minimax_m3_tp4():
    # MiniMax-M3.1-Flash at TP4, MXFP8 rows (6144 B weight + 192 B scales per
    # output row), bf16 o_proj shard of 16 heads: KV x4 per rank.
    s = AttentionSplit(64, 4, 4)
    row = 128 * (6144 + 6144 // 32)
    o_rank = 6144 * 16 * 128 * 2
    (b,) = attention_blocks(range(7, 8), {7}, s, row, o_rank, 4 * 128 * 2, 98304)
    assert b.extra_bytes == 60 * row + 3 * o_rank
    assert b.kv_bytes_per_token == 3 * 1024


@pytest.fixture
def plan_env(monkeypatch):
    monkeypatch.setattr(P, "_plan", {})
    monkeypatch.setattr(P, "_budget_used", 0)
    monkeypatch.setattr(P, "_replicated", set())

    def set_plan(value: str, legacy: bool = False):
        monkeypatch.setenv("VLLM_KNAPSACK_PLAN", value)
        monkeypatch.setattr(envs, "VLLM_KNAPSACK_MINIMAX_M3_ATTN", legacy)
        P._plan.clear()

    return set_plan


def test_plan_parsing(plan_env):
    plan_env("minimax_attn:0-9")
    assert replication_requested()
    assert [i for i in range(60) if P.should_replicate(KIND, i, False)] == list(
        range(10)
    )
    plan_env("minimax_attn:3,40-41")
    assert [i for i in range(60) if P.should_replicate(KIND, i, False)] == [3, 40, 41]


def test_plan_modes(plan_env):
    # No plan: the model's switch, every layer.
    plan_env("", legacy=True)
    assert replication_requested()
    assert all(P.should_replicate(KIND, i, True) for i in range(60))
    plan_env("", legacy=False)
    assert not replication_requested()
    # Another kind's plan replicates nothing here, even with the switch on.
    plan_env("dsa_attn:0-3", legacy=True)
    assert not replication_requested()
    assert not P.should_replicate(KIND, 1, True)
    plan_env("*:0-1")
    assert replication_requested()
    assert P.should_replicate(KIND, 1, False)
    # auto: decided by plan_blocks; nothing before it ran.
    plan_env("auto")
    assert replication_requested()
    assert not P.should_replicate(KIND, 1, False)


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.17.self_attn.attn",
        "language_model.model.layers.17.self_attn.attn",
    ],
)
@pytest.mark.parametrize("groups", [2, 4, 8])
def test_sub_layer_names(prefix, groups):
    names = group_prefixes(prefix, groups)
    assert names == [f"{prefix}.g{i}" for i in range(groups)]
    assert {extract_layer_index(n) for n in names} == {17}
    assert len(set(names)) == groups


def _layout(ep=False, dcp=1, pcp=1):
    return SimpleNamespace(
        enable_expert_parallel=ep,
        decode_context_parallel_size=dcp,
        prefill_context_parallel_size=pcp,
    )


@pytest.mark.parametrize(
    "layout, expected",
    [
        (_layout(), None),
        (_layout(ep=True), "expert parallelism"),
        (_layout(dcp=2), "decode/prefill context parallelism"),
        (_layout(pcp=2), "decode/prefill context parallelism"),
        (
            _layout(ep=True, dcp=2),
            "expert parallelism, decode/prefill context parallelism",
        ),
    ],
)
def test_unsupported_layout(layout, expected):
    assert unsupported_layout(layout) == expected


@pytest.fixture
def dist_init():
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            local_rank=0,
            backend="gloo",
        )
        initialize_model_parallel(1, 1)
        yield
    cleanup_dist_env_and_memory()


@pytest.mark.parametrize("shape", [(64, 4, 2), (64, 4, 4), (64, 4, 8), (64, 8, 4)])
def test_head_group_projections_load_tp_rank_shards(dist_init, shape):
    """Each group's projection, fed the whole checkpoint, holds what plain TP
    rank i of `groups` holds: [q_g | k_g | v_g | index_q_g | index_k]."""
    from vllm.model_executor.layers.linear import (
        MinimaxM3QKVParallelLinearWithIndexer,
    )
    from vllm.models.minimax_m3.common.replicate import HeadGroups

    q, kv, tp = shape
    hidden, hd = 32, 4
    s = AttentionSplit(q, kv, tp)
    g = s.groups

    def proj(**shard):
        return MinimaxM3QKVParallelLinearWithIndexer(
            hidden, hd, q, kv, kv, hd, bias=False, prefix="qkv_proj", **shard
        )

    groups = HeadGroups([proj(tp_rank=i, tp_size=g) for i in range(g)])
    torch.manual_seed(0)
    ckpt = {
        "q": torch.randn(q * hd, hidden),
        "k": torch.randn(kv * hd, hidden),
        "v": torch.randn(kv * hd, hidden),
        "index_q": torch.randn(kv * hd, hidden),
        "index_k": torch.randn(hd, hidden),
    }

    def weights():
        for shard_id, w in ckpt.items():
            w = w.clone()
            w.shard_id = shard_id
            yield "weight", w

    loaded = groups.load_weights(weights())
    assert loaded == {f"g{i}.weight" for i in range(g)}
    x = torch.randn(3, hidden)
    full = {k: x @ w.t() for k, w in ckpt.items()}
    for i, p in enumerate(groups.groups):
        # Rows: a TP rank's KV heads and index heads, the group's q heads.
        assert p.output_size_per_partition == hd * (
            s.heads.q_heads + 3 * s.heads.kv_heads + 1
        )
        out, _ = p(x)
        kv_cols = s.heads.kv_slice(i, hd)
        expected = torch.cat(
            [
                full["q"][:, s.heads.q_slice(i, hd)],
                full["k"][:, kv_cols],
                full["v"][:, kv_cols],
                full["index_q"][:, kv_cols],
                full["index_k"],
            ],
            dim=-1,
        )
        torch.testing.assert_close(out, expected)


def _gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, hd: int) -> torch.Tensor:
    """Reference attention over [T, heads * hd] views, kv heads shared in order."""
    t = q.shape[0]
    q, k, v = (x.view(t, -1, hd).transpose(0, 1) for x in (q, k, v))
    k = k.repeat_interleave(q.shape[0] // k.shape[0], dim=0)
    v = v.repeat_interleave(q.shape[0] // v.shape[0], dim=0)
    out = torch.softmax(q @ k.transpose(1, 2) / hd**0.5, dim=-1) @ v
    return out.transpose(0, 1).reshape(t, -1)


@pytest.mark.parametrize("shape", SPLITS)
def test_dense_split_attention_matches_whole_layer(shape):
    """Per-group calls on column views of the whole q/k/v, concatenated in head
    order, are the whole layer's attention (TP-rank heads per call)."""
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3Attention

    q_heads, kv_heads, _ = shape
    hd, t = 8, 5
    s = AttentionSplit(*shape)
    calls = []

    def attn(q, k, v):
        calls.append((q.shape[-1] // hd, k.shape[-1] // hd))
        return _gqa(q, k, v, hd)

    layer = SimpleNamespace(
        split=s, head_dim=hd, attn=SimpleNamespace(groups=[attn] * s.groups)
    )
    torch.manual_seed(0)
    qkv = torch.randn(t, (q_heads + 2 * kv_heads) * hd)
    out = MiniMaxM3Attention._split_attention(layer, qkv)
    q, k, v = qkv.split([q_heads * hd, kv_heads * hd, kv_heads * hd], dim=-1)
    torch.testing.assert_close(out, _gqa(q, k, v, hd))
    assert calls == [(s.rank_q_heads, s.rank_kv_heads)] * (s.groups * s.q_parts)


@pytest.mark.parametrize("shape", SPLITS)
def test_sparse_split_attention_order_and_layout(shape):
    """The eager break runs indexer g_i, then g_i's attends, and the packed
    output reads back as the whole layer's heads in order."""
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3SparseAttention

    q_heads, kv_heads, _ = shape
    hd, t = 8, 5
    s = AttentionSplit(*shape)
    parts, n = s.q_parts, s.rank_q_heads * hd
    torch.manual_seed(0)
    q = torch.randn(t, q_heads * hd)
    k = torch.randn(t, kv_heads * hd)
    v = torch.randn(t, kv_heads * hd)
    log = []
    groups = [
        SimpleNamespace(
            i=i, kv_cache=(k[:, s.heads.kv_slice(i, hd)], v[:, s.heads.kv_slice(i, hd)])
        )
        for i in range(s.groups)
    ]

    def forward(group, query, kv_cache, output):
        log.append(("attn", group.i))
        k_cache, v_cache = kv_cache
        output.copy_(_gqa(query, k_cache, v_cache, hd))

    layer = SimpleNamespace(
        split=s,
        kv_groups=groups,
        indexer=lambda iq: log.append(("index", int(iq[0, 0]))),
        impl=SimpleNamespace(forward=forward),
    )
    # Packed as _forward_split does: one [T, rank heads] slab per call.
    query = torch.empty(s.groups * parts, t, n)
    for i in range(s.groups):
        group_q = q[:, s.heads.q_slice(i, hd)]
        query[i * parts : (i + 1) * parts].copy_(
            group_q.reshape(t, parts, n).transpose(0, 1)
        )
    index_query = torch.arange(s.groups).float().view(-1, 1, 1).expand(-1, t, 4)
    output = torch.empty_like(query)
    MiniMaxM3SparseAttention._run_split_attention(layer, query, index_query, output)
    assert log == [
        e for i in range(s.groups) for e in [("index", i)] + [("attn", i)] * parts
    ]
    torch.testing.assert_close(output.transpose(0, 1).reshape(t, -1), _gqa(q, k, v, hd))


def test_checkpoint_bytes_reads_the_text_config_layers(tmp_path):
    """MiniMax-M3 is a VL checkpoint: num_hidden_layers is in its text config
    only, and layers past it (MTP) are left out of the weights."""
    from safetensors.torch import save_file

    save_file(
        {
            "language_model.model.layers.0.w": torch.zeros(4, dtype=torch.uint8),
            "language_model.model.layers.1.w": torch.zeros(8, dtype=torch.uint8),
            "language_model.model.layers.2.w": torch.zeros(16, dtype=torch.uint8),
            "lm_head.weight": torch.zeros(32, dtype=torch.uint8),
        },
        str(tmp_path / "model.safetensors"),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(tmp_path),
            revision=None,
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(num_hidden_layers=2),
        ),
        speculative_config=None,
    )
    assert P.checkpoint_bytes(config) == 4 + 8 + 32
    assert P.checkpoint_bytes(config, mtp_only=True) == 16
