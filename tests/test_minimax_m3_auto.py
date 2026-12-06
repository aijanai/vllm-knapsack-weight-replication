# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 under the online planner: all attention replicated, or none.

CPU-only: the switch under each plan mode, the KV and weight accounting, and the
auto decision with calibration, memory and ranks mocked.
"""

from types import SimpleNamespace

import pytest
import torch
import vllm.distributed as dist
import vllm.envs as envs
from vllm.model_executor.layers import tp_replication_planner as P

from vllm_knapsack_weight_replication.models import minimax_m3_auto as M

GiB = 2**30


def _cfg(layers: int = 60) -> SimpleNamespace:
    """MiniMax-M3.1-Flash's text config (64 heads, 4 KV heads, all sparse)."""
    return SimpleNamespace(
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        index_n_heads=4,
        index_head_dim=128,
        index_topk_blocks=16,
        index_block_size=128,
        num_hidden_layers=layers,
        layer_types=["minimax_m3_sparse"] * layers,
    )


def _vllm_config(tp: int = 4, cfg=None) -> SimpleNamespace:
    cfg = cfg or _cfg()
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=cfg,
            hf_config=cfg,
            dtype=torch.bfloat16,
            max_model_len=131072,
            model="/nonexistent",
            revision=None,
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto", block_size=64, resolved_gpu_memory_utilization=1.0
        ),
        attention_config=SimpleNamespace(resolve_indexer_kv_dtype=lambda d: d),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        speculative_config=None,
    )


@pytest.fixture
def plan_env(monkeypatch: pytest.MonkeyPatch):
    for name in ("VLLM_KNAPSACK_PLAN", M.SWITCH):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(M, "_auto_choice", False)
    return monkeypatch


def test_unset_plan_leaves_the_switch_alone(plan_env):
    assert not envs.VLLM_KNAPSACK_MINIMAX_M3_ATTN
    plan_env.setenv(M.SWITCH, "1")
    assert envs.VLLM_KNAPSACK_MINIMAX_M3_ATTN
    assert M.replicate_attention(True) and not M.replicate_attention(False)


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("none", False),
        ("minimax_m3_attn:all", True),
        ("minimax_m3_attn:0-59", True),
        ("*:0-1000000", True),  # the probe's "every layer"
        ("dsa_attn:0-77", False),  # another model's kind
    ],
)
def test_explicit_plans(plan_env, spec, expected):
    plan_env.setenv(M.SWITCH, "1")  # the plan wins over the switch
    plan_env.setenv("VLLM_KNAPSACK_PLAN", spec)
    assert envs.VLLM_KNAPSACK_MINIMAX_M3_ATTN is expected
    assert M.check_explicit(spec, 60) is expected


def test_explicit_subset_is_refused():
    with pytest.raises(ValueError, match="every attention layer or none"):
        M.check_explicit("minimax_m3_attn:0-29", 60)


def test_auto_reads_the_choice(plan_env):
    plan_env.setenv("VLLM_KNAPSACK_PLAN", "auto")
    plan_env.setenv(M.SWITCH, "1")
    assert not envs.VLLM_KNAPSACK_MINIMAX_M3_ATTN
    plan_env.setattr(M, "_auto_choice", True)
    assert envs.VLLM_KNAPSACK_MINIMAX_M3_ATTN


@pytest.mark.parametrize("tp, factor", [(2, 2), (4, 4), (8, 4)])
def test_replicated_kv_grows_with_the_kv_heads_per_rank(tp, factor):
    vc, cfg = _vllm_config(tp), _cfg()
    per_rank = M.kv_heads_per_rank(cfg.num_key_value_heads, tp)
    kv_tp = M.kv_bytes_per_token(vc, cfg, per_rank)
    kv_rep = M.kv_bytes_per_token(vc, cfg, cfg.num_key_value_heads)
    assert kv_tp == 2 * per_rank * 128 * 2  # K and V, bf16
    assert kv_rep == factor * kv_tp
    # The indexer keeps one key per token on every rank either way.
    assert M.indexer_bytes_per_token(vc, cfg) == 128 * 2


def test_extra_weights_from_checkpoint_headers(tmp_path):
    from safetensors.torch import save_file

    def t(n):
        return torch.zeros(n, dtype=torch.bfloat16)

    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": t(400),
            "model.layers.0.self_attn.o_proj.weight": t(400),
            "model.layers.0.self_attn.k_proj.weight": t(40),
            "model.layers.0.self_attn.index_q_proj.weight": t(40),
            "model.layers.0.self_attn.index_k_proj.weight": t(10),  # never sharded
            "model.layers.0.self_attn.q_norm.weight": t(8),
            "model.layers.1.self_attn.q_proj.weight": t(400),  # other PP stage
            "vision_tower.encoder.layers.0.self_attn.q_proj.weight": t(999),
        },
        str(tmp_path / "model.safetensors"),
    )
    vc = _vllm_config(4)
    vc.model_config.model = str(tmp_path)
    extra, source = M.extra_weight_bytes(vc, _cfg(), 4, range(0, 1))
    # q/o: 3/4 of them; k and index_q: 4 KV heads over 4 ranks, 3/4 too.
    assert source == "checkpoint"
    assert extra == int(2 * (800 + 80) * 3 / 4)


def test_decide():
    assert M.decide(fits=True, gain_s=1e-6)
    assert not M.decide(fits=True, gain_s=-1e-6)
    assert not M.decide(fits=True, gain_s=0.0)
    assert not M.decide(fits=False, gain_s=1.0)


@pytest.fixture
def auto(plan_env):
    """plan() on a fake TP=4 rank of a 100 GiB GPU, with a 40 GiB checkpoint."""
    mp = plan_env
    mp.setenv("VLLM_KNAPSACK_PLAN", "auto")
    for name, value in (
        ("VLLM_KNAPSACK_SESSIONS", "1"),
        ("VLLM_KNAPSACK_SESSION_TOKENS", "131072"),
        ("VLLM_KNAPSACK_ISL", "2048"),
        ("VLLM_KNAPSACK_OSL", "256"),
        ("VLLM_KNAPSACK_DECODE_BS", "1"),
    ):
        mp.setenv(name, value)
    mp.setattr(P, "_assumed", {})
    mp.setattr(dist, "get_tensor_model_parallel_world_size", lambda: 4)
    mp.setattr(
        dist, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1)
    )
    mp.setattr(P, "checkpoint_bytes", lambda vc, mtp_only=False: 160 * GiB)
    mp.setattr(torch.accelerator, "current_device_index", lambda: 0)
    mp.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(total_memory=100 * GiB),
    )
    mp.setattr(P, "agree", lambda cal: cal)
    mp.setattr(M, "_matmul_flops", lambda: 1e15)
    mp.setattr(M, "_agree_min", lambda *v: list(v))
    # 4 GiB of extra weights per rank (60 layers of replicated attention).
    mp.setattr(M, "extra_weight_bytes", lambda vc, cfg, tp, layers: (4 * GiB, "x"))

    def set_ar(us: float):
        mp.setattr(
            P,
            "calibrate",
            lambda sizes: P.Calibration(
                ar_s={s: us * 1e-6 for s in sizes}, hbm_bytes_per_s=8e12
            ),
        )

    return set_ar


def test_auto_replicates_all_when_it_fits_and_saves(auto):
    auto(200.0)  # slow links: dropping 60 all-reduces per step pays
    assert M.plan(_vllm_config(4))
    # The profile check now expects the replicated KV.
    kv = 131072 * (60 * (2048 + 256))
    assert P._assumed["kv_bytes"] == kv


def test_auto_none_when_the_gain_is_negative(auto):
    auto(1.0)  # NVLink-class all-reduce: replication only costs
    assert not M.plan(_vllm_config(4))


def test_auto_charges_the_replicated_kv(auto, monkeypatch):
    auto(200.0)
    # Four sessions: 100 - 40 weights - 22.5 KV - 4.4 activations = 33 GiB
    # left; the 4 GiB of weights fit, the KV growing 4x (+45 GiB) does not.
    monkeypatch.setenv("VLLM_KNAPSACK_SESSIONS", "4")
    assert not M.plan(_vllm_config(4))


def test_auto_none_with_expert_parallelism(auto):
    auto(200.0)
    vc = _vllm_config(4)
    vc.parallel_config.enable_expert_parallel = True
    assert not M.plan(vc)


@pytest.mark.parametrize(
    "mode, chosen", [("auto", True), ("auto", False), ("none", False)]
)
def test_model_build_decides_before_the_layers(plan_env, mode, chosen):
    from vllm.model_executor.layers import tp_replication

    plan_env.setenv("VLLM_KNAPSACK_PLAN", mode)
    plan_env.setattr(M, "plan", lambda vc: chosen)
    logged = []
    plan_env.setattr(
        tp_replication, "log_tp_replication", lambda *a, **k: logged.append(a[0])
    )
    seen = []

    def original(self, *, vllm_config, prefix=""):
        # The PR's constructor reads the switch while building the layers.
        seen.append(envs.VLLM_KNAPSACK_MINIMAX_M3_ATTN)
        self.layers, self.start_layer, self.end_layer = [], 0, 0

    M._decide_at_build(original)(
        SimpleNamespace(), vllm_config=_vllm_config(4), prefix="model"
    )
    assert seen == [chosen]
    assert logged == (["MiniMax-M3 attention"] if chosen else [])
