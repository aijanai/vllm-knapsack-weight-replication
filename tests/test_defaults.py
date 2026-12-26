# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The default plan's guards on the planner (0.6.0)."""

from types import SimpleNamespace

import pytest

from vllm_knapsack_weight_replication import _defaults, _envs

planner = pytest.importorskip("vllm.model_executor.layers.tp_replication_planner")


@pytest.fixture
def by_default(monkeypatch):
    monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    for name in _envs.SWITCHES:
        monkeypatch.delenv(name, raising=False)
    _defaults.wrap_planner(planner)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=128),
        model_config=SimpleNamespace(max_model_len=65536),
    )
    monkeypatch.setattr(_defaults, "_config", config)
    return config


def _block():
    return planner.Block(kind="dsa_attn", layer_idx=0, extra_bytes=10**6, ar_bytes=8192)


def _cal():
    return planner.Calibration(ar_s={8192: 20e-6}, hbm_bytes_per_s=1e12)


def test_sessions_default_to_max_num_seqs(by_default):
    assert planner.envs.VLLM_KNAPSACK_SESSIONS == 128
    assert planner.envs.VLLM_KNAPSACK_SESSION_TOKENS == _defaults.DEFAULT_SESSION_TOKENS


def test_short_context_caps_the_session(by_default):
    by_default.model_config.max_model_len = 1024
    assert planner.envs.VLLM_KNAPSACK_SESSION_TOKENS == 1024


@pytest.mark.parametrize("name", ["VLLM_KNAPSACK_SESSIONS", "VLLM_KNAPSACK_BUDGET_GIB"])
def test_a_declared_load_wins(by_default, monkeypatch, name):
    monkeypatch.setenv(name, "3")
    assert planner.envs.VLLM_KNAPSACK_SESSIONS == (3 if "SESSIONS" in name else 0)


def test_explicit_auto_is_untouched(by_default, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    assert planner.envs.VLLM_KNAPSACK_SESSIONS == 0
    expected = 20e-6 - 1e6 / 1e12
    assert planner.block_gain_s(_block(), _cal()) == pytest.approx(expected)


def test_modeled_gain_is_scaled_down(by_default):
    full = 20e-6 - 1e6 / 1e12
    scaled = full - (1 - _defaults.MODELED_GAIN_SCALE) * 20e-6
    assert planner.block_gain_s(_block(), _cal()) == pytest.approx(scaled)


def test_measured_gain_is_kept(by_default):
    cal = _cal()
    cal.layer_gain_s = 5e-6
    assert planner.block_gain_s(_block(), cal) == pytest.approx(5e-6)


def test_nvlink_group_is_not_planned(by_default, monkeypatch):
    monkeypatch.setattr(_defaults, "_nvlink_only", lambda: True)
    called = []
    wrapped = _defaults._plan_blocks(lambda *a, **k: called.append(1))
    assert wrapped([_block()], by_default, 0) is None and called == []


def test_planning_error_leaves_plain_tp(by_default, monkeypatch):
    monkeypatch.setattr(_defaults, "_nvlink_only", lambda: False)

    def boom(*a, **k):
        raise RuntimeError("no local safetensors")

    assert _defaults._plan_blocks(boom)([_block()], by_default, 0) is None


def test_explicit_plan_errors_still_raise(by_default, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")

    def boom(*a, **k):
        raise RuntimeError("no local safetensors")

    with pytest.raises(RuntimeError):
        _defaults._plan_blocks(boom)([_block()], by_default, 0)
