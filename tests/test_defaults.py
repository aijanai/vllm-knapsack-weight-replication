# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The default plan (0.6.0): the load follows the server, and its guards."""

from types import SimpleNamespace

import pytest

from vllm_knapsack_weight_replication import _defaults, _envs

planner = pytest.importorskip("vllm.model_executor.layers.tp_replication_planner")


@pytest.fixture
def server(monkeypatch):
    monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    for name in _envs.SWITCHES:
        monkeypatch.delenv(name, raising=False)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=128),
        model_config=SimpleNamespace(max_model_len=65536),
    )
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    return config


def test_load_follows_the_server(server):
    assert _envs.get("VLLM_KNAPSACK_DECODE_BS") == 128
    assert _envs.get("VLLM_KNAPSACK_SESSIONS") == 128
    assert _envs.get("VLLM_KNAPSACK_SESSION_TOKENS") == _envs.DEFAULT_SESSION_TOKENS


def test_short_context_caps_the_session(server):
    server.model_config.max_model_len = 1024
    assert _envs.get("VLLM_KNAPSACK_SESSION_TOKENS") == 1024


@pytest.mark.parametrize("name", ["VLLM_KNAPSACK_SESSIONS", "VLLM_KNAPSACK_BUDGET_GIB"])
def test_a_declared_load_wins(server, monkeypatch, name):
    monkeypatch.setenv(name, "3")
    assert _envs.get("VLLM_KNAPSACK_SESSIONS") == (3 if "SESSIONS" in name else 0)
    assert _envs.get("VLLM_KNAPSACK_SESSION_TOKENS") == 0
    assert _envs.get("VLLM_KNAPSACK_DECODE_BS") == 128


def test_a_declared_batch_wins(server, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", "4")
    assert _envs.get("VLLM_KNAPSACK_DECODE_BS") == 4


def test_explicit_auto_keeps_the_old_defaults(server, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    assert _envs.get("VLLM_KNAPSACK_DECODE_BS") == 1
    assert _envs.get("VLLM_KNAPSACK_SESSIONS") == 0


def test_no_config_keeps_the_old_defaults(server, monkeypatch):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    assert _envs.get("VLLM_KNAPSACK_DECODE_BS") == 1


def test_nvlink_group_is_not_planned(server, monkeypatch):
    monkeypatch.setattr(_defaults, "_nvlink_only", lambda: True)
    called = []
    wrapped = _defaults._plan_blocks(lambda *a, **k: called.append(1))
    assert wrapped([], server, 0) is None and called == []


def test_planning_error_leaves_plain_tp(server, monkeypatch):
    monkeypatch.setattr(_defaults, "_nvlink_only", lambda: False)

    def boom(*a, **k):
        raise RuntimeError("no local safetensors")

    assert _defaults._plan_blocks(boom)([], server, 0) is None


def test_explicit_plan_errors_still_raise(server, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")

    def boom(*a, **k):
        raise RuntimeError("no local safetensors")

    with pytest.raises(RuntimeError):
        _defaults._plan_blocks(boom)([], server, 0)
