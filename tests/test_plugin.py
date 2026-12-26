# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The plugin's own wiring: gating, stepping aside, and the Qwen3.5 MLP patch."""

import importlib
import sys

import pytest

from vllm_knapsack_weight_replication import _patching, plugin
from vllm_knapsack_weight_replication.models import qwen3_5

FLAGS = ("VLLM_TRITON_SYNC_AUTOTUNE_TP", "VLLM_DETERMINISTIC_SPARSE_TOPK", qwen3_5.FLAG)


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch):
    for flag in FLAGS:
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(plugin, "_applied", False)
    applied: list[str] = []

    def fake_import(name):
        return type("M", (), {"apply": staticmethod(lambda: applied.append(name))})

    monkeypatch.setattr(plugin, "_import", fake_import)
    return applied


def test_no_switch_no_patch(fresh):
    """VLLM_KNAPSACK_PLAN set but empty: the switches only, as before 0.6.0."""
    plugin.register()
    assert fresh == []
    assert not plugin._applied


@pytest.mark.parametrize("plan", ["none", "NONE "])
def test_plan_none_turns_the_plugin_off(fresh, monkeypatch, plan):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", plan)
    plugin.register()
    assert fresh == []
    assert not plugin._applied


def test_nothing_set_plans_by_default(fresh, monkeypatch):
    from vllm_knapsack_weight_replication import _envs

    monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    for name in _envs.SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(plugin, "_ships", lambda module: False)
    assert _envs.default_plan() and _envs.get("VLLM_KNAPSACK_PLAN") == "auto"
    plugin.register()
    assert "vllm_knapsack_weight_replication.models.planner" in fresh


def test_a_switch_keeps_the_pre_0_6_behaviour(fresh, monkeypatch):
    from vllm_knapsack_weight_replication import _envs

    monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    monkeypatch.setenv("VLLM_KNAPSACK_DSV41_MIXER", "1")
    assert not _envs.default_plan() and _envs.get("VLLM_KNAPSACK_PLAN") == ""


def test_default_plan_survives_an_unsupported_vllm(fresh, monkeypatch):
    """Nobody asked for replication: a base patch that does not fit stops the
    plugin with a warning instead of the server."""
    from vllm_knapsack_weight_replication import _envs

    monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    for name in _envs.SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(plugin, "_ships", lambda module: False)

    def fake_import(name):
        def apply():
            if name.endswith("topk_patch"):
                raise _patching.HookPointMissing("topk hook moved")
            fresh.append(name)

        return type("M", (), {"apply": staticmethod(apply)})

    monkeypatch.setattr(plugin, "_import", fake_import)
    plugin.register()
    assert fresh == ["vllm_knapsack_weight_replication.autotune_patch"]


def test_explicit_plan_still_fails_on_an_unsupported_vllm(fresh, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    monkeypatch.setattr(plugin, "_ships", lambda module: False)

    def fake_import(name):
        def apply():
            raise _patching.HookPointMissing("hook moved")

        return type("M", (), {"apply": staticmethod(apply)})

    monkeypatch.setattr(plugin, "_import", fake_import)
    with pytest.raises(_patching.HookPointMissing):
        plugin.register()


def test_replication_switch_brings_its_base(fresh, monkeypatch):
    monkeypatch.setenv(qwen3_5.FLAG, "1")
    monkeypatch.setattr(plugin, "_ships", lambda module: False)
    plugin.register()
    assert fresh == [
        "vllm_knapsack_weight_replication.autotune_patch",
        "vllm_knapsack_weight_replication.models.qwen3_5",
    ]


def test_steps_aside_when_vllm_ships_it(fresh, monkeypatch):
    monkeypatch.setenv("VLLM_TRITON_SYNC_AUTOTUNE_TP", "1")
    monkeypatch.setattr(plugin, "_ships", lambda module: True)
    plugin.register()
    assert fresh == []


def test_loaded_twice_applies_once(fresh, monkeypatch):
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "1")
    monkeypatch.setattr(plugin, "_ships", lambda module: False)
    plugin.register()
    plugin.register()
    assert fresh == ["vllm_knapsack_weight_replication.topk_patch"]


def test_wrappers_apply_once_each():
    class C:
        def f(self):
            return [0]

    def add(n):
        def make(original):
            return lambda self: original(self) + [n]

        make.__qualname__ = f"add{n}"
        return make

    one, two = add(1), add(2)
    for _ in range(2):
        _patching.wrap_method(C, "f", one)
        _patching.wrap_method(C, "f", two)
    assert C().f() == [0, 1, 2]


def test_missing_hook_point_fails_loudly():
    with pytest.raises(_patching.HookPointMissing, match="not supported"):
        _patching.require("vllm.v1.worker.gpu_worker", "Worker.no_such_method")


@pytest.mark.parametrize("module", qwen3_5._MODULES)
@pytest.mark.parametrize("on", [False, True])
def test_qwen3_5_mlp_is_whole_under_the_switch(monkeypatch, module, on):
    if on:
        monkeypatch.setenv(qwen3_5.FLAG, "1")
    else:
        monkeypatch.delenv(qwen3_5.FLAG, raising=False)
    mod = importlib.import_module(module)
    cls = mod.Qwen3NextMLP
    assert cls._vllm_knapsack_mlp
    seen = {}
    base = cls.__mro__[1]
    monkeypatch.setattr(base, "__init__", lambda self, *a, **kw: seen.update(kw))
    cls(hidden_size=8, intermediate_size=16, hidden_act="silu", prefix="m.mlp")
    assert seen.get("disable_tp", False) is on


def test_qwen3_5_patch_is_idempotent():
    mlp = {m: sys.modules[m].Qwen3NextMLP for m in qwen3_5._MODULES if m in sys.modules}
    qwen3_5.apply()
    for m, cls in mlp.items():
        assert sys.modules[m].Qwen3NextMLP is cls


def test_plan_layers_the_planner_on_the_dsa_pull_request(fresh, monkeypatch):
    monkeypatch.delenv("VLLM_KNAPSACK_DSA_ATTN", raising=False)
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    monkeypatch.setattr(plugin, "_ships", lambda module: False)
    plugin.register()
    assert fresh == [
        "vllm_knapsack_weight_replication.autotune_patch",
        "vllm_knapsack_weight_replication.topk_patch",
        "vllm_knapsack_weight_replication.models.qwen3_5",
        "vllm_knapsack_weight_replication.models.dsa",
        "vllm_knapsack_weight_replication.models.deepseek_v41",
        "vllm_knapsack_weight_replication.models.glm5next",
        "vllm_knapsack_weight_replication.models.nemotron_h",
        "vllm_knapsack_weight_replication.models.planner",
        "vllm_knapsack_weight_replication.models.dsa_auto",
        "vllm_knapsack_weight_replication.models.dsv41_auto",
        "vllm_knapsack_weight_replication.models.minimax_m3_auto",
        "vllm_knapsack_weight_replication.models.glm5next_auto",
        "vllm_knapsack_weight_replication.models.qwen35_auto",
        "vllm_knapsack_weight_replication.models.nemotronh_auto",
    ]


@pytest.mark.parametrize("plan", [None, "auto"])
def test_minimax_switch_under_a_plan_takes_the_split(fresh, monkeypatch, plan):
    """The switch alone keeps the pull request; with a plan, minimax_m3_auto (which
    carries the pull request too) replaces it."""
    if plan is None:
        monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    else:
        monkeypatch.setenv("VLLM_KNAPSACK_PLAN", plan)
    monkeypatch.setenv("VLLM_KNAPSACK_MINIMAX_M3_ATTN", "1")
    monkeypatch.setattr(plugin, "_ships", lambda module: False)
    plugin.register()
    pr = "vllm_knapsack_weight_replication.models.minimax_m3"
    auto = "vllm_knapsack_weight_replication.models.minimax_m3_auto"
    assert (pr in fresh, auto in fresh) == (plan is None, plan is not None)


def test_dsa_switch_alone_keeps_the_pull_request_version(fresh, monkeypatch):
    monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    monkeypatch.setenv("VLLM_KNAPSACK_DSA_ATTN", "1")
    monkeypatch.setattr(plugin, "_ships", lambda module: False)
    plugin.register()
    assert "vllm_knapsack_weight_replication.models.dsa_auto" not in fresh
    assert fresh[-1] == "vllm_knapsack_weight_replication.models.dsa"


def test_deterministic_prefill_stays_off_deep_select(monkeypatch):
    """vLLM 94e09ea83c ranks prefill BF16 logits with DeepSelect outside
    forward_prefill: under the flag, prefill takes the exact FP32 top-k."""
    import torch
    import vllm.envs as envs
    from vllm.model_executor.layers import indexer_topk

    if not hasattr(indexer_topk.SparseIndexerTopk, "prefill_takes_bf16_logits"):
        pytest.skip("no prefill DeepSelect path in this vLLM")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_DETERMINISTIC_SPARSE_TOPK", False, raising=False)
    monkeypatch.setattr(indexer_topk, "is_deep_select_supported", lambda *a: True)
    topk = indexer_topk.SparseIndexerTopk("deep_select")
    topk._prefill_deep_select = True
    logits = torch.zeros(4, 256, dtype=torch.bfloat16)
    assert topk.prefill_takes_bf16_logits(logits, 64, dcp_world_size=1)
    monkeypatch.setattr(envs, "VLLM_DETERMINISTIC_SPARSE_TOPK", True, raising=False)
    assert not topk.prefill_takes_bf16_logits(logits, 64, dcp_world_size=1)


@pytest.mark.parametrize(
    "plan, counts, installs",
    [("", None, True), ("auto", {}, False), ("auto", {"dsa_attn": 3}, True)],
)
def test_synced_autotune_waits_for_a_plan_that_replicates(
    monkeypatch, plan, counts, installs
):
    """Under a plan the switch is applied after the model build, and only when
    the plan replicated a block: an empty plan keeps plain TP's autotune."""
    from types import SimpleNamespace

    from vllm_knapsack_weight_replication import autotune_patch, tp_synced_autotune

    monkeypatch.setenv("VLLM_TRITON_SYNC_AUTOTUNE_TP", "1")
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", plan)
    calls: list[int] = []
    monkeypatch.setattr(tp_synced_autotune, "install", lambda: calls.append(1))
    planner = SimpleNamespace(replicated_counts=lambda: counts)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.tp_replication_planner", planner
    )
    autotune_patch.apply()
    if plan:
        assert calls == []
        autotune_patch.after_plan()
    assert bool(calls) == installs
