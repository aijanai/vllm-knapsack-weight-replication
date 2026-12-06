# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Under VLLM_KNAPSACK_PLAN, a model patch that does not fit vLLM is fatal only
when the process serves that model; the per-model switches stay strict."""

import copy
import importlib
import sys

import pytest

from vllm_knapsack_weight_replication import _served, _transplant, plugin
from vllm_knapsack_weight_replication._patching import HookPointMissing
from vllm_knapsack_weight_replication.upstream.glm5next import manifest as glm

GLM = ("vllm.models.glm5next",)
QWEN = "vllm.models.qwen3_5"
KDA = "vllm.models.glm5next.common.kda"


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(_served, "_served", set())
    monkeypatch.setattr(_served, "_failed", [])
    monkeypatch.setattr(_served, "_manifests", [])
    yield
    for name in ("fake_model_pkg", "fake_model_pkg.mixer"):
        sys.modules.pop(name, None)
        _transplant._finder.after.pop(name, None)


def _moved_glm_entry() -> dict:
    """The GLM-5.x-Next kda entry as if vLLM had moved: its base hash no longer fits."""
    entry = copy.deepcopy(next(e for e in glm.ENTRIES if e["module"] == KDA))
    entry["symbols"]["Glm5NextLinearAttention.__init__"] = "0" * 16
    return entry


def _apply_moved_glm(lenient_packages):
    entry = _moved_glm_entry()
    importlib.import_module(KDA)
    init = sys.modules[KDA].Glm5NextLinearAttention.__init__
    with _served.lenient(lenient_packages):
        _transplant.after_import(
            KDA, lambda mod: _transplant.transplant(mod, entry, "TEST_GLM")
        )
    assert sys.modules[KDA].Glm5NextLinearAttention.__init__ is init
    _transplant._finder.after[KDA].pop()


def test_qwen_is_served_when_the_glm_base_moved(caplog):
    _apply_moved_glm(GLM)
    _served.record(f"{QWEN}.nvidia.model")
    _served.record(QWEN)


def test_glm_is_refused_when_its_base_moved():
    _apply_moved_glm(GLM)
    with pytest.raises(HookPointMissing, match="Glm5NextLinearAttention.__init__"):
        _served.record("vllm.models.glm5next")


def test_glm_switch_stays_strict():
    with pytest.raises(HookPointMissing, match="differs from the pull request base"):
        _apply_moved_glm(None)


def _fake_model(tmp_path, monkeypatch, base_hash: str) -> tuple:
    pkg = tmp_path / "fake_model_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mixer.py").write_text("def f():\n    return 'installed'\n")
    pr = tmp_path / "pr_mixer.py"
    pr.write_text("def f():\n    return 'pr'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = {
        "module": "fake_model_pkg.mixer",
        "file": str(pr),
        "symbols": {"f": base_hash},
    }
    manifest = type(sys)("fake_manifest")
    manifest.ENTRIES = [entry]
    return manifest, ("fake_model_pkg",)


def test_served_model_fails_at_import(tmp_path, monkeypatch):
    manifest, packages = _fake_model(tmp_path, monkeypatch, "0" * 16)
    _served.record("fake_model_pkg")
    with _served.lenient(packages):
        _transplant.apply_manifest(manifest, "TEST")
    with pytest.raises(HookPointMissing, match="fake_model_pkg.mixer differs"):
        importlib.import_module("fake_model_pkg.mixer")


def test_other_model_imports_unpatched(tmp_path, monkeypatch):
    manifest, packages = _fake_model(tmp_path, monkeypatch, "0" * 16)
    with _served.lenient(packages):
        _transplant.apply_manifest(manifest, "TEST")
    _served.record(QWEN)
    assert importlib.import_module("fake_model_pkg.mixer").f() == "installed"


def test_served_model_is_checked_before_its_modules_load(tmp_path, monkeypatch):
    """The registry resolves the model before importing it: the files are checked."""
    manifest, packages = _fake_model(tmp_path, monkeypatch, "0" * 16)
    with _served.lenient(packages):
        _transplant.apply_manifest(manifest, "TEST")
    assert "fake_model_pkg.mixer" not in sys.modules
    with pytest.raises(HookPointMissing, match="fake_model_pkg.mixer differs"):
        _served.record("fake_model_pkg.model")


def test_fitting_model_is_patched(tmp_path, monkeypatch):
    manifest, packages = _fake_model(tmp_path, monkeypatch, "")
    src = (tmp_path / "fake_model_pkg" / "mixer.py").read_text()
    manifest.ENTRIES[0]["symbols"]["f"] = _transplant.symbol_sources(src)["f"][1]
    with _served.lenient(packages):
        _transplant.apply_manifest(manifest, "TEST")
    _served.record("fake_model_pkg")
    assert importlib.import_module("fake_model_pkg.mixer").f() == "pr"


def test_registry_records_the_resolved_model(monkeypatch):
    from vllm.model_executor.models import registry

    assert _served._module_of(registry.ModelRegistry.models["Glm5NextForCausalLM"]) == (
        "vllm.models.glm5next"
    )

    class Registry:
        models = registry.ModelRegistry.models

        def _try_load_model_cls(self, model_arch):
            return model_arch

    method = _served._records(Registry._try_load_model_cls)
    _apply_moved_glm(GLM)
    assert method(Registry(), "Qwen3_5ForCausalLM") == "Qwen3_5ForCausalLM"
    with pytest.raises(HookPointMissing, match="Glm5NextLinearAttention"):
        method(Registry(), "Glm5NextForCausalLM")


@pytest.fixture
def plan_plugin(monkeypatch):
    for flag in plugin._envs.FLAGS:
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(plugin, "_applied", False)
    monkeypatch.setattr(plugin, "_ships", lambda module: False)
    monkeypatch.setattr(_served, "install", lambda: None)
    applied: list[str] = []

    def fake_import(name):
        def apply():
            applied.append((name, _served.current()))
            if name.endswith(".models.glm5next"):
                raise HookPointMissing("glm5next base moved")

        return type("M", (), {"apply": staticmethod(apply)})

    monkeypatch.setattr(plugin, "_import", fake_import)
    return applied


def test_plan_survives_a_glm_misfit(plan_plugin, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    plugin.register()
    lenient = {name.rpartition(".")[2]: pkgs for name, pkgs in plan_plugin}
    assert lenient["glm5next"] == GLM
    assert lenient["qwen35_auto"] == plugin._QWEN3_5
    assert lenient["topk_patch"] is None and lenient["autotune_patch"] is None
    assert _served._failed and _served._failed[0][0] == GLM


def test_glm_switch_with_plan_is_strict(plan_plugin, monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    monkeypatch.setenv("VLLM_KNAPSACK_GLM5NEXT_MIXER", "1")
    with pytest.raises(HookPointMissing, match="glm5next base moved"):
        plugin.register()
