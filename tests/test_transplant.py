# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The model pull requests' symbols are installed on import, and only on the vLLM
they were written for."""

import importlib
import inspect
import sys
import types

import pytest

from vllm_knapsack_weight_replication import _transplant, sorted_topk
from vllm_knapsack_weight_replication._patching import HookPointMissing
from vllm_knapsack_weight_replication.models import dsa as dsa_patch
from vllm_knapsack_weight_replication.models import dsa_auto as dsa_auto_patch
from vllm_knapsack_weight_replication.upstream.dsv41 import manifest as dsv41
from vllm_knapsack_weight_replication.upstream.dsv41_auto import manifest as dsv41_auto
from vllm_knapsack_weight_replication.upstream.minimax_m3 import manifest as minimax_m3
from vllm_knapsack_weight_replication.upstream.minimax_m3_auto import (
    manifest as minimax_m3_auto,
)
from vllm_knapsack_weight_replication.upstream.nemotronh_auto import (
    manifest as nemotronh_auto,
)
from vllm_knapsack_weight_replication.upstream.planner import manifest as planner

# The multi-base features: the manifest of the installed vLLM base.
dsa = _transplant.pick(dsa_patch.MANIFESTS, "dsa")
dsa_auto = _transplant.pick(dsa_auto_patch.MANIFESTS, "dsa_auto")

# minimax_m3 is replaced by minimax_m3_auto in the test process (see conftest).
MANIFESTS = {"dsa": dsa, "dsv41": dsv41}
# Applied after their PRs, in this order (conftest): a later feature's symbols
# and served modules win where two list the same.
LAYERED = {
    "planner": planner,
    "dsa_auto": dsa_auto,
    "dsv41_auto": dsv41_auto,
    "minimax_m3_auto": minimax_m3_auto,
    "nemotronh_auto": nemotronh_auto,
}
ORDER = [*MANIFESTS, *LAYERED]


def _overridden(feature: str, entry: dict) -> set[str] | None:
    """Names a later feature replaces in `entry`'s module; None: all of it."""
    manifests = {**MANIFESTS, **LAYERED}
    names: set[str] = set()
    for later in ORDER[ORDER.index(feature) + 1 :]:
        for e in manifests[later].ENTRIES:
            if e["module"] != entry["module"]:
                continue
            if e.get("new_module"):
                return None
            names |= set(e.get("symbols", {}))
    return names


def _entries():
    for feature, manifest in {**MANIFESTS, **LAYERED}.items():
        for entry in manifest.ENTRIES:
            skip = _overridden(feature, entry)
            if skip is None:
                continue
            entry = {**entry, "skip": skip}
            yield pytest.param(entry, id=f"{feature}:{entry['module']}")


@pytest.mark.parametrize("entry", list(_entries()))
def test_symbols_are_the_pull_request_version(entry):
    """Every listed symbol now has the PR's source (conftest applied the patches)."""
    mod = importlib.import_module(entry["module"])
    if entry.get("new_module"):
        assert mod.__file__.endswith(entry["file"])
        return
    pr = _transplant.symbol_sources((_transplant._PKG / entry["file"]).read_text())
    for name in entry["symbols"]:
        if name in entry["skip"]:
            continue
        owner, _, attr = name.rpartition(".")
        value = getattr(getattr(mod, owner), attr) if owner else getattr(mod, name)
        if not callable(value) or isinstance(value, type):
            continue
        fn = inspect.unwrap(getattr(value, "__func__", value))
        if fn is sorted_topk._sort_topk_indices:  # the package's one-launch sort
            continue
        if "old_init" in fn.__code__.co_freevars:  # support_torch_compile wrapper
            fn = fn.__closure__[fn.__code__.co_freevars.index("old_init")].cell_contents
        if not fn.__code__.co_filename.endswith(entry["file"]):
            # Another PR installed the same source (dsa and glm5next share
            # SparseMLACommonImpl.__init__ on 94e).
            other = _transplant.symbol_sources(open(fn.__code__.co_filename).read())
            assert other[name][0] == pr[name][0], name
            continue
        assert fn.__code__.co_firstlineno >= pr[name][2], name


def test_replicated_layers_sort_in_one_launch():
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    for cls in (DeepseekV32Attention, DeepseekV4Attention):
        assert cls._sort_topk_indices is sorted_topk._sort_topk_indices, cls


def test_routing_helpers_exist():
    from vllm.model_executor.layers.linear import MinimaxM3QKVParallelLinearWithIndexer
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    assert hasattr(DeepseekV32Attention, "use_tp_path")
    assert "replicate" in inspect.signature(DeepseekV4Attention.__init__).parameters
    sig = inspect.signature(MinimaxM3QKVParallelLinearWithIndexer.__init__)
    assert "disable_tp" in sig.parameters


def test_mismatched_vllm_is_refused(tmp_path, monkeypatch):
    """A module whose source differs from the PR base is left untouched."""
    src = tmp_path / "fake_vllm_mod.py"
    src.write_text("def f():\n    return 'installed'\n")
    pr = tmp_path / "pr.py"
    pr.write_text("def f():\n    return 'pr'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("fake_vllm_mod")
    entry = {"module": "fake_vllm_mod", "file": str(pr), "symbols": {"f": "0" * 16}}
    with pytest.raises(HookPointMissing, match="differs from the pull request base"):
        _transplant.transplant(mod, entry, "TEST")
    assert mod.f() == "installed"
    base_hash = _transplant.symbol_sources(src.read_text())["f"][1]
    entry["symbols"]["f"] = base_hash
    _transplant.transplant(mod, entry, "TEST")
    assert mod.f() == "pr"
    sys.modules.pop("fake_vllm_mod", None)


def test_super_and_methods(tmp_path, monkeypatch):
    src = tmp_path / "fake_cls_mod.py"
    src.write_text(
        "class A:\n    def g(self):\n        return 1\n"
        "class B(A):\n    def g(self):\n        return super().g()\n"
    )
    pr = tmp_path / "pr_cls.py"
    pr.write_text(
        "class A:\n    def g(self):\n        return 1\n"
        "class B(A):\n    def g(self):\n        return super().g() + 10\n"
        "    flag = True\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("fake_cls_mod")
    base = _transplant.symbol_sources(src.read_text())
    entry = {
        "module": "fake_cls_mod",
        "file": str(pr),
        "symbols": {"B.g": base["B.g"][1], "B.flag": None},
    }
    _transplant.transplant(mod, entry, "TEST")
    assert mod.B().g() == 11 and mod.B.flag is True
    sys.modules.pop("fake_cls_mod", None)


def test_after_import_hook(tmp_path, monkeypatch):
    (tmp_path / "late_mod.py").write_text("X = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen = []
    _transplant.after_import("late_mod", lambda m: seen.append(m.X))
    assert seen == []
    importlib.import_module("late_mod")
    assert seen == [1]
    sys.modules.pop("late_mod", None)
    _transplant._finder.after.pop("late_mod")
    assert isinstance(sys.modules.get("vllm"), types.ModuleType)


def test_pick_takes_the_manifest_of_the_installed_base(tmp_path, monkeypatch):
    (tmp_path / "picked_pkg").mkdir()
    (tmp_path / "picked_pkg" / "__init__.py").write_text("")
    src = "def f():\n    return 'installed'\n"
    (tmp_path / "picked_pkg" / "mod.py").write_text(src)
    monkeypatch.syspath_prepend(str(tmp_path))

    def manifest(base_hash):
        m = types.ModuleType("m")
        m.ENTRIES = [{"module": "picked_pkg.mod", "symbols": {"f": base_hash}}]
        return m

    other, installed = (
        manifest("0" * 16),
        manifest(_transplant.symbol_sources(src)["f"][1]),
    )
    assert _transplant.pick((other, installed), "TEST") is installed
    assert _transplant.pick((installed, other), "TEST") is installed
    assert _transplant.pick((other, manifest("1" * 16)), "TEST") is other
    sys.modules.pop("picked_pkg", None)


def test_minimax_m3_auto_carries_the_pull_request():
    """minimax_m3_auto replaces minimax_m3: it changes every model and linear symbol
    the pull request changes, and serves its new module. The metadata builders
    the pull request widens for replicated layers stay at the vLLM base."""
    from vllm_knapsack_weight_replication.plugin import _SUPERSEDES

    assert _SUPERSEDES["models.minimax_m3_auto"] == ("models.minimax_m3",)
    auto = {e["module"]: e for e in minimax_m3_auto.ENTRIES}
    left_at_base = {
        "vllm.models.minimax_m3.common.indexer",
        "vllm.models.minimax_m3.nvidia.sparse_attention_msa",
    }
    for entry in minimax_m3.ENTRIES:
        if entry["module"] in left_at_base:
            assert entry["module"] not in auto
            continue
        mine = auto[entry["module"]]
        if entry.get("new_module"):
            assert mine.get("new_module")
            continue
        for name, base_hash in entry["symbols"].items():
            assert mine["symbols"][name] == base_hash, name


def test_only_the_planner_serves_the_planner_modules():
    """One planner copy: no *_auto manifest serves its own."""
    served = {e["module"] for e in planner.ENTRIES if e.get("new_module")}
    assert "vllm.model_executor.layers.tp_replication_planner" in served
    for manifest in (dsa_auto, dsv41_auto, minimax_m3_auto, nemotronh_auto):
        assert not served & {e["module"] for e in manifest.ENTRIES}


def test_a_class_decorator_wrapper_stays_around_the_new_method(tmp_path, monkeypatch):
    """Like support_torch_compile: the wrapper's closure calls the original
    __init__; the transplant puts the PR's version there and keeps the wrapper."""
    body = (
        "def deco(cls):\n"
        "    old_init = cls.__init__\n"
        "    def __init__(self, *a, **k):\n"
        "        old_init(self, *a, **k)\n"
        "        self.wrapped = True\n"
        "    cls.__init__ = __init__\n"
        "    return cls\n"
        "@deco\n"
        "class M:\n"
        "    def __init__(self):\n"
        "        self.v = {}\n"
    )
    src = tmp_path / "fake_deco_mod.py"
    src.write_text(body.format("'base'"))
    pr = tmp_path / "pr_deco.py"
    pr.write_text(body.format("'pr'"))
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("fake_deco_mod")
    base = _transplant.symbol_sources(src.read_text())
    entry = {
        "module": "fake_deco_mod",
        "file": str(pr),
        "symbols": {"M.__init__": base["M.__init__"][1]},
    }
    wrapper = mod.M.__dict__["__init__"]
    _transplant.transplant(mod, entry, "TEST")
    m = mod.M()
    assert mod.M.__dict__["__init__"] is wrapper
    assert m.v == "pr" and m.wrapped
    sys.modules.pop("fake_deco_mod", None)
