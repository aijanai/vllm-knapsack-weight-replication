# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 under the online planner, per layer: the 0.5.2 plan spelling, the
probe skip, and the plan the model reads. CPU-only."""

import json
import os
from types import SimpleNamespace

import pytest
from vllm.model_executor.layers import tp_replication_planner as P

from vllm_knapsack_weight_replication.models import minimax_m3_auto as M


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("minimax_m3_attn:all", "minimax_attn:0-4095"),
        ("minimax_m3_attn:0-9", "minimax_attn:0-9"),
        ("dsa_attn:0-3;minimax_m3_attn:all", "dsa_attn:0-3;minimax_attn:0-4095"),
        ("minimax_attn:2,5", "minimax_attn:2,5"),
        ("auto", "auto"),
        ("none", "none"),
    ],
)
def test_translate_spec(spec, expected):
    assert M.translate_spec(spec) == expected


def test_old_spec_replicates_every_layer(monkeypatch):
    monkeypatch.setenv(M.FLAG, "minimax_m3_attn:all")
    monkeypatch.setattr(P, "_plan", {})
    M.apply()
    assert M.FLAG in os.environ
    assert os.environ[M.FLAG] == "minimax_attn:0-4095"
    assert all(P.should_replicate(M.KIND, i, False) for i in range(60))


def _checkpoint(tmp_path, **config) -> str:
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def test_is_minimax_m3(tmp_path):
    vl = tmp_path / "vl"
    vl.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    assert M.is_minimax_m3(_checkpoint(vl, model_type="minimax_m3_vl"))
    assert not M.is_minimax_m3(
        _checkpoint(other, model_type="qwen3", architectures=["Qwen3ForCausalLM"])
    )
    assert not M.is_minimax_m3(str(tmp_path / "missing"))


@pytest.mark.parametrize("plan, expected", [("auto", "0"), ("minimax_attn:0-9", "1")])
def test_probe_skipped_for_minimax_m3_under_auto(tmp_path, monkeypatch, plan, expected):
    monkeypatch.setenv(M.FLAG, plan)
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE", "1")
    model = _checkpoint(
        tmp_path, architectures=["MiniMaxM3SparseForConditionalGeneration"]
    )
    seen = []
    M._no_probe(lambda args: seen.append(os.environ["VLLM_KNAPSACK_PROBE"]))(
        SimpleNamespace(model_tag=model)
    )
    assert seen == [expected]
