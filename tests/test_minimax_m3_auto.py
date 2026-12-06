# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 under the online planner, per layer: the 0.5.2 plan spelling and
the plan the model reads. CPU-only."""

import os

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
