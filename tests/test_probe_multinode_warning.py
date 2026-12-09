# SPDX-License-Identifier: Apache-2.0
"""`vllm serve` skips the probe on a multi-node server and says so."""

import importlib
import logging
import types

import pytest

from vllm_knapsack_weight_replication.models import planner


@pytest.mark.parametrize("args", [{"nnodes": 2}, {"nnodes": 2, "headless": True}])
def test_multinode_probe_warns_and_skips(monkeypatch, caplog, args):
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE", "1")
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    monkeypatch.delenv("VLLM_KNAPSACK_PROBE_RESULT", raising=False)
    ran = []
    monkeypatch.setattr(importlib, "import_module", lambda name: ran.append(name))
    called = []
    cmd = planner._probe_first(lambda a: called.append(a) or "served")
    logging.getLogger("vllm.knapsack").propagate = True
    with caplog.at_level(logging.WARNING):
        assert cmd(types.SimpleNamespace(model_tag=None, **args)) == "served"
    assert called and not ran
    assert "does not run on a multi-node server" in caplog.text


def test_multinode_with_result_does_not_warn(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE", "1")
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE_RESULT", "/tmp/probe.json")
    cmd = planner._probe_first(lambda a: "served")
    logging.getLogger("vllm.knapsack").propagate = True
    with caplog.at_level(logging.WARNING):
        assert cmd(types.SimpleNamespace(model_tag=None, nnodes=2)) == "served"
    assert "multi-node" not in caplog.text
