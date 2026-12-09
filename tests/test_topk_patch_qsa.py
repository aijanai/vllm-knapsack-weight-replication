# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen4Exp QSA `_topk` wrapper passes keyword arguments through: v0.35.0
calls `_topk(..., prefill=True)`, which a positional-only wrapper rejected even
in plain TP."""

import pytest

from vllm_knapsack_weight_replication import topk_patch


def _original_035(
    logits,
    visible_blocks,
    token_topk,
    compress_ratio,
    block_indices,
    topk_workspace,
    topk_backend,
    prefill,
):
    _original_035.calls.append((logits, block_indices, prefill))


@pytest.mark.parametrize("deterministic", [False, True])
def test_qsa_topk_wrapper_accepts_keywords(monkeypatch, deterministic):
    _original_035.calls = []
    canon = []
    monkeypatch.setattr(topk_patch, "deterministic_sparse_topk", lambda: deterministic)
    monkeypatch.setattr(topk_patch, "canonicalize_topk_", lambda *a: canon.append(a))
    wrapped = topk_patch._qsa_topk(_original_035)

    wrapped("L", "V", 2048, 4, "B", "W", "auto", prefill=True)
    wrapped(
        "L2",
        "V2",
        2048,
        4,
        block_indices="B2",
        topk_workspace="W",
        topk_backend="auto",
        prefill=False,
    )

    assert _original_035.calls == [("L", "B", True), ("L2", "B2", False)]
    assert canon == ([("L", "B", "V"), ("L2", "B2", "V2")] if deterministic else [])
