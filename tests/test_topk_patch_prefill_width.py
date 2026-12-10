# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill wrapper canonicalizes only the topk_tokens slots the kernel
filled: GLM-5.x-Next's kpool prefill on Blackwell passes a wider destination,
uninitialized past them, and canonicalizing it read garbage column indices
(illegal memory access on 2x GB300)."""

import types

import torch

from vllm_knapsack_weight_replication import topk_patch


def test_prefill_canonicalizes_only_the_filled_slots(monkeypatch):
    canon = []
    monkeypatch.setattr(topk_patch, "canonicalize_topk_", lambda *a: canon.append(a))
    monkeypatch.setattr(topk_patch, "_exact_backend", lambda self: True)
    wrapped = topk_patch._prefill(lambda *a: None)
    logits = torch.zeros(3, 100)
    dst = torch.full((3, 64), 7, dtype=torch.int32)  # wider than select_k = 16
    row_ends = torch.full((3,), 100, dtype=torch.int32)
    wrapped(types.SimpleNamespace(), logits, None, row_ends, dst, 16)
    (args,) = canon
    assert args[1].shape == (3, 16) and args[1].data_ptr() == dst.data_ptr()
    # Rows with their own start column are left alone, as in the pull request.
    canon.clear()
    wrapped(types.SimpleNamespace(), logits, row_ends, row_ends, dst, 16)
    assert canon == []
