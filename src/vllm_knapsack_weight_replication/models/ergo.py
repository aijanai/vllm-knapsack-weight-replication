# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_KNAPSACK_ERGO_ATTN: Ergo keeps every attention layer whole on each TP rank.

Ergo ships only in the `vllm/vllm-openai:amazon-fmr-ergo` image (vLLM
0.17.2rc1.dev12559+g11a5d8c77), not in a vLLM release, so there is no upstream pull
request: the change is written against that image's `vllm/models/ergo` and its
symbols are transplanted like the PRs' (`upstream/ergo/manifest.py`; BASE/HEAD there
are commits of a local snapshot of those files). MoE/MLP stay tensor-parallel.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.ergo import manifest

FLAG = "VLLM_KNAPSACK_ERGO_ATTN"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
