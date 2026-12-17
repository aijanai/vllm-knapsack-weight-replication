# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_KNAPSACK_INKLING2_ATTN: Inkling 2 keeps every attention layer whole on each
TP rank.

There is no upstream pull request: the change is written against vLLM 0.35.0's
`vllm/models/inkling2/nvidia` (BASE/HEAD in `upstream/inkling2/manifest.py` are
commits of a local snapshot of those files, BASE being v0.35.0's) and its symbols
are transplanted like the PRs'. The MoE stays expert-parallel over the TP group;
the DSpark draft stays tensor-parallel.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.inkling2 import manifest

FLAG = "VLLM_KNAPSACK_INKLING2_ATTN"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
