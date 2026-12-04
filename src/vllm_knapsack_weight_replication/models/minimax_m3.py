# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66378 (VLLM_KNAPSACK_MINIMAX_M3_ATTN) as patches.

MiniMax-M3 keeps every attention layer whole on each TP rank; MoE stays
tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/minimax_m3/manifest.py`.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.minimax_m3 import manifest

FLAG = "VLLM_KNAPSACK_MINIMAX_M3_ATTN"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
