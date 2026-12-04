# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66867 (VLLM_KNAPSACK_DSA_ATTN) as patches.

DSA models (DeepSeek-V3.2, GLM-5.x) keep every sparse-MLA layer whole on each TP
rank; MoE/MLP stay tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/dsa/manifest.py`.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.dsa import manifest

FLAG = "VLLM_KNAPSACK_DSA_ATTN"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
