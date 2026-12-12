# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66869 (VLLM_KNAPSACK_DSV41_MIXER) as patches.

DeepSeek-V4.1 keeps every attention layer whole on each TP rank; MoE stays
tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/dsv41/manifest.py`.
"""

from vllm_knapsack_weight_replication import _transplant, sorted_topk
from vllm_knapsack_weight_replication.upstream.dsv41 import manifest

FLAG = "VLLM_KNAPSACK_DSV41_MIXER"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
    # After the transplant: the same sort in one launch (see sorted_topk).
    sorted_topk.install("vllm.models.deepseek_v41.attention", "DeepseekV4Attention")
