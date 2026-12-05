# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66868 (VLLM_KNAPSACK_GLM5NEXT_MIXER) as patches.

GLM-5.x-Next keeps its mixers (MLA, KDA or both) whole on each TP rank; MoE/MLP
stay tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/glm5next/manifest.py`.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.glm5next import manifest

FLAG = "VLLM_KNAPSACK_GLM5NEXT_MIXER"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
