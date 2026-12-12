# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66868 (VLLM_KNAPSACK_GLM5NEXT_MIXER) as patches.

GLM-5.x-Next keeps its mixers (MLA, KDA or both) whole on each TP rank; MoE/MLP
stay tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its version of
each changed symbol is transplanted in memory when vLLM imports the module (see
`_transplant`); the list is in `upstream/glm5next_035/manifest.py` (vLLM v0.35.0rc2),
`upstream/glm5next/manifest.py` (vLLM 94e09ea83c) and
`upstream/glm5next_85a/manifest.py` (85a084c38c): the one whose base the installed vLLM
matches is used.
"""

from vllm_knapsack_weight_replication import _transplant, sorted_topk
from vllm_knapsack_weight_replication.upstream.glm5next import manifest
from vllm_knapsack_weight_replication.upstream.glm5next_035 import (
    manifest as manifest_035,
)
from vllm_knapsack_weight_replication.upstream.glm5next_85a import (
    manifest as manifest_85a,
)

FLAG = "VLLM_KNAPSACK_GLM5NEXT_MIXER"

# The PR rebased onto each supported vLLM base, newest first.
MANIFESTS = (manifest_035, manifest, manifest_85a)


def apply() -> None:
    _transplant.apply_manifest(_transplant.pick(MANIFESTS, FLAG), FLAG)
    # After the transplant: the same sort in one launch (see sorted_topk).
    sorted_topk.install(
        "vllm.model_executor.layers.mla", "MultiHeadLatentAttentionWrapper"
    )
