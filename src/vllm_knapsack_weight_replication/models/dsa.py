# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66867 (VLLM_KNAPSACK_DSA_ATTN) as patches.

DSA models (DeepSeek-V3.2, GLM-5.x) keep every sparse-MLA layer whole on each TP
rank; MoE/MLP stay tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its version of
each changed symbol is transplanted in memory when vLLM imports the module (see
`_transplant`); the list is in `upstream/dsa_035/manifest.py` (vLLM v0.35.0rc2, where
upstream's sequence-sharded ShardQ stays off for replicated layers),
`upstream/dsa/manifest.py` (vLLM 94e09ea83c, where a replicated layer also keeps
residual sequence parallelism off) and `upstream/dsa_85a/manifest.py` (85a084c38c).
"""

from vllm_knapsack_weight_replication import _transplant, sorted_topk
from vllm_knapsack_weight_replication.upstream.dsa import manifest
from vllm_knapsack_weight_replication.upstream.dsa_035 import (
    manifest as manifest_035,
)
from vllm_knapsack_weight_replication.upstream.dsa_85a import (
    manifest as manifest_85a,
)

FLAG = "VLLM_KNAPSACK_DSA_ATTN"

# The pull request rebased onto each supported vLLM base, newest first.
MANIFESTS = (manifest_035, manifest, manifest_85a)


def apply() -> None:
    _transplant.apply_manifest(_transplant.pick(MANIFESTS, FLAG), FLAG)
    # After the transplant: the same sort in one launch (see sorted_topk).
    sorted_topk.install("vllm.models.deepseek_v32.attention", "DeepseekV32Attention")
