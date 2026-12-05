# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66871 (VLLM_KNAPSACK_MUSE_SPARK_ATTN) as patches.

Muse Spark keeps every attention layer whole on each TP rank; MoE/MLP stay
tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/muse_spark/manifest.py`.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.muse_spark import manifest

FLAG = "VLLM_KNAPSACK_MUSE_SPARK_ATTN"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
