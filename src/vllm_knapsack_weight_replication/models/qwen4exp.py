# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66870 (VLLM_KNAPSACK_QWEN4EXP_MIXER) as patches.

Qwen4Exp keeps every mixer (GDN and QSA) whole on each TP rank; MoE/MLP stay
tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/qwen4exp/manifest.py`.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.qwen4exp import manifest

FLAG = "VLLM_KNAPSACK_QWEN4EXP_MIXER"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
