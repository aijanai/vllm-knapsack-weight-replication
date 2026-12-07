# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66870 (VLLM_KNAPSACK_QWEN4EXP_MIXER) as patches.

Qwen4Exp keeps every mixer (GDN and QSA) whole on each TP rank; MoE/MLP stay
tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its version of
each changed symbol is transplanted in memory when vLLM imports the module (see
`_transplant`); the list is in `upstream/qwen4exp_035/manifest.py` (vLLM v0.35.0rc2) and
`upstream/qwen4exp/manifest.py` (85a084c38c): the one whose base the installed vLLM
matches is used.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.qwen4exp import manifest
from vllm_knapsack_weight_replication.upstream.qwen4exp_035 import (
    manifest as manifest_035,
)

FLAG = "VLLM_KNAPSACK_QWEN4EXP_MIXER"

# The PR rebased onto each supported vLLM base, newest first.
MANIFESTS = (manifest_035, manifest)


def apply() -> None:
    _transplant.apply_manifest(_transplant.pick(MANIFESTS, FLAG), FLAG)
