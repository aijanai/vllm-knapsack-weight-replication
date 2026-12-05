# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66872 (VLLM_KNAPSACK_NEMOTRON_H_MIXER) as patches.

Nemotron-H keeps every mixer (Mamba2 and attention) whole on each TP rank;
MoE/MLP stay tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/nemotron_h/manifest.py`.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.nemotron_h import manifest

FLAG = "VLLM_KNAPSACK_NEMOTRON_H_MIXER"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
