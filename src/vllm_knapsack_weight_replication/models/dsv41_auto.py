# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner on DeepSeek-V4.1: per-layer mixer replication.

Layered on the DeepSeek-V4.1 pull request (`models.deepseek_v41`): its decoder
layer asks the plan instead of the global switch, the first layer of each PP
stage offers the rest to the planner, and the mega-attention and specialized
decode gates account for a plan. The planner modules and the wrappers come
from `models.dsa_auto`, applied before this one.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.dsv41_auto import manifest

FLAG = "VLLM_KNAPSACK_PLAN"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
