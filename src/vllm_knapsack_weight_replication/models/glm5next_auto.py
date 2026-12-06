# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner on GLM-5.x-Next: per-layer MLA mixer replication.

Layered on the GLM-5.x-Next pull request (`models.glm5next`): each MLA layer
asks the plan instead of VLLM_KNAPSACK_GLM5NEXT_MIXER, the first MLA layer of
each PP stage offers the rest to the planner, and a plan turns ShardQ off on
every MLA layer. KDA layers keep the switch. The planner modules and the
wrappers come from `models.dsa_auto`, applied before this one.

The pull request's edits to modules DSA models share are inert for them: the
MLA wrapper's top-k sort is off unless a GLM-5.x-Next layer sets it, and the
masked-MHA gate gives what the DSA pull request already sets.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.glm5next_auto import manifest
from vllm_knapsack_weight_replication.upstream.glm5next_auto_85a import (
    manifest as manifest_85a,
)

FLAG = "VLLM_KNAPSACK_PLAN"

# The PR rebased onto each supported vLLM base, newest first.
MANIFESTS = (manifest, manifest_85a)


def apply() -> None:
    _transplant.apply_manifest(_transplant.pick(MANIFESTS, FLAG), FLAG)
