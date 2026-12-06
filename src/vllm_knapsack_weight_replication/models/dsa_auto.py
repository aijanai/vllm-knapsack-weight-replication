# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online TP-replication planner (VLLM_KNAPSACK_PLAN) for DSA models.

Per-layer plans on top of the DSA pull request: the DSA model's changed
symbols (`upstream/dsa_auto/manifest.py`, one per vLLM base) replace the pull
request's ones. The planner modules and wrappers come from `models.planner`.
With the plan unset, the DSA pull request behaves as without this.
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.dsa_auto import manifest
from vllm_knapsack_weight_replication.upstream.dsa_auto_85a import (
    manifest as manifest_85a,
)

FLAG = "VLLM_KNAPSACK_PLAN"

# The planner branch rebased onto each supported vLLM base, newest first.
MANIFESTS = (manifest, manifest_85a)


def apply() -> None:
    _transplant.apply_manifest(_transplant.pick(MANIFESTS, FLAG), FLAG)
