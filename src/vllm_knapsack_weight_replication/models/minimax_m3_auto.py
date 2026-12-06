# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner on MiniMax-M3: per-layer attention replication.

Up to 0.5.2 this module chose every attention layer or none. Now a replicated
layer keeps o_proj whole on every TP rank (no all-reduce after it) and runs its
attention as head groups: each group's paged KV is a sub-layer "<attn>.g<i>"
with a TP rank's KV heads, and each kernel call takes a TP rank's query heads,
so replicated and sharded layers share one KV layout and the plan can pick any
layers (kind "minimax_attn"; the 0.5.2 spelling "minimax_m3_attn:all" or
"minimax_m3_attn:<ranges>" still works). The model symbols, from the MiniMax-M3
pull request plus this split (`upstream/minimax_m3_auto/manifest.py`), replace
the pull request's own: under VLLM_KNAPSACK_PLAN the plugin applies this instead
of `models.minimax_m3`, and VLLM_KNAPSACK_MINIMAX_M3_ATTN=1 then means every
layer through the split. The planner modules come from `models.planner`, whose
probe cuts the `text_config` decoder to a few layers.
"""

import os

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.minimax_m3_auto import manifest

FLAG = "VLLM_KNAPSACK_PLAN"
KIND = "minimax_attn"
# 0.5.2's kind; "all" meant every layer (more than any MiniMax-M3 has).
OLD_KIND, ALL = "minimax_m3_attn", "0-4095"


def translate_spec(spec: str) -> str:
    """The 0.5.2 kind in an explicit plan, in today's terms."""
    parts = []
    for part in spec.split(";"):
        kind, sep, ranges = part.partition(":")
        if sep and kind.strip() == OLD_KIND:
            ranges = ALL if ranges.strip() == "all" else ranges
            part = f"{KIND}:{ranges}"
        parts.append(part)
    return ";".join(parts)


def apply() -> None:
    spec = os.getenv(FLAG, "")
    if OLD_KIND in spec:
        os.environ[FLAG] = translate_spec(spec)
    _transplant.apply_manifest(manifest, FLAG)
