# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner on Nemotron-H: per-layer attention and Mamba2 replication.

Layered on the Nemotron-H pull request (`models.nemotron_h`): under
VLLM_KNAPSACK_PLAN its attention layers ask the plan (kind `nemotronh_attn`).
A replicated layer keeps whole qkv/o projections and holds its KV as TP-rank
head groups (`<prefix>.attn.g<i>`), so the KV manager only sees more layers of
the plain-TP spec. Mamba2 mixers likewise (kind `nemotronh_mamba`): whole
in_proj/out_proj, state as TP-rank sub-layers `<prefix>.g<i>`.

The planner modules come from `models.planner`; its probe cuts the decoder
config, top-level or nested (the Nemotron 3.5 Super VL `llm_config`).
"""

from vllm_knapsack_weight_replication import _transplant
from vllm_knapsack_weight_replication.upstream.nemotronh_auto import manifest

FLAG = "VLLM_KNAPSACK_PLAN"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
