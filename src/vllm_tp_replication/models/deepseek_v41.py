# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66869 (VLLM_DSV41_REPLICATE_MIXER) as patches.

DeepSeek-V4.1 keeps every attention layer whole on each TP rank; MoE stays
tensor-parallel.

The PR edits constructors and forward passes inside the model files, so its
version of each changed symbol is transplanted in memory when vLLM imports the
module (see `_transplant`); the list is in `upstream/dsv41/manifest.py`.
"""

from vllm_tp_replication import _transplant
from vllm_tp_replication.upstream.dsv41 import manifest

FLAG = "VLLM_DSV41_REPLICATE_MIXER"


def apply() -> None:
    _transplant.apply_manifest(manifest, FLAG)
