# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The switches, under the same names as the vLLM pull requests.

They are added to `vllm.envs.environment_variables`, so `vllm.envs.<NAME>` works in
the patched code and moving to a vLLM that ships them needs no configuration change.
"""

import os
from collections.abc import Callable
from typing import Any


def _flag(name: str) -> Callable[[], bool]:
    return lambda: os.getenv(name, "0").strip().lower() in ("1", "true")


FLAGS: dict[str, Callable[[], Any]] = {
    # vllm-project/vllm#66526: every TP rank adopts rank 0's Triton autotune choice.
    "VLLM_TRITON_SYNC_AUTOTUNE_TP": _flag("VLLM_TRITON_SYNC_AUTOTUNE_TP"),
    # vllm-project/vllm#67044: canonical (deterministic) sparse-indexer top-k.
    "VLLM_DETERMINISTIC_SPARSE_TOPK": _flag("VLLM_DETERMINISTIC_SPARSE_TOPK"),
    # vllm-project/vllm#67285: dense Qwen3.5 keeps every MLP whole on each TP rank.
    "VLLM_QWEN3_5_REPLICATE_FFN": _flag("VLLM_QWEN3_5_REPLICATE_FFN"),
}


def get(name: str) -> Any:
    return FLAGS[name]()


def register() -> list[str]:
    """Add the flags vLLM does not define yet; return the names vLLM already had."""
    import vllm.envs as envs

    shipped = [n for n in FLAGS if n in envs.environment_variables]
    for name, read in FLAGS.items():
        envs.environment_variables.setdefault(name, read)
    return shipped
