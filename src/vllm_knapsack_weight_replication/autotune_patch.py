# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#66526 (VLLM_TRITON_SYNC_AUTOTUNE_TP) as patches.

The module itself is `tp_synced_autotune` (the PR's file, unchanged), exposed as
`vllm.triton_utils.tp_synced_autotune`. The PR's three edits to vLLM become:
- vllm/triton_utils/__init__.py installs it when the flag is set -> `apply()`;
- Worker.init_device calls `configure()` once the parallel layout is known;
- Mamba's `launch_autotuned` keys its config cache on `syncing()`.
"""

import functools
from typing import Any

from vllm_knapsack_weight_replication import _envs, _patching, tp_synced_autotune


class _SyncAwareConfigs(dict):
    """Mamba's launch cache, kept apart for synced and local launches (the PR adds
    `tp_synced_autotune.syncing()` to the key)."""

    def get(self, key: Any, default: Any = None) -> Any:
        return super().get((tp_synced_autotune.syncing(), key), default)

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__((tp_synced_autotune.syncing(), key), value)


def _configure_after(original):
    @functools.wraps(original)
    def init_device(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        # Cheap; also arms the sync when a model installs it itself.
        tp_synced_autotune.configure(self.vllm_config.parallel_config)
        return out

    return init_device


def apply() -> None:
    _patching.alias_module("vllm.triton_utils.tp_synced_autotune", tp_synced_autotune)
    gpu_worker = _patching.require("vllm.v1.worker.gpu_worker", "Worker.init_device")
    _patching.wrap_method(gpu_worker.Worker, "init_device", _configure_after)
    helpers = _patching.optional("vllm.model_executor.layers.mamba.ops.triton_helpers")
    if helpers is not None and not isinstance(
        getattr(helpers, "_autotuned_configs", None), _SyncAwareConfigs
    ):
        helpers._autotuned_configs = _SyncAwareConfigs()
    if _envs.get("VLLM_TRITON_SYNC_AUTOTUNE_TP"):
        tp_synced_autotune.install()
