# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner (VLLM_KNAPSACK_PLAN): its modules and their wiring.

The one copy of the planner, its probe and the replication helpers
(`vllm.model_executor.layers.tp_replication{,_planner,_probe}`), served from
`upstream/planner/` (synced from amassidda/tp-auto-pkg-94e). Every `*_auto`
feature reads it and none serves its own, so the plugin applies this first.
Three small wrappers connect it to vLLM: the memory profile, the end of weight
loading (also where a deferred synced autotune is armed) and `vllm serve`.
"""

import os
from typing import Any

from vllm_knapsack_weight_replication import (
    _defaults,
    _patching,
    _served,
    _transplant,
    autotune_patch,
)
from vllm_knapsack_weight_replication.upstream.planner import manifest

FLAG = "VLLM_KNAPSACK_PLAN"
_PLANNER = "vllm.model_executor.layers.tp_replication_planner"
_PROBE = "vllm.model_executor.layers.tp_replication_probe"


def _record_profile(original: Any) -> Any:
    def determine_available_memory(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if not self.cache_config.kv_cache_memory_bytes:
            import importlib

            # What the plan must leave besides weights and KV: activations,
            # CUDA graphs, non-torch memory.
            reserve = (
                self.requested_memory
                - int(self.model_runner.model_memory_usage)
                - self.available_kv_cache_memory_bytes
            )
            importlib.import_module(_PROBE).record_after_profile(self, reserve)
            importlib.import_module(_PLANNER).check_after_profile(
                reserve, self.available_kv_cache_memory_bytes
            )
        return out

    return determine_available_memory


def _log_after_load(original: Any) -> Any:
    def load_model(self, *args, **kwargs):
        model = original(self, *args, **kwargs)
        # After process_weights_after_loading, which can change weight sizes.
        from vllm.model_executor.layers.tp_replication import (
            emit_tp_replication_logs,
        )

        emit_tp_replication_logs()
        import importlib

        importlib.import_module(_PLANNER).check_after_load(model)
        autotune_patch.after_plan()
        return model

    return load_model


def _probe_first(original: Any) -> Any:
    def cmd(args):
        import vllm.envs as envs

        if getattr(args, "model_tag", None) is not None:
            args.model = args.model_tag
        multi_node = getattr(args, "headless", False) or getattr(args, "nnodes", 1) > 1
        if (
            envs.VLLM_KNAPSACK_PROBE
            and envs.VLLM_KNAPSACK_PLAN.strip() == "auto"
            and multi_node
            and not envs.VLLM_KNAPSACK_PROBE_RESULT
        ):
            # The probe needs every node at once, so serve cannot start it here.
            from vllm.logger import init_logger

            init_logger("vllm.knapsack").warning(
                "TP replication: VLLM_KNAPSACK_PROBE=1 does not run on a multi-node "
                "server; the plan will be modeled, not measured. Run the probe on "
                "every node first and set VLLM_KNAPSACK_PROBE_RESULT (README, "
                "'Probe on several nodes')."
            )
        if (
            envs.VLLM_KNAPSACK_PROBE
            and envs.VLLM_KNAPSACK_PLAN.strip() == "auto"
            and not multi_node
        ):
            import importlib
            import sys

            probe = importlib.import_module(_PROBE)
            serve_args = sys.argv[2:]
            path = envs.VLLM_KNAPSACK_PROBE_RESULT or (
                probe.default_result_path(serve_args)
            )
            if not os.path.exists(path):
                probe.main(["--output", path, "--", *serve_args])
            os.environ["VLLM_KNAPSACK_PROBE_RESULT"] = path
        return original(args)

    return cmd


def _check_warmup(original: Any) -> Any:
    def measure_kv_cache_blocks(kv_cache, *args, **kwargs):
        num_blocks = original(kv_cache, *args, **kwargs)
        import importlib

        importlib.import_module(_PLANNER).check_after_warmup(
            num_blocks * kv_cache.bytes_per_block
        )
        return num_blocks

    return measure_kv_cache_blocks


def _wrap_worker(mod: Any) -> None:
    _patching.require(mod.__name__, "Worker.determine_available_memory")
    _patching.wrap_method(mod.Worker, "determine_available_memory", _record_profile)
    # vLLM 0.35's extensible KV cache sizes the final KV after warmup.
    if callable(getattr(mod, "measure_kv_cache_blocks", None)):
        mod.measure_kv_cache_blocks = _check_warmup(mod.measure_kv_cache_blocks)


def _check_after_create(original: Any) -> Any:
    def create_model(self, *args, **kwargs):
        model = original(self, *args, **kwargs)
        # Built but not loaded: an explicit plan that cannot fit stops here.
        import importlib

        from vllm.config import get_current_vllm_config

        importlib.import_module(_PLANNER).check_after_create(
            model, kwargs.get("vllm_config") or get_current_vllm_config()
        )
        return model

    return create_model


def _wrap_loader(mod: Any) -> None:
    _patching.require(mod.__name__, "BaseModelLoader.load_model")
    _patching.wrap_method(mod.BaseModelLoader, "load_model", _log_after_load)
    _patching.require(mod.__name__, "BaseModelLoader.create_model")
    _patching.wrap_method(mod.BaseModelLoader, "create_model", _check_after_create)


def _wrap_serve(mod: Any) -> None:
    _patching.require(mod.__name__, "ServeSubcommand.cmd")
    cls = mod.ServeSubcommand
    wrapped = _patching._wrap(cls.__dict__["cmd"].__func__, _probe_first)
    if wrapped is not None:
        cls.cmd = staticmethod(wrapped)


def apply() -> None:
    # Every planned model needs these, whatever happens to its transplants.
    with _served.strict():
        _transplant.apply_manifest(manifest, FLAG)
        # On import, so the API server process does not load the worker for this.
        _transplant.after_import("vllm.v1.worker.gpu_worker", _wrap_worker)
        _transplant.after_import(
            "vllm.model_executor.model_loader.base_loader", _wrap_loader
        )
        _transplant.after_import("vllm.entrypoints.cli.serve", _wrap_serve)
        # Under the default plan (no VLLM_KNAPSACK_* set): its guards.
        _transplant.after_import(_PLANNER, _defaults.wrap_planner)
