# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small helpers shared by the patches: fail loudly when a hook point moved."""

import importlib
import sys
from types import ModuleType
from typing import Any


class HookPointMissing(RuntimeError):
    """The installed vLLM lacks a function or class this package patches."""


def require(module: str, *attrs: str) -> ModuleType:
    mod = importlib.import_module(module)
    missing = [
        a
        for a in attrs
        if not hasattr(_resolve(mod, a.split(".")[:-1]), a.split(".")[-1])
    ]
    if missing:
        raise HookPointMissing(
            f"vllm-knapsack-weight-replication: {module} has no "
            f"{', '.join(missing)}; this vLLM version is not supported "
            "(see README, Compatibility)."
        )
    return mod


def _resolve(obj: Any, path: list[str]) -> Any:
    for part in path:
        obj = getattr(obj, part)
    return obj


def optional(module: str) -> ModuleType | None:
    """Import a module that only some vLLM builds have (a model package)."""
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def alias_module(name: str, module: ModuleType) -> None:
    """Expose `module` as `name` (e.g. vllm.triton_utils.tp_synced_autotune), so code
    written against the upstream pull requests imports it unchanged."""
    sys.modules[name] = module
    if hasattr(module, "logger"):
        # vLLM configures the "vllm" logger tree only: log under the upstream name.
        from vllm.logger import init_logger

        module.logger = init_logger(name)
    parent, _, child = name.rpartition(".")
    setattr(importlib.import_module(parent), child, module)


def wrap_method(cls: type, name: str, make: Any) -> None:
    """Replace cls.name by make(original) once per `make`."""
    original = cls.__dict__[name]
    wrapped = _wrap(original, make)
    if wrapped is not None:
        setattr(cls, name, wrapped)


def wrap_function(module: ModuleType, name: str, make: Any) -> None:
    """Replace a module-level function; callers that look it up at call time
    (plain calls inside that module) see the wrapper."""
    wrapped = _wrap(getattr(module, name), make)
    if wrapped is not None:
        setattr(module, name, wrapped)


def _wrap(original: Any, make: Any) -> Any:
    """make(original), tagged with every wrapper in the chain; None if `make` is
    already in it (plugins can be loaded more than once per process)."""
    applied = getattr(original, "_vllm_knapsack_weight_replication", frozenset())
    tag = f"{make.__module__}.{make.__qualname__}"
    if tag in applied:
        return None
    wrapped = make(original)
    wrapped._vllm_knapsack_weight_replication = applied | {tag}
    return wrapped
