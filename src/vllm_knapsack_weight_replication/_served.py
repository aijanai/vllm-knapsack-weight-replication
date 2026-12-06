# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Under VLLM_KNAPSACK_PLAN, a model's patches are fatal only for that model.

The plan installs every model's pull request, so a vLLM whose GLM-5.x-Next code
moved must not stop a Qwen3.5 server. Patches applied inside `lenient(packages)`
(the model packages they belong to) turn HookPointMissing into a warning while the
process serves another model; they stay fatal when it serves one of `packages`.
The served model is read where vLLM resolves an architecture in its registry,
before the model module is imported: a failure seen earlier is raised then, and
the model's manifests not imported yet are checked against the installed sources.
The per-model switches never use this: they name their model.
"""

import contextlib
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

from vllm.logger import init_logger

from vllm_knapsack_weight_replication._patching import HookPointMissing

logger = init_logger("vllm.knapsack")

_current: tuple[str, ...] | None = None
# Model modules this process resolved in the registry.
_served: set[str] = set()
# (packages, error) of the lenient patches that did not fit this vLLM.
_failed: list[tuple[tuple[str, ...], HookPointMissing]] = []
# (packages, manifest, feature) applied leniently: checked when one is served.
_manifests: list[tuple[tuple[str, ...], ModuleType, str]] = []


@contextlib.contextmanager
def lenient(packages: tuple[str, ...] | None) -> Iterator[None]:
    global _current
    last, _current = _current, packages
    try:
        yield
    finally:
        _current = last


def strict() -> contextlib.AbstractContextManager[None]:
    """For model-independent hooks a lenient patch also registers."""
    return lenient(None)


def current() -> tuple[str, ...] | None:
    return _current


def _of(module: str, packages: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in packages)


def serves(packages: tuple[str, ...]) -> bool:
    return any(_of(m, packages) for m in _served)


def handle(packages: tuple[str, ...], err: HookPointMissing) -> None:
    """Raise if the process serves the patch's model, else warn and skip it."""
    if serves(packages):
        raise err
    if not any(e is err for _, e in _failed):
        _failed.append((packages, err))
    logger.warning(
        "%s Skipped under VLLM_KNAPSACK_PLAN: fatal only when serving %s.",
        err,
        ", ".join(packages),
    )


def guard(callback: Callable[[ModuleType], None]) -> Callable[[ModuleType], None]:
    """callback, with handle() for its HookPointMissing if registered leniently."""
    packages = _current
    if packages is None:
        return callback

    def guarded(module: ModuleType) -> None:
        try:
            callback(module)
        except HookPointMissing as err:
            handle(packages, err)

    return guarded


def note_manifest(manifest: ModuleType, feature: str) -> None:
    if _current is not None:
        _manifests.append((_current, manifest, feature))


def record(module: str) -> None:
    """The registry resolved a model in `module`: its failed patches are fatal."""
    if module in _served:
        return
    _served.add(module)
    for packages, err in _failed:
        if _of(module, packages):
            raise err
    from vllm_knapsack_weight_replication import _transplant

    for packages, manifest, feature in _manifests:
        if _of(module, packages):
            _transplant.check_manifest(manifest, feature)


def _module_of(registered: Any) -> str | None:
    name = getattr(registered, "module_name", None)
    if name is None:
        name = getattr(getattr(registered, "model_cls", None), "__module__", None)
    return name


def _records(original: Any) -> Any:
    def method(self, model_arch: str, *args, **kwargs):
        registered = self.models.get(model_arch)
        module = _module_of(registered) if registered is not None else None
        if module is not None:
            record(module)
        return original(self, model_arch, *args, **kwargs)

    return method


def _wrap_registry(mod: ModuleType) -> None:
    from vllm_knapsack_weight_replication import _patching

    for name in ("_try_load_model_cls", "_try_inspect_model_cls"):
        _patching.require(mod.__name__, f"_ModelRegistry.{name}")
        _patching.wrap_method(mod._ModelRegistry, name, _records)


def install() -> None:
    from vllm_knapsack_weight_replication import _transplant

    with strict():
        _transplant.after_import("vllm.model_executor.models.registry", _wrap_registry)
