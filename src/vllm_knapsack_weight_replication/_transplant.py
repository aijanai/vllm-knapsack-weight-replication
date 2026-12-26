# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install a pull request's version of the symbols it changes, in memory.

The model pull requests edit constructors and forward passes deep inside vLLM
modules, where a wrapper cannot reach. For those, the package carries the PR's file
unchanged and a manifest (tools/sync_pr.py) naming each changed symbol with the
hash of its source at the PR base. When vLLM imports the module, every listed symbol
is checked against the installed source and replaced by the PR's version, compiled
in the module's own namespace. If one differs from the PR base, nothing is touched
and HookPointMissing names it: the plugin never patches code it was not written for.
Files on disk are never modified.
"""

import ast
import hashlib
import importlib.machinery
import importlib.util
import re
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from vllm_knapsack_weight_replication import _served
from vllm_knapsack_weight_replication._patching import HookPointMissing

_PKG = Path(__file__).resolve().parent


def _segment(lines: list[str], node: ast.AST) -> tuple[str, int]:
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return textwrap.dedent("".join(lines[start - 1 : node.end_lineno])), start


def _entry(src: str, start: int) -> tuple[str, str, int]:
    return src, hashlib.sha256(src.encode()).hexdigest()[:16], start


def symbol_sources(text: str) -> dict[str, tuple[str, str, int]]:
    """name -> (source, hash, first line) for a module's symbols, in file order.

    Names: top-level functions and assignments, `Class.member` for methods and
    class attributes; `<...>` keys cover class headers and other top-level
    statements (checked by the generator, never transplanted). Imports are left
    out: the PR's imports are executed as a whole."""
    lines = text.splitlines(keepends=True)
    out: dict[str, tuple[str, str, int]] = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = _entry(*_segment(lines, node))
        elif isinstance(node, ast.ClassDef):
            first = node.body[0].lineno
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[f"<class {node.name}>"] = _entry(
                "".join(lines[start - 1 : first - 1]), start
            )
            for member in node.body:
                name = _member_name(member)
                if name is not None:
                    out[f"{node.name}.{name}"] = _entry(*_segment(lines, member))
        elif (name := _member_name(node)) is not None:
            out[name] = _entry(*_segment(lines, node))
        else:
            src, start = _segment(lines, node)
            out[f"<{src.splitlines()[0].strip()}>"] = _entry(src, start)
    return out


def _member_name(node: ast.AST) -> str | None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        return target.id if isinstance(target, ast.Name) else None
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _imports(text: str) -> list[tuple[str, int]]:
    lines = text.splitlines(keepends=True)
    return [
        _segment(lines, node)
        for node in ast.parse(text).body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]


def _compile(src: str, start: int, filename: str, flags: int = 0) -> Any:
    return compile("\n" * (start - 1) + src, filename, "exec", flags, dont_inherit=True)


def _future_flags(text: str) -> int:
    """Compiler flags of the file's `from __future__` imports (e.g. annotations)."""
    import __future__

    flags = 0
    for node in ast.parse(text).body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            for alias in node.names:
                flags |= getattr(__future__, alias.name).compiler_flag
    return flags


_MANGLED = re.compile(r"\.__\w*[^_\W]\b")


def _check(entry: dict, installed_text: str, feature: str) -> None:
    installed = symbol_sources(installed_text)
    moved = [
        name
        for name, base_hash in entry["symbols"].items()
        if (installed[name][1] if name in installed else None) != base_hash
    ]
    if moved:
        raise HookPointMissing(
            f"vllm-knapsack-weight-replication ({feature}): {entry['module']} "
            f"differs from the pull request base in {', '.join(moved)}; this vLLM "
            "version is not supported (see README, Compatibility). Nothing was patched."
        )


def check_manifest(manifest: ModuleType, feature: str, imported: bool = False) -> None:
    """The hash check of the manifest's modules, from their files (those not
    imported yet unless `imported`: the import hook checked those)."""
    for entry in manifest.ENTRIES:
        if entry.get("new_module") or (entry["module"] in sys.modules and not imported):
            continue
        top, *rest = entry["module"].split(".")
        spec = importlib.util.find_spec(top)
        if spec is None or not spec.submodule_search_locations:
            continue
        path = Path(next(iter(spec.submodule_search_locations)), *rest)
        for candidate in (path.with_suffix(".py"), path / "__init__.py"):
            if candidate.is_file():
                _check(entry, candidate.read_text(), feature)
                break


def pick(manifests: tuple[ModuleType, ...], feature: str) -> ModuleType:
    """The first manifest (one per vLLM base, newest first) whose base the
    installed sources match; the newest when none does (its error names it)."""
    for manifest in manifests:
        try:
            check_manifest(manifest, feature, imported=True)
        except HookPointMissing:
            continue
        return manifest
    return manifests[0]


def transplant(mod: ModuleType, entry: dict, feature: str) -> None:
    """Check the installed module against the PR base, then install the PR symbols."""
    done = mod.__dict__.setdefault("_vllm_knapsack_transplanted", set())
    if feature in done:
        return
    _check(entry, Path(mod.__file__).read_text(), feature)
    pr_file = _PKG / entry["file"]
    pr_text = pr_file.read_text()
    pr = symbol_sources(pr_text)
    filename = str(pr_file)
    flags = _future_flags(pr_text)
    for src, start in _imports(pr_text):
        if "__future__" not in src:
            exec(_compile(src, start, filename), mod.__dict__)
    for name in pr:  # file order: helpers before the methods that use them
        if name not in entry["symbols"]:
            continue
        src, _, start = pr[name]
        owner, _, attr = name.rpartition(".")
        scope: dict[str, Any] = {}
        if owner:
            if _MANGLED.search(src):
                raise HookPointMissing(f"{name}: private (mangled) names unsupported")
            src = re.sub(r"\bsuper\(\)", f"super({owner}, self)", src)
            exec(_compile(src, start, filename, flags), mod.__dict__, scope)
            value = scope[attr]
            if hasattr(value, "__qualname__") and callable(value):
                value.__qualname__ = name
            _install(getattr(mod, owner), attr, value, name)
        else:
            exec(_compile(src, start, filename, flags), mod.__dict__)
    done.add(feature)


def _wrapped_cell(func: Any, qualname: str, depth: int = 4) -> Any:
    """The closure cell holding `qualname` under a decorator's wrapper, if any."""
    for cell in getattr(func, "__closure__", None) or ():
        try:
            inner = cell.cell_contents
        except ValueError:  # empty cell
            continue
        if getattr(inner, "__qualname__", None) == qualname and callable(inner):
            return cell
        if depth and callable(inner) and getattr(inner, "__closure__", None):
            found = _wrapped_cell(inner, qualname, depth - 1)
            if found is not None:
                return found
    return None


def _install(cls: Any, attr: str, value: Any, qualname: str) -> None:
    """Replace cls.attr; a class decorator's wrapper (e.g. support_torch_compile
    around __init__) is kept and the new function goes beneath it."""
    current = cls.__dict__.get(attr)
    if getattr(current, "__qualname__", qualname) != qualname:
        cell = _wrapped_cell(current, qualname)
        if cell is not None:
            cell.cell_contents = value
            return
    setattr(cls, attr, value)


class _Finder:
    """Post-import hooks and modules served from the package, on sys.meta_path."""

    def __init__(self) -> None:
        self.after: dict[str, list[Callable[[ModuleType], None]]] = {}
        self.serve: dict[str, Path] = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.serve:
            spec = importlib.util.spec_from_file_location(
                fullname, self.serve[fullname]
            )
            if spec is not None and fullname in self.after:
                spec.loader = _Loader(spec.loader, self.after[fullname])
            return spec
        if fullname not in self.after:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, self.after[fullname])
        return spec


class _Loader:
    def __init__(self, inner: Any, callbacks: list) -> None:
        self._inner, self._callbacks = inner, callbacks

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        for callback in self._callbacks:
            callback(module)

    def __getattr__(self, name):
        return getattr(self._inner, name)


_finder = _Finder()


def _install_finder() -> None:
    if _finder not in sys.meta_path:
        sys.meta_path.insert(0, _finder)


def after_import(name: str, callback: Callable[[ModuleType], None]) -> None:
    """Run callback(module) once `name` is imported (now, if it already is)."""
    _install_finder()
    callback = _served.guard(callback)
    _finder.after.setdefault(name, []).append(callback)
    if name in sys.modules:
        callback(sys.modules[name])


def apply_manifest(manifest: ModuleType, feature: str) -> None:
    """Serve the PR's new modules and transplant its changed symbols."""
    _install_finder()
    _served.note_manifest(manifest, feature)
    for entry in manifest.ENTRIES:
        if entry.get("new_module"):
            path = _PKG / entry["file"]
            _finder.serve[entry["module"]] = path
            loaded = sys.modules.get(entry["module"])
            if loaded is not None and Path(loaded.__file__) != path:
                raise HookPointMissing(
                    f"vllm-knapsack-weight-replication ({feature}): vLLM already has "
                    f"{entry['module']}; this vLLM version is not supported."
                )
            continue
        after_import(entry["module"], lambda mod, e=entry: transplant(mod, e, feature))
