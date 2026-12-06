# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner on Nemotron-H: per-layer attention and Mamba2 replication.

Layered on the Nemotron-H pull request (`models.nemotron_h`): under
VLLM_KNAPSACK_PLAN its attention layers ask the plan (kind `nemotronh_attn`).
A replicated layer keeps whole qkv/o projections and holds its KV as TP-rank
head groups (`<prefix>.attn.g<i>`), so the KV manager only sees more layers of
the plain-TP spec. Mamba2 mixers likewise (kind `nemotronh_mamba`): whole
in_proj/out_proj, state as TP-rank sub-layers `<prefix>.g<i>`.

This feature also serves the planner modules in their newer version (KV and
state costs, hybrid KV grouping, head-group split); it is applied after
`models.dsa_auto`, so its copies are the ones imported.

The probe cuts a model through top-level config keys: checkpoints without a
top-level `num_hidden_layers` (e.g. the Nemotron 3.5 Super VL `llm_config`)
are not probed, and the plan models the gains.

The transplant replaces `NemotronHModel.__init__` with a plain setattr, which
drops vLLM's support_torch_compile wrapper around it (the model then fails at
its first forward); this module puts the wrapper back around the PR's version.
"""

import os
from typing import Any

from vllm_knapsack_weight_replication import _patching, _transplant
from vllm_knapsack_weight_replication.upstream.nemotronh_auto import manifest

FLAG = "VLLM_KNAPSACK_PLAN"
_PLANNER = "vllm.model_executor.layers.tp_replication_planner"


def probe_cannot_cut(model: str, revision: str | None = None) -> bool:
    """A Nemotron-H checkpoint the probe's hf_overrides cannot cut."""
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    try:
        config = get_hf_file_to_dict("config.json", model, revision) or {}
    except Exception:
        return False
    nemotron_h = str(config.get("model_type", "")).startswith("nemotron_h") or any(
        str(a).startswith("NemotronH") for a in config.get("architectures") or ()
    )
    return nemotron_h and "num_hidden_layers" not in config


def _no_probe(original: Any) -> Any:
    def cmd(args):
        model = getattr(args, "model_tag", None) or getattr(args, "model", None)
        if (
            os.getenv(FLAG, "").strip() == "auto"
            and os.getenv("VLLM_KNAPSACK_PROBE", "0") not in ("", "0")
            and model
            and probe_cannot_cut(str(model), getattr(args, "revision", None))
        ):
            from vllm.logger import init_logger

            init_logger(_PLANNER).info(
                "TP replication: the probe cannot cut this Nemotron-H config "
                "(no top-level num_hidden_layers); skipped, the plan models the "
                "gains."
            )
            os.environ["VLLM_KNAPSACK_PROBE"] = "0"
        return original(args)

    return cmd


def _wrap_serve(mod: Any) -> None:
    _patching.require(mod.__name__, "ServeSubcommand.cmd")
    cls = mod.ServeSubcommand
    wrapped = _patching._wrap(cls.__dict__["cmd"].__func__, _no_probe)
    if wrapped is not None:
        cls.cmd = staticmethod(wrapped)


_MODEL = "vllm.model_executor.models.nemotron_h"
_wrapper: dict = {}


def _keep_wrapper(mod: Any) -> None:
    """Before any transplant: hold NemotronHModel's support_torch_compile
    __init__ wrapper, whose closure cell `old_init` calls the original."""
    init = mod.NemotronHModel.__dict__.get("__init__")
    code = getattr(init, "__code__", None)
    if code is not None and "old_init" in code.co_freevars:
        _wrapper["init"] = init


def _restore_wrapper(mod: Any) -> None:
    """After the transplants: the PR's __init__ goes beneath the wrapper again,
    which a plain setattr replaced (no do_not_compile, no compilation)."""
    init = _wrapper.get("init")
    current = mod.NemotronHModel.__dict__.get("__init__")
    if init is None or current is init:
        return
    code = init.__code__
    init.__closure__[code.co_freevars.index("old_init")].cell_contents = current
    mod.NemotronHModel.__init__ = init


def apply() -> None:
    # First in line for the module, ahead of models.nemotron_h's transplant.
    _transplant._install_finder()
    _transplant._finder.after.setdefault(_MODEL, []).insert(0, _keep_wrapper)
    _transplant.apply_manifest(manifest, FLAG)
    _transplant.after_import(_MODEL, _restore_wrapper)
    # Registered after models.dsa_auto's: runs before its probe launch.
    _transplant.after_import("vllm.entrypoints.cli.serve", _wrap_serve)
