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
layer through the split. The manifest also serves the planner modules, newer
than `models.dsa_auto`'s, so it is applied after it.

The probe does not cut MiniMax-M3 to a few layers yet (its decoder config sits in
`text_config`), so `vllm serve` skips it for MiniMax-M3 and the gains are modeled.
"""

import os
from typing import Any

from vllm_knapsack_weight_replication import _patching, _transplant
from vllm_knapsack_weight_replication.upstream.minimax_m3_auto import manifest

FLAG = "VLLM_KNAPSACK_PLAN"
KIND = "minimax_attn"
# 0.5.2's kind; "all" meant every layer (more than any MiniMax-M3 has).
OLD_KIND, ALL = "minimax_m3_attn", "0-4095"
_PLANNER = "vllm.model_executor.layers.tp_replication_planner"


def is_minimax_m3(model: str, revision: str | None = None) -> bool:
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    try:
        config = get_hf_file_to_dict("config.json", model, revision) or {}
    except Exception:
        return False
    return str(config.get("model_type", "")).startswith("minimax_m3") or any(
        str(a).startswith("MiniMaxM3") for a in config.get("architectures") or ()
    )


def _no_probe(original: Any) -> Any:
    def cmd(args):
        model = getattr(args, "model_tag", None) or getattr(args, "model", None)
        if (
            os.getenv(FLAG, "").strip() == "auto"
            and os.getenv("VLLM_KNAPSACK_PROBE", "0") not in ("", "0")
            and model
            and is_minimax_m3(str(model), getattr(args, "revision", None))
        ):
            from vllm.logger import init_logger

            init_logger(_PLANNER).info(
                "TP replication: the probe does not cut MiniMax-M3 yet; "
                "skipped, the plan models the gains."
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
    # Registered after models.dsa_auto's: runs before its probe launch.
    _transplant.after_import("vllm.entrypoints.cli.serve", _wrap_serve)
