# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM general plugin: applies the TP-replication pull requests as patches.

vLLM loads general plugins in every process, so the patches reach the workers. With
no switch set it plans by default (VLLM_KNAPSACK_PLAN=auto with the guards in
`_defaults`); VLLM_KNAPSACK_PLAN=none turns it off. It steps aside for each feature
the installed vLLM already ships (the upstream pull requests merged).
"""

import importlib.util
import sys

from vllm.logger import init_logger

from vllm_knapsack_weight_replication import _envs, _served
from vllm_knapsack_weight_replication._patching import HookPointMissing

logger = init_logger("vllm.knapsack")
_applied = False

# Switch -> (upstream module whose presence means vLLM ships it, patch module).
_FEATURES = (
    (
        "VLLM_TRITON_SYNC_AUTOTUNE_TP",
        "vllm.triton_utils.tp_synced_autotune",
        "autotune_patch",
    ),
    (
        "VLLM_DETERMINISTIC_SPARSE_TOPK",
        "vllm.model_executor.layers.canonical_topk",
        "topk_patch",
    ),
    (
        "VLLM_KNAPSACK_QWEN3_5_FFN",
        "vllm.model_executor.models.qwen3_5_replicate",
        "models.qwen3_5",
    ),
    # No new upstream module: the flag in vllm.envs means vLLM ships the PR.
    ("VLLM_KNAPSACK_DSA_ATTN", "envs:VLLM_KNAPSACK_DSA_ATTN", "models.dsa"),
    (
        "VLLM_KNAPSACK_DSV41_MIXER",
        "envs:VLLM_KNAPSACK_DSV41_MIXER",
        "models.deepseek_v41",
    ),
    (
        "VLLM_KNAPSACK_MINIMAX_M3_ATTN",
        "vllm.models.minimax_m3.common.replicate",
        "models.minimax_m3",
    ),
    (
        "VLLM_KNAPSACK_GLM5NEXT_MIXER",
        "envs:VLLM_KNAPSACK_GLM5NEXT_MIXER",
        "models.glm5next",
    ),
    (
        "VLLM_KNAPSACK_QWEN4EXP_MIXER",
        "envs:VLLM_KNAPSACK_QWEN4EXP_MIXER",
        "models.qwen4exp",
    ),
    (
        "VLLM_KNAPSACK_MUSE_SPARK_ATTN",
        "envs:VLLM_KNAPSACK_MUSE_SPARK_ATTN",
        "models.muse_spark",
    ),
    (
        "VLLM_KNAPSACK_NEMOTRON_H_MIXER",
        "envs:VLLM_KNAPSACK_NEMOTRON_H_MIXER",
        "models.nemotron_h",
    ),
    ("VLLM_KNAPSACK_ERGO_ATTN", "envs:VLLM_KNAPSACK_ERGO_ATTN", "models.ergo"),
    (
        "VLLM_KNAPSACK_INKLING2_ATTN",
        "envs:VLLM_KNAPSACK_INKLING2_ATTN",
        "models.inkling2",
    ),
    # The online planner (per-layer plans); not an upstream pull request.
    # models.planner serves the one planner copy, so it goes first.
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.planner",
    ),
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.dsa_auto",
    ),
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.dsv41_auto",
    ),
    # MiniMax-M3 per layer: the pull request plus the head-group split, in place
    # of models.minimax_m3.
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.minimax_m3_auto",
    ),
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.glm5next_auto",
    ),
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.qwen35_auto",
    ),
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.nemotronh_auto",
    ),
)

# Patches that carry another one's changes in full and replace it.
_SUPERSEDES = {"models.minimax_m3_auto": ("models.minimax_m3",)}

# What each replication switch needs underneath it (the PRs are stacked).
_NEEDS = {
    "VLLM_KNAPSACK_QWEN3_5_FFN": ("autotune_patch",),
    "VLLM_KNAPSACK_DSA_ATTN": ("autotune_patch", "topk_patch"),
    "VLLM_KNAPSACK_DSV41_MIXER": ("autotune_patch", "topk_patch"),
    "VLLM_KNAPSACK_MINIMAX_M3_ATTN": ("autotune_patch",),
    "VLLM_KNAPSACK_GLM5NEXT_MIXER": ("autotune_patch", "topk_patch"),
    "VLLM_KNAPSACK_QWEN4EXP_MIXER": ("autotune_patch", "topk_patch"),
    "VLLM_KNAPSACK_MUSE_SPARK_ATTN": ("autotune_patch",),
    "VLLM_KNAPSACK_NEMOTRON_H_MIXER": ("autotune_patch",),
    "VLLM_KNAPSACK_ERGO_ATTN": ("autotune_patch",),
    "VLLM_KNAPSACK_INKLING2_ATTN": ("autotune_patch",),
    # Its model code extends the DSA, DeepSeek-V4.1, GLM-5.x-Next, Qwen3.5 and
    # Nemotron-H PRs' (minimax_m3_auto carries the MiniMax-M3 PR itself).
    "VLLM_KNAPSACK_PLAN": (
        "autotune_patch",
        "topk_patch",
        "models.qwen3_5",
        "models.dsa",
        "models.deepseek_v41",
        "models.glm5next",
        "models.nemotron_h",
    ),
}


# Model patches the plan installs for every model: (their model packages, the
# switch naming that model). See `_served`: fatal only when serving that model.
_QWEN3_5 = ("vllm.models.qwen3_5", "vllm.model_executor.models.qwen3_5")
_NEMOTRON_H = ("vllm.model_executor.models.nemotron_h",)
_MODELS = {
    "models.qwen3_5": (_QWEN3_5, "VLLM_KNAPSACK_QWEN3_5_FFN"),
    "models.qwen35_auto": (_QWEN3_5, "VLLM_KNAPSACK_QWEN3_5_FFN"),
    "models.dsa": (("vllm.models.deepseek_v32",), "VLLM_KNAPSACK_DSA_ATTN"),
    "models.dsa_auto": (("vllm.models.deepseek_v32",), "VLLM_KNAPSACK_DSA_ATTN"),
    "models.deepseek_v41": (("vllm.models.deepseek_v41",), "VLLM_KNAPSACK_DSV41_MIXER"),
    "models.dsv41_auto": (("vllm.models.deepseek_v41",), "VLLM_KNAPSACK_DSV41_MIXER"),
    "models.minimax_m3": (("vllm.models.minimax_m3",), "VLLM_KNAPSACK_MINIMAX_M3_ATTN"),
    "models.minimax_m3_auto": (
        ("vllm.models.minimax_m3",),
        "VLLM_KNAPSACK_MINIMAX_M3_ATTN",
    ),
    "models.glm5next": (("vllm.models.glm5next",), "VLLM_KNAPSACK_GLM5NEXT_MIXER"),
    "models.glm5next_auto": (
        ("vllm.models.glm5next",),
        "VLLM_KNAPSACK_GLM5NEXT_MIXER",
    ),
    "models.nemotron_h": (_NEMOTRON_H, "VLLM_KNAPSACK_NEMOTRON_H_MIXER"),
    "models.nemotronh_auto": (_NEMOTRON_H, "VLLM_KNAPSACK_NEMOTRON_H_MIXER"),
}


def _lenient_packages(patch: str) -> tuple[str, ...] | None:
    """The model packages of a patch only the plan asked for; None: strict."""
    if not _on(_envs.FLAGS["VLLM_KNAPSACK_PLAN"]().strip()) or patch not in _MODELS:
        return None
    packages, switch = _MODELS[patch]
    return None if _on(_envs.FLAGS[switch]()) else packages


def _ships(module: str) -> bool:
    if module.startswith("envs:"):
        import vllm.envs as envs

        return module[5:] in envs.environment_variables
    loaded = sys.modules.get(module)
    if loaded is not None:
        # Our own alias (a second load in this process) is not vLLM's.
        return not loaded.__name__.startswith("vllm_knapsack_weight_replication")
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def _on(value: object) -> bool:
    # String switches (GLM5NEXT_MIXER) are off at "0", like the PR reads them;
    # VLLM_KNAPSACK_PLAN is off at "none".
    return bool(value) and value not in ("0", "none")


_import = importlib.import_module


def register() -> None:
    global _applied
    if _applied:
        return
    wanted = [f for f in _FEATURES if _on(_envs.FLAGS[f[0]]())]
    if not wanted:
        return
    _applied = True
    shipped = {flag for flag, upstream, _ in wanted if _ships(upstream)}
    _envs.register()
    patches: list[str] = []
    for flag, upstream, patch in wanted:
        if flag in shipped:
            logger.info("vLLM ships %s; the plugin leaves it alone", flag)
            continue
        for need in _NEEDS.get(flag, ()):
            if need not in patches:
                patches.append(need)
        if patch not in patches:
            patches.append(patch)
    for patch, replaced in _SUPERSEDES.items():
        if patch in patches:
            patches = [p for p in patches if p not in replaced]
    # The base patches are cheap and only take effect under their own switch, so a
    # replication switch can install them (as the PR's model code does).
    lenient = {p: _lenient_packages(p) for p in patches}
    if any(lenient.values()):
        _served.install()
    by_default = _envs.default_plan()
    for patch in patches:
        packages = lenient[patch]
        with _served.lenient(packages):
            try:
                _import(f"vllm_knapsack_weight_replication.{patch}").apply()
            except HookPointMissing as err:
                if packages is None:
                    if not by_default:
                        raise
                    # Nobody asked for replication: an unsupported vLLM runs plain.
                    logger.warning(
                        "%s vllm-knapsack-weight-replication stays off for this vLLM "
                        "(no VLLM_KNAPSACK_* set; the patches applied so far are "
                        "no-ops without a plan).",
                        err,
                    )
                    patches = patches[: patches.index(patch)]
                    break
                _served.handle(packages, err)
    if patches:
        _log_when_configured(
            "vllm-knapsack-weight-replication applied: %s", ", ".join(patches)
        )


def _log_when_configured(msg: str, *args: object) -> None:
    """Log now if vLLM's logging is set up, else right after it is: vLLM 0.35
    configures it after loading plugins in some processes, dropping INFO lines."""
    import logging

    if logging.getLogger("vllm").handlers or logging.getLogger().handlers:
        logger.info(msg, *args)
        return
    import vllm.logger as vllm_logger

    configure = getattr(vllm_logger, "_configure_vllm_root_logger", None)
    if configure is None:
        logger.info(msg, *args)
        return

    def _configure_vllm_root_logger(*a, **k):
        out = configure(*a, **k)
        vllm_logger._configure_vllm_root_logger = configure
        logger.info(msg, *args)
        return out

    vllm_logger._configure_vllm_root_logger = _configure_vllm_root_logger
