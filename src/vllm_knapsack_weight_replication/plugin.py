# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM general plugin: applies the TP-replication pull requests as patches.

vLLM loads general plugins in every process, so the patches reach the workers. The
plugin does nothing unless one of its switches is set, and it steps aside for each
feature the installed vLLM already ships (the upstream pull requests merged).
"""

import importlib.util
import sys

from vllm.logger import init_logger

from vllm_knapsack_weight_replication import _envs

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
    # The online planner (per-layer plans); not an upstream pull request.
    # dsa_auto serves the planner modules, so it goes first.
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
    # of models.minimax_m3. It serves newer planner modules, so after dsa_auto.
    (
        "VLLM_KNAPSACK_PLAN",
        "vllm.model_executor.layers.tp_replication_planner",
        "models.minimax_m3_auto",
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
    # Its model code extends the DSA and DeepSeek-V4.1 pull requests'.
    "VLLM_KNAPSACK_PLAN": (
        "autotune_patch",
        "topk_patch",
        "models.dsa",
        "models.deepseek_v41",
    ),
}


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
    # String switches (GLM5NEXT_MIXER) are off at "0", like the PR reads them.
    return bool(value) and value != "0"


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
    for patch in patches:
        _import(f"vllm_knapsack_weight_replication.{patch}").apply()
    if patches:
        logger.info("vllm-knapsack-weight-replication applied: %s", ", ".join(patches))
