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
    "VLLM_KNAPSACK_QWEN3_5_FFN": _flag("VLLM_KNAPSACK_QWEN3_5_FFN"),
    # vllm-project/vllm#66867: DSA models (DeepSeek-V3.2, GLM-5.x) keep every
    # sparse-MLA layer whole on each TP rank; MoE/MLP stay tensor-parallel.
    "VLLM_KNAPSACK_DSA_ATTN": _flag("VLLM_KNAPSACK_DSA_ATTN"),
    # With VLLM_KNAPSACK_DSA_ATTN, steps with fewer tokens than this run the
    # attention head-sharded on slices of the replicated weights, then all-reduce.
    "VLLM_KNAPSACK_DSA_ATTN_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_KNAPSACK_DSA_ATTN_MIN_TOKENS", "0")
    ),
    # vllm-project/vllm#66869: DeepSeek-V4.1 keeps every attention layer whole on
    # each TP rank; MoE stays tensor-parallel.
    "VLLM_KNAPSACK_DSV41_MIXER": _flag("VLLM_KNAPSACK_DSV41_MIXER"),
    # vllm-project/vllm#66378: MiniMax-M3 keeps every attention layer whole on each
    # TP rank; MoE stays tensor-parallel.
    "VLLM_KNAPSACK_MINIMAX_M3_ATTN": _flag("VLLM_KNAPSACK_MINIMAX_M3_ATTN"),
    # vllm-project/vllm#66868: GLM-5.x-Next keeps its mixers whole on each TP rank;
    # "1"/"all", "mla" or "kda". MoE/MLP stay tensor-parallel.
    "VLLM_KNAPSACK_GLM5NEXT_MIXER": lambda: os.getenv(
        "VLLM_KNAPSACK_GLM5NEXT_MIXER", "0"
    ).lower(),
    # Startup fails if the replication plan leaves fewer KV tokens than this (0: no
    # minimum). Read by the GLM-5.x-Next port so far.
    "VLLM_KNAPSACK_MIN_KV_TOKENS": lambda: int(
        os.getenv("VLLM_KNAPSACK_MIN_KV_TOKENS", "0")
    ),
    # vllm-project/vllm#66870: Qwen4Exp keeps every mixer (GDN and QSA) whole.
    "VLLM_KNAPSACK_QWEN4EXP_MIXER": _flag("VLLM_KNAPSACK_QWEN4EXP_MIXER"),
    # vllm-project/vllm#66871: Muse Spark keeps every attention layer whole.
    "VLLM_KNAPSACK_MUSE_SPARK_ATTN": _flag("VLLM_KNAPSACK_MUSE_SPARK_ATTN"),
    # Ergo (amazon-fmr-ergo image only) keeps every attention layer whole on each
    # TP rank; MoE/MLP stay tensor-parallel. No upstream pull request.
    "VLLM_KNAPSACK_ERGO_ATTN": _flag("VLLM_KNAPSACK_ERGO_ATTN"),
    # Inkling 2 (vLLM 0.35.0) keeps every attention layer whole on each TP rank;
    # the MoE stays expert-parallel. No upstream pull request.
    "VLLM_KNAPSACK_INKLING2_ATTN": _flag("VLLM_KNAPSACK_INKLING2_ATTN"),
    # vllm-project/vllm#66872: Nemotron-H keeps every mixer (Mamba2, attention) whole.
    # Under VLLM_KNAPSACK_PLAN it keeps only the Mamba2 mixers; attention follows
    # the plan.
    "VLLM_KNAPSACK_NEMOTRON_H_MIXER": _flag("VLLM_KNAPSACK_NEMOTRON_H_MIXER"),
    # Per-layer replication (online planner: DSA, DeepSeek-V4.1, GLM-5.x-Next
    # MLA, dense Qwen3.5 MLP, MiniMax-M3 and Nemotron-H attention): "auto" picks
    # from the probe and the memory budget; "kind:0-3,7;..." names the layers;
    # "none" turns the plugin off. Unset: "auto" with the default guards
    # (_defaults), or the switches if one is set; set but empty: the switches.
    "VLLM_KNAPSACK_PLAN": lambda: _plan(),
    # `vllm serve` first runs the probe unless a result for the same arguments
    # exists (single node). The result is the JSON the "auto" plan reads.
    "VLLM_KNAPSACK_PROBE": lambda: bool(int(os.getenv("VLLM_KNAPSACK_PROBE", "0"))),
    "VLLM_KNAPSACK_PROBE_RESULT": lambda: os.getenv("VLLM_KNAPSACK_PROBE_RESULT", ""),
    # Load the "auto" plan sizes memory and weighs gains for: sessions whose KV
    # stays resident, tokens per session (0: max_model_len), decode batch, a
    # typical request's new prompt and output tokens, and the mean accepted
    # draft tokens per verify step. Without sessions, a fixed budget in GiB.
    # Under the default plan, unset, they follow the server (see _load_default).
    "VLLM_KNAPSACK_SESSIONS": lambda: _load("VLLM_KNAPSACK_SESSIONS", 0),
    "VLLM_KNAPSACK_SESSION_TOKENS": lambda: _load("VLLM_KNAPSACK_SESSION_TOKENS", 0),
    "VLLM_KNAPSACK_DECODE_BS": lambda: _load("VLLM_KNAPSACK_DECODE_BS", 1),
    "VLLM_KNAPSACK_ISL": lambda: int(os.getenv("VLLM_KNAPSACK_ISL", "0")),
    "VLLM_KNAPSACK_OSL": lambda: int(os.getenv("VLLM_KNAPSACK_OSL", "0")),
    "VLLM_KNAPSACK_SPEC_ACCEPT": lambda: float(
        os.getenv("VLLM_KNAPSACK_SPEC_ACCEPT", "0")
    ),
    "VLLM_KNAPSACK_BUDGET_GIB": lambda: float(
        os.getenv("VLLM_KNAPSACK_BUDGET_GIB", "0")
    ),
    # An explicit VLLM_KNAPSACK_PLAN that does not fit the budget stops the start
    # with an error; this starts it anyway (with a warning).
    "VLLM_KNAPSACK_ALLOW_OVERSIZED_PLAN": _flag("VLLM_KNAPSACK_ALLOW_OVERSIZED_PLAN"),
    # Host RAM per rank for idle sessions' KV (e.g. vLLM's KV offloading).
    "VLLM_KNAPSACK_KV_OFFLOAD_GIB": lambda: float(
        os.getenv("VLLM_KNAPSACK_KV_OFFLOAD_GIB", "0")
    ),
}


# The per-model switches: setting one keeps the pre-0.6 behaviour (no default plan).
SWITCHES = tuple(
    n
    for n in FLAGS
    if n.startswith("VLLM_KNAPSACK_") and n.endswith(("_ATTN", "_MIXER", "_FFN"))
)


def default_plan() -> bool:
    """No VLLM_KNAPSACK_PLAN and no per-model switch: the plugin plans by default."""
    # Set, even empty (pre-0.6 "switches only"), it is the user's choice.
    if os.getenv("VLLM_KNAPSACK_PLAN") is not None:
        return False
    return not any(
        os.getenv(n, "0").strip().lower() not in ("", "0", "false") for n in SWITCHES
    )


def _plan() -> str:
    plan = os.getenv("VLLM_KNAPSACK_PLAN", "").strip()
    if plan.lower() == "none":
        return "none"
    return plan or ("auto" if default_plan() else "")


# Session tokens the default plan keeps KV for, when max_model_len is longer.
DEFAULT_SESSION_TOKENS = 4096


def _load(name: str, fallback: int) -> int:
    value = os.getenv(name)
    if value is not None and value.strip():
        return int(value)
    default = _load_default(name)
    return fallback if default is None else default


def _load_default(name: str) -> int | None:
    """The load the default plan assumes, from the server being built: decode
    batch and resident sessions = --max-num-seqs, each of min(--max-model-len,
    DEFAULT_SESSION_TOKENS) tokens. A declared SESSIONS or BUDGET_GIB keeps the
    sessions' own defaults. None: no default plan, or no config being built."""
    if not default_plan():
        return None
    try:
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
    except ImportError:
        return None
    if config is None or config.scheduler_config is None:
        return None
    seqs = config.scheduler_config.max_num_seqs
    if name == "VLLM_KNAPSACK_DECODE_BS":
        return seqs
    declared = os.getenv("VLLM_KNAPSACK_SESSIONS", "").strip() not in ("", "0") or (
        float(os.getenv("VLLM_KNAPSACK_BUDGET_GIB", "0") or 0) > 0
    )
    if declared:
        return None
    if name == "VLLM_KNAPSACK_SESSIONS":
        return seqs
    return min(config.model_config.max_model_len, DEFAULT_SESSION_TOKENS)


def get(name: str) -> Any:
    return FLAGS[name]()


def register() -> list[str]:
    """Add the flags vLLM does not define yet; return the names vLLM already had."""
    import vllm.envs as envs

    shipped = [n for n in FLAGS if n in envs.environment_variables]
    for name, read in FLAGS.items():
        envs.environment_variables.setdefault(name, read)
    return shipped
