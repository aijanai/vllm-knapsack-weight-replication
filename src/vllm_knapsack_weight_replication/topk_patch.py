# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#67044 (VLLM_DETERMINISTIC_SPARSE_TOPK) as patches.

The module is `canonical_topk` (the PR's file, unchanged), exposed as
`vllm.model_executor.layers.canonical_topk`. Where the PR edits call sites, this
wraps the top-k entry points instead, so every caller is covered:
- SparseIndexerTopk.forward (decode) and .forward_prefill canonicalize after the
  kernel (prefill only for rows that start at column 0, as in the PR);
- the exact kernels replace DeepSelect, whose BF16 ranking is not an exact top-k;
- the fused MQA top-k is off (it never materializes the scores);
- Qwen4Exp QSA `_topk` canonicalizes its block top-k.
"""

import functools
import inspect

from vllm.logger import init_logger

from vllm_knapsack_weight_replication import _patching, _transplant, canonical_topk
from vllm_knapsack_weight_replication.canonical_topk import (
    canonicalize_topk_,
    deterministic_sparse_topk,
)

logger = init_logger("vllm.knapsack.topk")


def _exact_backend(self) -> bool:
    """The PR's SparseIndexerTopk._apply_determinism: read the flag at call time."""
    deterministic = deterministic_sparse_topk()
    if deterministic and self._backend == "deep_select":
        logger.warning_once(
            "Deterministic sparse top-k: using the exact top-k kernels "
            "instead of sparse_indexer_topk_backend='deep_select'."
        )
        self._backend = "auto"
    return deterministic


def _decode(original):
    @functools.wraps(original)
    def forward(self, logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len):
        deterministic = _exact_backend(self)
        original(self, logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len)
        if deterministic:
            canonicalize_topk_(
                logits,
                topk_indices[:, :topk_tokens],
                self._row_ends(seq_lens, next_n, logits.shape[0]),
            )

    return forward


def _prefill(original):
    @functools.wraps(original)
    def forward_prefill(self, logits, row_starts, row_ends, topk_indices, topk_tokens):
        deterministic = _exact_backend(self)
        original(self, logits, row_starts, row_ends, topk_indices, topk_tokens)
        # Rows index their own columns [0, row_ends) only without row_starts.
        # The kernel fills the first topk_tokens slots; the destination can be
        # wider (GLM-5.x-Next's kpool prefill on Blackwell), uninitialized past them.
        if deterministic and row_starts is None:
            canonicalize_topk_(logits, topk_indices[:, :topk_tokens], row_ends)

    return forward_prefill


def _no_prefill_deep_select(original):
    """vLLM 94e09ea83c ranks prefill BF16 logits with DeepSelect outside
    forward_prefill, so nothing canonicalizes them: the flag takes FP32."""

    @functools.wraps(original)
    def prefill_takes_bf16_logits(self, *args, **kwargs):
        if _exact_backend(self):
            return False
        return original(self, *args, **kwargs)

    return prefill_takes_bf16_logits


def _checks_backend_first(original):
    @functools.wraps(original)
    def method(self, *args, **kwargs):
        _exact_backend(self)
        return original(self, *args, **kwargs)

    return method


def _no_fused_when_canonical(original):
    @functools.wraps(original)
    def use_fused_mqa_topk(*args, **kwargs):
        return original(*args, **kwargs) and not deterministic_sparse_topk()

    return use_fused_mqa_topk


def _qsa_topk(original):
    # Bound by name: v0.35.0 passes prefill= (and may pass others) as keywords.
    sig = inspect.signature(original)

    @functools.wraps(original)
    def _topk(*args, **kwargs):
        original(*args, **kwargs)
        if deterministic_sparse_topk():
            a = sig.bind(*args, **kwargs).arguments
            canonicalize_topk_(a["logits"], a["block_indices"], a["visible_blocks"])

    return _topk


def _refuse_deep_select() -> None:
    """Indexers copy kernel_config.sparse_indexer_topk_backend when built, and the
    sparse_attn_indexer op calls DeepSelect directly for it (the PR maps it to
    "auto" inside the op); here it is turned to "auto" before the model is built."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    kernel = getattr(config, "kernel_config", None)
    if kernel is not None and kernel.sparse_indexer_topk_backend == "deep_select":
        logger.warning(
            "Deterministic sparse top-k: sparse_indexer_topk_backend='deep_select' "
            "ranks BF16 approximations; using 'auto' (exact kernels) instead."
        )
        kernel.sparse_indexer_topk_backend = "auto"


def _require(original):
    @functools.wraps(original)
    def require_deterministic_sparse_topk(reason: str) -> None:
        original(reason)
        _refuse_deep_select()

    return require_deterministic_sparse_topk


def _check_at_init(original):
    @functools.wraps(original)
    def init_device(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if deterministic_sparse_topk():
            from vllm.config import set_current_vllm_config

            with set_current_vllm_config(self.vllm_config):
                _refuse_deep_select()
        return out

    return init_device


# Modules that import use_fused_mqa_topk by name.
_FUSED_USERS = (
    "vllm.model_executor.kernels.attention.dsa.fused_mqa_topk",
    "vllm.model_executor.layers.sparse_attn_indexer",
    "vllm.models.glm5next.nvidia.sparse_indexer",
)


def apply() -> None:
    _patching.alias_module("vllm.model_executor.layers.canonical_topk", canonical_topk)
    _patching.wrap_function(
        canonical_topk, "require_deterministic_sparse_topk", _require
    )
    gpu_worker = _patching.require("vllm.v1.worker.gpu_worker", "Worker.init_device")
    _patching.wrap_method(gpu_worker.Worker, "init_device", _check_at_init)
    topk = _patching.require(
        "vllm.model_executor.layers.indexer_topk",
        "SparseIndexerTopk.forward",
        "SparseIndexerTopk.forward_prefill",
        "SparseIndexerTopk._row_ends",
    )
    cls = topk.SparseIndexerTopk
    _patching.wrap_method(cls, "forward", _decode)
    _patching.wrap_method(cls, "forward_prefill", _prefill)
    for name in ("resolve_backend", "takes_bf16_logits", "resolve_prefill_backend"):
        if name in cls.__dict__:
            _patching.wrap_method(cls, name, _checks_backend_first)
    if "prefill_takes_bf16_logits" in cls.__dict__:
        _patching.wrap_method(cls, "prefill_takes_bf16_logits", _no_prefill_deep_select)
    # On import: loading a model's modules here would run its patches' checks.
    for name in _FUSED_USERS:
        _transplant.after_import(name, _wrap_fused_user)
    _transplant.after_import("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer", _wrap_qsa)


def _wrap_fused_user(mod) -> None:
    if hasattr(mod, "use_fused_mqa_topk"):
        _patching.wrap_function(mod, "use_fused_mqa_topk", _no_fused_when_canonical)


def _wrap_qsa(mod) -> None:
    if hasattr(mod, "_topk"):
        _patching.wrap_function(mod, "_topk", _qsa_topk)
