# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm-project/vllm#67285 (VLLM_KNAPSACK_QWEN3_5_FFN) as patches.

`qwen3_5_replicate` is the PR's file, exposed as
`vllm.model_executor.models.qwen3_5_replicate`. The PR's edits to the generic and
the CUDA Qwen3.5 models become, in each model module:
- the dense MLP class builds with disable_tp=True (whole MLP, no all-reduce), or
  per layer under VLLM_KNAPSACK_PLAN (`qwen3_5_replicate.replicate_ffn`);
- Qwen3_5Model.__init__ runs `setup_replicated_ffn` first (checks, synced autotune,
  deterministic Inductor);
- the CUDA decoder layer marks its MLP output as complete (no fused all-reduce).
"""

import functools

from vllm_knapsack_weight_replication import _envs, _patching
from vllm_knapsack_weight_replication.models import qwen3_5_replicate

FLAG = "VLLM_KNAPSACK_QWEN3_5_FFN"
_MODULES = (
    "vllm.model_executor.models.qwen3_5",
    "vllm.models.qwen3_5.nvidia.model",
)


def _replicating(mlp_cls: type) -> type:
    if getattr(mlp_cls, "_vllm_knapsack_mlp", False):
        return mlp_cls

    class ReplicatedMLP(mlp_cls):
        _vllm_knapsack_mlp = True

        def __init__(self, *args, **kwargs):
            replicate = _envs.get(FLAG)
            if _envs.get("VLLM_KNAPSACK_PLAN").strip():
                from vllm.config import get_current_vllm_config
                from vllm.model_executor.models.utils import extract_layer_index

                # The plan decides this layer (see qwen3_5_replicate).
                replicate = qwen3_5_replicate.replicate_ffn(
                    extract_layer_index(kwargs["prefix"]), get_current_vllm_config()
                )
            if replicate:
                # Whole MLP on every rank: its output is complete, no all-reduce.
                kwargs["disable_tp"] = True
            super().__init__(*args, **kwargs)
            self._vllm_knapsack_replicated = replicate

    ReplicatedMLP.__name__ = mlp_cls.__name__
    ReplicatedMLP.__qualname__ = mlp_cls.__qualname__
    return ReplicatedMLP


def _setup_first(original):
    @functools.wraps(original)
    def __init__(self, *args, vllm_config, **kwargs):
        if _envs.get(FLAG):
            qwen3_5_replicate.setup_replicated_ffn(
                vllm_config.model_config.hf_text_config, vllm_config.parallel_config
            )
        original(self, *args, vllm_config=vllm_config, **kwargs)

    return __init__


def _complete_mlp_output(original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if getattr(self.mlp, "_vllm_knapsack_replicated", False):
            # As in the PR, whose input norm is built after this flag.
            self.mlp_output_is_partial = False
            self.input_layernorm.reduce_inputs = False

    return __init__


def apply() -> None:
    _patching.alias_module(
        "vllm.model_executor.models.qwen3_5_replicate", qwen3_5_replicate
    )
    for name in _MODULES:
        mod = _patching.optional(name)
        if mod is None:
            continue
        for attr in ("Qwen3NextMLP", "Qwen3_5Model", "Qwen3_5DecoderLayer"):
            if not hasattr(mod, attr):
                raise _patching.HookPointMissing(
                    f"vllm-knapsack-weight-replication: {name} has no {attr}; "
                    "this vLLM version is not supported for VLLM_KNAPSACK_QWEN3_5_FFN."
                )
        mod.Qwen3NextMLP = _replicating(mod.Qwen3NextMLP)
        _patching.wrap_method(mod.Qwen3_5Model, "__init__", _setup_first)
        if "mlp_output_is_partial" in _source(mod.Qwen3_5DecoderLayer.__init__):
            _patching.wrap_method(
                mod.Qwen3_5DecoderLayer, "__init__", _complete_mlp_output
            )


def _source(fn) -> str:
    import inspect

    try:
        return inspect.getsource(inspect.unwrap(fn))
    except (OSError, TypeError):
        return ""
