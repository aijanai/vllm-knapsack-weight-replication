# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner on dense Qwen3.5: per-layer MLP replication.

Layered on the Qwen3.5 pull request's wrappers (`models.qwen3_5`), whose MLP
class already asks `qwen3_5_replicate.replicate_ffn` under a plan. The logic is
in that file (the PR's own, from amassidda/tp-auto-pkg-qwen35); these wrappers
stand in for its few call sites in the model files:
- the first decoder layer of each PP stage offers the later MLPs to the planner
  (MTP layers, built outside the model, do not);
- in the CUDA model, which defers each MLP's all-reduce to the next input norm,
  the norms, the final norm and the aux hidden-state captures follow each
  layer's own MLP instead of assuming every layer alike.
The planner modules come from `models.planner`, applied before this one.
"""

import functools

from vllm_knapsack_weight_replication import _patching
from vllm_knapsack_weight_replication.models import qwen3_5, qwen3_5_replicate

_CUDA = "vllm.models.qwen3_5.nvidia.model"


# Qwen3_5Model.__init__ calls in progress: MTP layers are built outside them.
_building_model = 0


def _in_model_build(original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        global _building_model
        _building_model += 1
        try:
            original(self, *args, **kwargs)
        finally:
            _building_model -= 1

    return __init__


def _plan_after_first_layer(original):
    @functools.wraps(original)
    def __init__(self, vllm_config, *args, **kwargs):
        original(self, vllm_config, *args, **kwargs)
        if not _building_model:
            return
        from vllm.distributed import get_pp_group
        from vllm.distributed.utils import get_pp_indices

        config = vllm_config.model_config.hf_text_config
        pp = get_pp_group()
        start, end = get_pp_indices(
            config.num_hidden_layers, pp.rank_in_group, pp.world_size
        )
        if self.layer_idx == start:
            qwen3_5_replicate.plan_ffn_replication(vllm_config, self, start, end)
            prefix = kwargs.get("prefix") or (args[1] if len(args) > 1 else "")
            if prefix:
                from vllm.model_executor.layers import tp_replication_planner

                # Planned whole: build this layer again, its MLP replicated.
                tp_replication_planner.rebuild_first_if_planned(
                    vllm_config,
                    self,
                    "qwen35_ffn",
                    prefix,
                    lambda: original(self, vllm_config, *args, **kwargs),
                )

    return __init__


def _chain_partials(original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        stage = list(self.layers[self.start_layer : self.end_layer])
        self._vllm_knapsack_partial = qwen3_5_replicate.chain_partial_outputs(stage)
        self.mlp_output_is_partial = stage[-1].mlp_output_is_partial

    return __init__


def _per_layer_capture(original):
    @functools.wraps(original)
    def _maybe_add_hidden_state(self, aux, layer_idx, hidden_states, residual):
        partial = getattr(self, "_vllm_knapsack_partial", None)
        if partial is None:
            return original(self, aux, layer_idx, hidden_states, residual)
        # The original reads the model-wide flag: give it this capture's layer.
        last = self.mlp_output_is_partial
        self.mlp_output_is_partial = layer_idx in partial
        try:
            return original(self, aux, layer_idx, hidden_states, residual)
        finally:
            self.mlp_output_is_partial = last

    return _maybe_add_hidden_state


def apply() -> None:
    qwen3_5.apply()
    for name in qwen3_5._MODULES:
        mod = _patching.optional(name)
        if mod is None:
            continue
        _patching.wrap_method(
            mod.Qwen3_5DecoderLayer, "__init__", _plan_after_first_layer
        )
        _patching.wrap_method(mod.Qwen3_5Model, "__init__", _in_model_build)
        if name == _CUDA:
            _patching.require(name, "Qwen3_5Model._maybe_add_hidden_state")
            _patching.wrap_method(mod.Qwen3_5Model, "__init__", _chain_partials)
            _patching.wrap_method(
                mod.Qwen3_5Model, "_maybe_add_hidden_state", _per_layer_capture
            )
