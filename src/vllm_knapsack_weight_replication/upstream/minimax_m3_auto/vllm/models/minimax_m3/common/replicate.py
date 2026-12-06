# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replicated attention for MiniMax-M3 (VLLM_KNAPSACK_MINIMAX_M3_ATTN, or the
VLLM_KNAPSACK_PLAN kind "minimax_attn" per layer).

A replicated layer keeps its projections whole on every TP rank, so no
all-reduce follows it, and runs attention as head groups (HeadGroupSplit): each
group's paged KV is a sub-layer "<attn>.g<i>" with a TP rank's KV heads, and
each kernel call takes a TP rank's query heads. KV manager, metadata builders
and kernels therefore see plain-TP shapes in every layer.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.tp_replication import HeadGroupSplit
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

# Block kind of a MiniMax-M3 attention layer in VLLM_KNAPSACK_PLAN.
KIND = "minimax_attn"


def unsupported_layout(parallel_config: Any) -> str | None:
    """Why replicated attention cannot run with this layout, or None.

    Expert and context parallelism turn the TP-synced Triton autotune off, so
    replicated attention could drift across ranks there."""
    reasons = []
    if parallel_config.enable_expert_parallel:
        reasons.append("expert parallelism")
    if (
        parallel_config.decode_context_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
    ):
        reasons.append("decode/prefill context parallelism")
    return ", ".join(reasons) or None


def replication_requested() -> bool:
    """Whether any MiniMax-M3 attention layer may be replicated (before the
    plan is solved): the switch with no plan, else a plan naming this kind."""
    from vllm.model_executor.layers import tp_replication_planner as planner

    mode = planner.mode()
    if not mode:
        return envs.VLLM_KNAPSACK_MINIMAX_M3_ATTN
    if mode == "auto":
        return True
    spec = planner.parse_spec(mode)
    return bool(spec.get(KIND) or spec.get("*"))


@dataclass(frozen=True)
class AttentionSplit:
    """Head groups of a replicated layer, and the TP-rank calls in each.

    `groups` sub-layers hold a TP rank's KV heads each. With more TP ranks than
    KV heads a group serves the `q_parts` ranks that share its KV head, so the
    attention kernel runs once per rank's query heads on the group's KV.
    """

    total_q_heads: int
    total_kv_heads: int
    tp_size: int

    def __post_init__(self):
        if self.total_q_heads % self.tp_size:
            raise ValueError(
                f"{self.total_q_heads} query heads do not shard over TP={self.tp_size}"
            )
        if self.tp_size > self.total_kv_heads and self.tp_size % self.total_kv_heads:
            raise ValueError(
                f"TP={self.tp_size} is not a multiple of {self.total_kv_heads} kv heads"
            )
        self.heads  # noqa: B018 (validates the group layout)

    @property
    def heads(self) -> HeadGroupSplit:
        return HeadGroupSplit(self.total_q_heads, self.total_kv_heads, self.tp_size)

    @property
    def groups(self) -> int:
        return self.heads.groups

    @property
    def rank_q_heads(self) -> int:
        return self.total_q_heads // self.tp_size

    @property
    def rank_kv_heads(self) -> int:
        return max(1, self.total_kv_heads // self.tp_size)

    @property
    def q_parts(self) -> int:
        """Kernel calls per group: the TP ranks that share its KV heads."""
        return self.heads.q_heads // self.rank_q_heads

    def q_part_slice(self, group: int, part: int, head_dim: int) -> slice:
        """Columns of the full q projection that call `part` of `group` reads."""
        n = self.rank_q_heads * head_dim
        start = (group * self.q_parts + part) * n
        return slice(start, start + n)


def qkv_head_rows(split: AttentionSplit, sparse: bool, replicated: bool) -> int:
    """Rows of a layer's q/k/v (+ index_q, index_k) projection, in heads.

    Plain TP: a rank's. Replicated: dense layers build it whole; sparse layers
    build one TP-shaped projection per group, each with the shared index_k head.
    """
    q, kv, tp = split.total_q_heads, split.total_kv_heads, split.tp_size
    if not replicated:
        kv_rank = split.rank_kv_heads
        return q // tp + 2 * kv_rank + ((kv_rank + 1) if sparse else 0)
    if not sparse:
        return q + 2 * kv
    return q + 3 * kv + split.groups


def attention_blocks(
    layer_ids: range,
    sparse_ids: set[int],
    split: AttentionSplit,
    qkv_bytes_per_head_row: float,
    o_proj_rank_bytes: int,
    main_kv_bytes_per_token: int,
    ar_bytes: int,
    sparse_window_tokens: int = 0,
    index_bytes_per_token: int = 0,
) -> list:
    """Planner blocks of `layer_ids`, sized from a plain-TP layer's shards.

    Extra weights: the q/k/v rows a replicated layer adds, plus o_proj whole.
    Extra KV: (kv_mult - 1) x a TP rank's main KV; the index keys, one shared
    vector per token, do not grow. A sparse layer's decode reads at most
    `sparse_window_tokens` of that KV (top-k blocks x block size), but every
    head group's indexer reads all index keys: g - 1 more reads per step.
    """
    from vllm.model_executor.layers.tp_replication_planner import Block

    kv_extra = round((split.heads.kv_mult - 1) * main_kv_bytes_per_token)
    o_extra = o_proj_rank_bytes * (split.tp_size - 1)
    blocks = []
    for i in layer_ids:
        sparse = i in sparse_ids
        rows = qkv_head_rows(split, sparse, True) - qkv_head_rows(split, sparse, False)
        extra = round(rows * qkv_bytes_per_head_row) + o_extra
        blocks.append(
            Block(
                KIND,
                i,
                extra,
                ar_bytes,
                kv_bytes_per_token=kv_extra,
                kv_read_tokens_cap=sparse_window_tokens if sparse else 0,
                read_bytes_per_token=(
                    (split.groups - 1) * index_bytes_per_token if sparse else 0
                ),
            )
        )
    return blocks


class HeadGroups(nn.Module):
    """Children g0..g{n-1}, one per head group of a replicated attention layer.

    Every checkpoint weight goes to every group, which keeps its own part of it
    (a q/k/v projection sharded as rank i of `groups`, or a group's KV scales).
    """

    def __init__(self, modules: list[nn.Module]) -> None:
        super().__init__()
        for i, module in enumerate(modules):
            self.add_module(f"g{i}", module)

    @property
    def groups(self) -> list[nn.Module]:
        return list(self.children())

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, weight in weights:
            for i, module in enumerate(self.groups):
                load = getattr(module, "load_weights", None)
                if callable(load):
                    names = list(load([(name, weight)]))
                else:
                    try:
                        param = module.get_parameter(name)
                    except AttributeError:
                        param = module.get_buffer(name)
                    getattr(param, "weight_loader", default_weight_loader)(
                        param, weight
                    )
                    names = [name]
                loaded.update(f"g{i}.{n}" for n in names)
        return loaded


# Attributes the sparse kernels read from the layer they serve.
SPARSE_LAYER_PROXIED = (
    "topk_indices_buffer",
    "impl",
    "_k_scale",
    "_v_scale",
    "_q_scale",
    "_k_scale_float",
    "_v_scale_float",
    "_q_scale_float",
)


class SparseKVGroup(nn.Module, AttentionLayerBase):
    """Paged KV of one head group of a replicated sparse attention layer.

    Registered as `<layer>.g<i>` with a TP rank's KV spec; the layer keeps the
    projections, the indexer and the scales (read through this object).
    """

    def __init__(self, layer: nn.Module, layer_name: str) -> None:
        super().__init__()
        self._layer = [layer]  # not a submodule
        self.layer_name = layer_name
        self.kv_cache = torch.tensor([])
        context = get_current_vllm_config().compilation_config.static_forward_context
        if layer_name in context:
            raise ValueError(f"Duplicate layer name: {layer_name}")
        context[layer_name] = self

    def __getattr__(self, name: str):
        if name in SPARSE_LAYER_PROXIED:
            return getattr(self._layer[0], name)
        return super().__getattr__(name)

    def get_attn_backend(self) -> type:
        return self._layer[0].attn_backend

    def get_kv_cache_config(self, vllm_config: Any) -> Any:
        return self._layer[0].get_kv_cache_config(vllm_config)
