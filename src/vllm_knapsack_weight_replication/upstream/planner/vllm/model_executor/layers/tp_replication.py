# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup log for blocks that a replication switch builds whole on every TP rank,
and the head-group layout of replicated attention and state layers."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase

logger = init_logger(__name__)


def replicated_weight_bytes(block: nn.Module, skip: tuple[str, ...] = ()) -> int:
    """Bytes of the linear layers built whole (disable_tp) inside `block`.

    `skip` names layers that plain TP already keeps whole, so they cost nothing extra.
    """
    total = 0
    for name, module in block.named_modules():
        if not isinstance(module, LinearBase) or not module.disable_tp:
            continue
        if any(s in name for s in skip):
            continue
        total += sum(
            p.numel() * p.element_size() for p in module.parameters(recurse=False)
        )
    return total


_pending: list[tuple[str, list[nn.Module], tuple[str, ...], tuple[str, ...]]] = []


def log_tp_replication(
    what: str,
    layers: Iterable[nn.Module],
    attrs: tuple[str, ...],
    skip: tuple[str, ...] = (),
) -> None:
    """Queue a log line on what is replicated, in how many layers, and its cost.

    `attrs` names the replicated block in each decoder layer (e.g. "self_attn");
    layers without such a block, or with nothing built whole, are not counted.
    The line is emitted by `emit_tp_replication_logs` once the weights are loaded
    and processed, because processing can change their size (e.g. FP8 to BF16).
    """
    if get_tensor_model_parallel_world_size() > 1:
        _pending.append((what, list(layers), attrs, skip))


def emit_tp_replication_logs() -> None:
    """Log the queued replication lines with the final weight sizes."""
    tp_size = get_tensor_model_parallel_world_size()
    while _pending:
        what, layers, attrs, skip = _pending.pop(0)
        per_layer = [
            sum(
                replicated_weight_bytes(getattr(layer, a), skip)
                for a in attrs
                if isinstance(getattr(layer, a, None), nn.Module)
            )
            for layer in layers
        ]
        nbytes = sum(per_layer)
        logger.info(
            "TP replication: %s built whole on every rank in %d layers; %.2f GiB "
            "replicated, %.2f GiB more weights per rank than plain TP=%d.",
            what,
            sum(1 for b in per_layer if b),
            nbytes / 2**30,
            nbytes * (1 - 1 / tp_size) / 2**30,
            tp_size,
        )


@dataclass(frozen=True)
class HeadGroupSplit:
    """Layout of a replicated attention or state layer split into head groups.

    The layer keeps whole weights and runs its kernel once per group, each group
    holding a TP rank's kv heads (one when total_kv < tp, with the q heads of
    all ranks that share it), so every group's KV spec is a TP rank's.
    """

    total_q_heads: int
    total_kv_heads: int
    tp_size: int

    def __post_init__(self):
        if self.total_q_heads % self.total_kv_heads:
            raise ValueError("q heads must be a multiple of kv heads")
        if self.total_kv_heads % self.groups:
            raise ValueError(
                f"{self.total_kv_heads} kv heads do not split into {self.groups} "
                f"groups at TP={self.tp_size}"
            )

    @property
    def groups(self) -> int:
        return min(self.tp_size, self.total_kv_heads)

    @property
    def q_heads(self) -> int:
        """Query heads per group."""
        return self.total_q_heads // self.groups

    @property
    def kv_heads(self) -> int:
        """KV heads per group, a TP rank's."""
        return self.total_kv_heads // self.groups

    @property
    def kv_mult(self) -> float:
        """KV (or state) per rank replicated over plain TP."""
        return self.total_kv_heads / max(1, self.total_kv_heads // self.tp_size)

    def q_slice(self, i: int, head_dim: int) -> slice:
        """Group `i`'s part of the full q projection output (heads x head_dim)."""
        n = self.q_heads * head_dim
        return slice(i * n, (i + 1) * n)

    def kv_slice(self, i: int, head_dim: int) -> slice:
        """Group `i`'s part of the full k (or v) projection output."""
        n = self.kv_heads * head_dim
        return slice(i * n, (i + 1) * n)

    def qkv_slices(
        self, i: int, head_dim: int, v_head_dim: int | None = None
    ) -> tuple[slice, slice, slice]:
        """Group `i`'s q, k and v parts of a fused [q | k | v] projection output."""
        k, v = self.kv_slice(i, head_dim), self.kv_slice(i, v_head_dim or head_dim)
        k_off = self.total_q_heads * head_dim
        v_off = k_off + self.total_kv_heads * head_dim
        return (
            self.q_slice(i, head_dim),
            slice(k_off + k.start, k_off + k.stop),
            slice(v_off + v.start, v_off + v.stop),
        )


def group_prefixes(prefix: str, groups: int) -> list[str]:
    """Sub-layer prefixes of a split layer. The "g" keeps them non-numeric:
    extract_layer_index would take a bare number for the layer index."""
    return [f"{prefix}.g{i}" for i in range(groups)]


def shard_major_permutation(sections: Sequence[int], groups: int) -> torch.Tensor:
    """Row order that makes each group's slices of a fused projection contiguous.

    `sections`: output rows of each part (e.g. Mamba2 in_proj [z, x, B, C, dt]),
    each split evenly into `groups`. `w[perm]` is [z_0, x_0, ..., dt_0, z_1, ...].
    """
    return shard_major_index(sections, groups)


def shard_major_index(
    sections: Sequence[int], groups: int, whole: Iterable[int] = ()
) -> torch.Tensor:
    """`shard_major_permutation`, except that every group takes all rows of the
    parts listed in `whole` (as TP ranks repeat Mamba2's B/C when n_groups < tp),
    so the index may repeat rows: `w[index]` has the groups' rows in order."""
    whole = set(whole)
    if any(n % groups for k, n in enumerate(sections) if k not in whole):
        raise ValueError(f"sections {list(sections)} do not split into {groups}")
    offsets = [0]
    for n in sections:
        offsets.append(offsets[-1] + n)
    parts = []
    for i in range(groups):
        for k, (off, n) in enumerate(zip(offsets, sections)):
            lo, size = (
                (off, n) if k in whole else (off + i * (n // groups), n // groups)
            )
            parts.append(torch.arange(lo, lo + size))
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)


def inverse_permutation(perm: torch.Tensor) -> torch.Tensor:
    """`inv` with `x[perm][inv] == x`."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), dtype=perm.dtype)
    return inv
