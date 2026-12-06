# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A replicated Mamba2 mixer whose state is kept as TP-rank head groups.

The mixer builds in_proj/out_proj whole (no all-reduce), but its conv and SSM
state are `groups` sub-layers "<prefix>.g<i>", each holding exactly what TP
rank i would: every Mamba2 layer keeps the plain-TP state spec, so the KV
manager sees one Mamba bucket with more layers and no new page size.

in_proj rows and conv1d channels are loaded in shard-major order (rank 0's
[z, x, B, C, dt], then rank 1's, ...), so each group's slice is contiguous.
Heads and the gated norm keep the checkpoint order: the groups' outputs,
concatenated, are the heads in order, as the TP ranks' shards are.
"""

from collections.abc import Callable

import torch
from torch import nn

from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.layers.tp_replication import (
    group_prefixes,
    shard_major_index,
)


def mamba2_group_rows(
    intermediate_size: int,
    n_groups: int,
    ssm_state_size: int,
    num_heads: int,
    groups: int,
    conv: bool = False,
) -> torch.Tensor:
    """Checkpoint rows of in_proj [z, x, B, C, dt] (or conv1d [x, B, C]) in
    group order: group i gets TP rank i's shard, as MambaMixer2's TP loaders
    cut it (B/C repeated on every rank when n_groups == 1 < groups)."""
    if num_heads % groups:
        raise ValueError(f"{num_heads} Mamba2 heads do not split into {groups}")
    if n_groups % groups and n_groups != 1:
        raise ValueError(
            f"{n_groups} Mamba2 groups do not split into {groups} (TP supports "
            "n_groups divisible by TP, or 1)"
        )
    bc = n_groups * ssm_state_size
    sections = [intermediate_size, bc, bc]
    if not conv:
        sections = [intermediate_size, *sections, num_heads]
    first_bc = 1 if conv else 2
    whole = (first_bc, first_bc + 1) if n_groups % groups else ()
    return shard_major_index(sections, groups, whole)


def rows_loader(original: Callable, rows: torch.Tensor, full: int) -> Callable:
    """`original`, fed the checkpoint tensor's `rows` (dim 0) when it has the
    `full` checkpoint rows; scalars and other shapes pass unchanged."""

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor, *args) -> None:
        if loaded_weight.dim() and loaded_weight.shape[0] == full:
            loaded_weight = loaded_weight[rows.to(loaded_weight.device)]
        original(param, loaded_weight, *args)

    return loader


def set_rows_loader(module: nn.Module, rows: torch.Tensor, full: int) -> None:
    for name in ("weight", "bias", "weight_scale", "input_scale"):
        param = getattr(module, name, None)
        original = getattr(param, "weight_loader", None)
        if param is not None and original is not None:
            param.weight_loader = rows_loader(original, rows, full)


class _ConvBias:
    def __init__(self, bias: torch.Tensor | None):
        self.bias = bias


class MambaMixer2Group(MambaMixer2):
    """Group i of a replicated mixer: a TP rank's conv + SSM on its slice of
    the whole in_proj output, with its own state ("<prefix>.g<i>").

    Not a submodule of the mixer; its weights are views of the mixer's."""

    def __init__(self, mixer: MambaMixer2, index: int, groups: int, prefix: str):
        nn.Module.__init__(self)
        internal = set(vars(nn.Module()))
        for key, value in vars(mixer).items():
            if key not in internal and key not in ("groups", "group_prefixes"):
                self.__dict__[key] = value
        self.__dict__["_mixer"] = mixer
        self.replicate = False
        self.head_groups = 0
        self.tp_size = groups
        self.prefix = prefix
        # As a TP rank's mixer: B/C groups extended to accompany the heads.
        n_groups = (
            mixer.n_groups
            + MambaStateShapeCalculator.extra_groups_for_head_shards(
                mixer.n_groups, groups
            )
        )
        self.n_groups = n_groups
        self.groups_ssm_state_size = n_groups * self.ssm_state_size
        self.conv_dim = self.intermediate_size + 2 * self.groups_ssm_state_size
        self.tped_intermediate_size = self.intermediate_size // groups
        self.tped_conv_size = self.conv_dim // groups
        self.tped_dt_size = self.num_heads // groups
        bc = self.groups_ssm_state_size // groups
        sizes = [self.tped_intermediate_size, bc, bc]
        self.split_hidden_states_B_C_fn = lambda t: torch.split(t, sizes, dim=-1)
        self._heads = slice(index * self.tped_dt_size, (index + 1) * self.tped_dt_size)
        self._channels = slice(
            index * self.tped_conv_size, (index + 1) * self.tped_conv_size
        )
        # Per-layer state, not the mixer's.
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_kernel_size - 1
        )
        self._ssd_kernels_warmed_up = False
        self.D_bf16_cache = None
        self.D_bf16_version = -1
        self.kv_cache = tuple(torch.tensor([]) for _ in mixer.kv_cache)
        self._replayssm_ring_start = torch.empty(0, dtype=torch.int32)
        self._replayssm_prev_num_accepted = torch.empty(0, dtype=torch.int32)
        self._replayssm_rand_seed = None
        self._replayssm_rand_seeds = None

    @property
    def A(self) -> torch.Tensor:
        return self._mixer.A[self._heads]

    @property
    def D(self) -> torch.Tensor:
        return self._mixer.D[self._heads]

    @property
    def dt_bias(self) -> torch.Tensor:
        return self._mixer.dt_bias[self._heads]

    @property
    def conv_weights(self) -> torch.Tensor:
        return self._mixer.conv_weights[self._channels]

    @property  # type: ignore[override]
    def conv1d(self) -> _ConvBias:  # type: ignore[override]
        bias = self._mixer.conv1d.bias
        return _ConvBias(None if bias is None else bias[self._channels])

    def forward(self, *args, **kwargs):
        raise RuntimeError("a Mamba2 head group runs through its mixer's forward")


def build_groups(mixer: MambaMixer2, groups: int) -> tuple[MambaMixer2Group, ...]:
    """The mixer's `groups` state sub-layers, registered for the KV manager."""
    from vllm.config import get_current_vllm_config

    ctx = get_current_vllm_config().compilation_config.static_forward_context
    out = []
    for i, name in enumerate(group_prefixes(mixer.prefix, groups)):
        if name in ctx:
            raise ValueError(f"Duplicate layer name: {name}")
        group = MambaMixer2Group(mixer, i, groups, name)
        ctx[name] = group
        out.append(group)
    return tuple(out)
