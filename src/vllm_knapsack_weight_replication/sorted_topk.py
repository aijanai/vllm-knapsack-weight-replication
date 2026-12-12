# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-launch replacement for the replicated layers' `_sort_topk_indices`.

A replicated sparse-attention layer sorts each token's selected KV indices so that
every rank reads them in the same order (no all-reduce resyncs the ranks after it).
The pull requests do it with `torch.where`, `sort` and `copy_`: five kernel launches,
~23 us per layer at batch 1 on GB300, more than the sort itself. This sorts every
row in place in one Triton launch, with the same result: ascending, -1 entries last.
"""

from types import ModuleType

import torch

from vllm_knapsack_weight_replication import _transplant

_kernel = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def sort_rows(buf, stride, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < K
        x = tl.load(buf + row * stride + offs, mask=mask, other=-1)
        # -1 (and the padding past K) sort last, as INT32_MAX, then go back to -1.
        x = tl.where(x < 0, 2147483647, x)
        x = tl.sort(x)
        x = tl.where(x == 2147483647, -1, x)
        tl.store(buf + row * stride + offs, x, mask=mask)

    return sort_rows, triton.next_power_of_2


def sort_rows_(view: torch.Tensor) -> None:
    """Sort each row of an int32 [tokens, k] tensor ascending in place, -1 last."""
    global _kernel
    if view.numel() == 0:
        return
    if view.dtype != torch.int32 or view.stride(-1) != 1:
        top = torch.iinfo(view.dtype).max
        ordered = torch.where(view < 0, top, view).sort(dim=-1).values
        view.copy_(torch.where(ordered == top, -1, ordered))
        return
    if _kernel is None:
        _kernel = _build()
    kernel, next_pow2 = _kernel
    k = view.shape[-1]
    kernel[(view.shape[0],)](view, view.stride(0), K=k, BLOCK=next_pow2(k))


def _sort_topk_indices(self, num_tokens: int) -> None:
    """Sort each token's selected indices ascending, invalid (-1) entries last."""
    assert self.topk_indices_buffer is not None
    sort_rows_(self.topk_indices_buffer[:num_tokens])


def install(module: str, cls: str) -> None:
    """After `module` is imported (and the PR's symbols transplanted), give `cls`
    the one-launch sort."""

    def patch(mod: ModuleType) -> None:
        target = getattr(mod, cls, None)
        if target is not None and hasattr(target, "_sort_topk_indices"):
            target._sort_topk_indices = _sort_topk_indices

    _transplant.after_import(module, patch)
