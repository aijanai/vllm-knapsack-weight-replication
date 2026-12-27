# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer choice of which blocks to replicate on every TP rank.

Replicating a block (building it whole with disable_tp) drops the all-reduce after
it, at the cost of more weight memory and more bytes read per step. Which layers are
worth it depends on the links and the GPU, so under VLLM_KNAPSACK_PLAN=auto the
choice is made at model build time from measurements taken on this machine:

1. Calibrate: time the TP all-reduce at the message sizes a decode step uses (in a
   CUDA graph when possible) and the HBM bandwidth.
2. Agree: all_gather_object over the TP group; every rank keeps the slowest
   all-reduce, the lowest bandwidth and the smallest memory budget seen, so all
   ranks solve the same problem.
3. Solve: 0/1 knapsack over the candidate blocks, gain = all-reduce time saved minus
   the extra weight read time, weight = extra bytes per rank, capacity = what is
   left once the TP weights, the KV of VLLM_KNAPSACK_SESSIONS sessions and the
   activations are counted (or VLLM_KNAPSACK_BUDGET_GIB, if sessions are 0).
   With VLLM_KNAPSACK_KV_OFFLOAD_GIB, replication may also push idle sessions'
   KV to host RAM, each byte paying its reload when the session resumes.

VLLM_KNAPSACK_PLAN can also name the layers ("dsa_attn:0-39,45;kind:...").
Unset, models keep their per-model replication switches.
"""

import json
import math
import re
import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class Block:
    """A block that can be built whole on every TP rank."""

    kind: str
    layer_idx: int
    # Weight bytes per rank added by replicating it.
    extra_bytes: int
    # All-reduce message dropped per decode step.
    ar_bytes: int
    # KV bytes per token and recurrent-state bytes per sequence that replicating
    # it adds per rank: (mult - 1) x the TP layer's (see HeadGroupSplit).
    kv_bytes_per_token: int = 0
    state_bytes: int = 0
    # Hybrid KV grouping: the bucket its sub-layers join and how many layers the
    # split adds there (g - 1 for g head groups); see KVGrouping.
    kv_bucket: str = ""
    kv_layers_added: int = 0
    # Context tokens per sequence a decode step reads of `kv_bytes_per_token`
    # (sparse attention's top-k window); 0: the whole context.
    kv_read_tokens_cap: int = 0
    # Bytes per context token a decode step reads on top of plain TP without
    # holding them (e.g. index keys read once per head group); never capped.
    read_bytes_per_token: int = 0
    # Cost class within the kind, for layers of one kind that cost differently
    # replicated (e.g. "idx": builds its own sparse indexer). The probe times
    # "<kind>@<cls>" alone when PROBE_KINDS lists it.
    cls: str = ""


@dataclass(frozen=True)
class KVGrouping:
    """vLLM's hybrid KV cache grouping, for plans that change layer counts.

    `layers`: KV layers per bucket (layer type) in plain TP. A padding layer of a
    bucket holds what one of its layers holds: `kv_bytes_per_token` x the planned
    tokens plus `state_bytes` x max_num_seqs.
    """

    layers: dict[str, int]
    kv_bytes_per_token: dict[str, int] = field(default_factory=dict)
    state_bytes: dict[str, int] = field(default_factory=dict)


def kv_group_padding_layers(layers: dict[str, int]) -> dict[str, int]:
    """Padding layers per bucket, as vLLM's hybrid grouping adds them
    (v1/core/kv_cache_planning.py, _get_kv_cache_groups_uniform_page_size)."""
    counts = [n for n in layers.values() if n > 0]
    if len(counts) < 2:
        return {b: 0 for b in layers}
    lo, hi = min(counts), max(counts)
    size = hi if hi < lo * 1.5 else lo
    return {b: (-n) % size if n > 0 else 0 for b, n in layers.items()}


def kv_group_padding_bytes(
    grouping: KVGrouping, cal: "Calibration", added: dict[str, int] | None = None
) -> int:
    """Bytes per rank the grouping's padding layers hold, with `added` layers
    per bucket on top of the plain-TP counts."""
    layers = {b: n + (added or {}).get(b, 0) for b, n in grouping.layers.items()}
    return sum(
        pad
        * (
            cal.kv_hold_tokens * grouping.kv_bytes_per_token.get(b, 0)
            + cal.state_seqs * grouping.state_bytes.get(b, 0)
        )
        for b, pad in kv_group_padding_layers(layers).items()
    )


@dataclass
class Calibration:
    # All-reduce message bytes -> seconds per all-reduce.
    ar_s: dict[int, float] = field(default_factory=dict)
    hbm_bytes_per_s: float = 0.0
    # From the startup probe (tp_replication_probe), when it ran.
    act_peak_bytes: int | None = None
    layer_gain_s: float | None = None
    tp_weight_bytes: int | None = None
    # Paid once if any block is replicated (e.g. the canonical sparse top-k).
    fixed_cost_s: float | None = None
    # Host-to-device copy bandwidth, measured when KV offload is on.
    h2d_bytes_per_s: float = 0.0
    # Probe gain per block kind; kinds it did not time take `layer_gain_s`.
    kind_gain_s: dict[str, float] = field(default_factory=dict)
    # Decode steps per objective unit (1 per step; OSL / (1 + accepted) per request).
    decode_steps: float | None = None
    # KV tokens and sequences one probe decode step read: in the measured gains.
    probe_kv_tokens: int = 0
    probe_seqs: int = 0
    # What replicated KV and state hold: KV tokens per rank, sequences with state.
    kv_hold_tokens: int = 0
    state_seqs: int = 0


def merge_calibrations(cals: Iterable[Calibration]) -> Calibration:
    """Conservative union of per-rank measurements: slowest AR, lowest bandwidth."""
    cals = list(cals)
    acts = [c.act_peak_bytes for c in cals if c.act_peak_bytes is not None]
    gains = [c.layer_gain_s for c in cals if c.layer_gain_s is not None]
    weights = [c.tp_weight_bytes for c in cals if c.tp_weight_bytes is not None]
    fixed = [c.fixed_cost_s for c in cals if c.fixed_cost_s is not None]
    h2d = [c.h2d_bytes_per_s for c in cals if c.h2d_bytes_per_s > 0]
    steps = [c.decode_steps for c in cals if c.decode_steps is not None]
    merged = Calibration(
        hbm_bytes_per_s=min(c.hbm_bytes_per_s for c in cals),
        h2d_bytes_per_s=min(h2d) if h2d else 0.0,
        act_peak_bytes=max(acts) if acts else None,
        layer_gain_s=min(gains) if gains else None,
        tp_weight_bytes=max(weights) if weights else None,
        fixed_cost_s=max(fixed) if fixed else None,
        decode_steps=max(steps) if steps else None,
        probe_kv_tokens=max(c.probe_kv_tokens for c in cals),
        probe_seqs=max(c.probe_seqs for c in cals),
        kv_hold_tokens=max(c.kv_hold_tokens for c in cals),
        state_seqs=max(c.state_seqs for c in cals),
    )
    for kind in sorted(set().union(*(c.kind_gain_s for c in cals))):
        merged.kind_gain_s[kind] = min(
            c.kind_gain_s[kind] for c in cals if kind in c.kind_gain_s
        )
    for size in sorted(set().union(*(c.ar_s for c in cals))):
        merged.ar_s[size] = max(c.ar_s.get(size, 0.0) for c in cals)
    return merged


def decode_ctx_tokens() -> float:
    """Mean context of a decoding request: ISL + OSL / 2, else
    VLLM_KNAPSACK_SESSION_TOKENS, else 2048 (the probe's default context)."""
    isl, osl = envs.VLLM_KNAPSACK_ISL, envs.VLLM_KNAPSACK_OSL
    if isl or osl:
        return isl + osl / 2
    return float(envs.VLLM_KNAPSACK_SESSION_TOKENS or 2048)


def extra_read_bytes(block: Block, cal: Calibration, measured: bool) -> float:
    """Replicated KV and state bytes one decode step reads on top of plain TP.

    A measured gain already paid the probe's reads (its bs x ctx, short), so only
    the part beyond them is taken off; this assumes the read time is linear in
    the bytes, as decode attention at these sizes is bandwidth-bound.
    """
    if not (
        block.kv_bytes_per_token or block.state_bytes or block.read_bytes_per_token
    ):
        return 0.0
    bs = max(envs.VLLM_KNAPSACK_DECODE_BS, 1)
    ctx, seqs = decode_ctx_tokens(), float(bs)
    probe_ctx = cal.probe_kv_tokens / cal.probe_seqs if cal.probe_seqs else 0.0
    cap = block.kv_read_tokens_cap or math.inf
    kv_tokens, all_tokens = bs * min(ctx, cap), bs * ctx
    if measured:
        kv_tokens = max(kv_tokens - cal.probe_seqs * min(probe_ctx, cap), 0.0)
        all_tokens = max(all_tokens - cal.probe_kv_tokens, 0.0)
        seqs = max(seqs - cal.probe_seqs, 0.0)
    return (
        kv_tokens * block.kv_bytes_per_token
        + all_tokens * block.read_bytes_per_token
        + seqs * block.state_bytes
    )


def block_gain_s(block: Block, cal: Calibration) -> float:
    """Seconds saved per objective unit by replicating `block`.

    Measured by the probe when it ran (per block kind, else one value for every
    layer), otherwise modeled: all-reduce saved minus the extra weight bytes
    read. Either way minus the extra KV and state reads (`extra_read_bytes`).
    """
    gain = cal.kind_gain_s.get(block.kind, cal.layer_gain_s)
    if block.cls:
        gain = cal.kind_gain_s.get(f"{block.kind}@{block.cls}", gain)
    measured = gain is not None
    if gain is None:
        gain = cal.ar_s[block.ar_bytes] - block.extra_bytes / cal.hbm_bytes_per_s
    read = extra_read_bytes(block, cal, measured)
    if read:
        gain -= (cal.decode_steps or 1.0) * read / cal.hbm_bytes_per_s
    return gain


def block_bytes(block: Block, cal: Calibration) -> int:
    """Memory per rank that replicating `block` takes: weights, the KV of the
    planned tokens and the state of max_num_seqs sequences."""
    return (
        block.extra_bytes
        + cal.kv_hold_tokens * block.kv_bytes_per_token
        + cal.state_seqs * block.state_bytes
    )


def _knapsack(items: list[Block], cal: Calibration, budget_bytes: int,
              total: int, spill_s_per_byte: float) -> list[Block]:  # fmt: skip
    # Weights in units of `quantum` bytes, rounded up so the plan never overshoots.
    quantum = max(1 << 20, total // 4096)
    cap = total // quantum
    weights = [math.ceil(max(block_bytes(b, cal), 0) / quantum) for b in items]
    best = [0.0] * (cap + 1)
    took = [[False] * (cap + 1) for _ in items]
    for i, (b, w) in enumerate(zip(items, weights)):
        g = block_gain_s(b, cal)
        for c in range(cap, w - 1, -1):
            if best[c - w] + g > best[c]:
                best[c] = best[c - w] + g
                took[i][c] = True

    # The spill cost is linear past the budget: pick the best capacity net of it
    # (charged on the rounded-up capacity, so never underestimated).
    def net(c: int) -> float:
        return best[c] - max(0, c * quantum - budget_bytes) * spill_s_per_byte

    c = max(range(cap + 1), key=lambda c: (net(c), -c))
    chosen = []
    for i in range(len(items) - 1, -1, -1):
        if took[i][c]:
            chosen.append(items[i])
            c -= weights[i]
    return chosen


def _padding_delta(chosen: Iterable[Block], cal: Calibration, grouping) -> int:
    if grouping is None:
        return 0
    added: dict[str, int] = {}
    for b in chosen:
        if b.kv_bucket:
            added[b.kv_bucket] = added.get(b.kv_bucket, 0) + b.kv_layers_added
    if not added:
        return 0
    return kv_group_padding_bytes(grouping, cal, added) - kv_group_padding_bytes(
        grouping, cal
    )


def _fit_grouping(
    items: list[Block], chosen: list[Block], cal: Calibration, grouping: KVGrouping,
    budget_bytes: int, total: int, spill_s_per_byte: float,
) -> list[Block]:  # fmt: skip
    """The best of the knapsack plan and its neighbours once the padding the
    plan adds to the hybrid KV groups is charged as memory: per bucket, drop the
    k least or add the k most useful blocks; also re-solve with the padding off
    the capacity."""

    def value(plan: list[Block]) -> float | None:
        used = sum(block_bytes(b, cal) for b in plan)
        used += _padding_delta(plan, cal, grouping)
        if used > total:
            return None
        saved = sum(block_gain_s(b, cal) for b in plan)
        return saved - max(0, used - budget_bytes) * spill_s_per_byte

    def key(b: Block) -> tuple:
        return (block_gain_s(b, cal), -b.layer_idx)

    candidates = [chosen]
    pad = _padding_delta(chosen, cal, grouping)
    if 0 < pad < total:
        candidates.append(
            _knapsack(items, cal, budget_bytes - pad, total - pad, spill_s_per_byte)
        )
    for plan in list(candidates):
        ids = {(b.kind, b.layer_idx) for b in plan}
        for bucket in sorted({b.kv_bucket for b in items if b.kv_bucket}):
            ins = sorted((b for b in plan if b.kv_bucket == bucket), key=key)
            outs = sorted(
                (b for b in items
                 if b.kv_bucket == bucket and (b.kind, b.layer_idx) not in ids),
                key=key, reverse=True,
            )  # fmt: skip
            for k in range(1, len(ins) + 1):
                drop = {(b.kind, b.layer_idx) for b in ins[:k]}
                candidates.append(
                    [b for b in plan if (b.kind, b.layer_idx) not in drop]
                )
            for k in range(1, len(outs) + 1):
                candidates.append(plan + outs[:k])
    scored = [(v, -i, p) for i, p in enumerate(candidates)
              if (v := value(p)) is not None]  # fmt: skip
    return max(scored, key=lambda t: (t[0], t[1]))[2] if scored else []


def solve(
    blocks: list[Block],
    cal: Calibration,
    budget_bytes: int,
    spill_bytes: int = 0,
    spill_s_per_byte: float = 0.0,
    grouping: KVGrouping | None = None,
) -> tuple[frozenset[tuple[str, int]], float, int]:
    """0/1 knapsack: blocks to replicate, seconds saved per step, bytes used.

    Up to `spill_bytes` past the budget may be used at `spill_s_per_byte` each
    (KV pushed to host RAM): the saving is net of it. With `grouping`, the
    padding layers the plan adds to vLLM's hybrid KV groups count as bytes used
    (see `_fit_grouping`). Deterministic for equal inputs (ranks solve on their
    own and must agree).
    """
    items = sorted(
        (b for b in blocks if block_gain_s(b, cal) > 0),
        key=lambda b: (b.kind, b.layer_idx),
    )
    budget_bytes = max(budget_bytes, 0)
    total = budget_bytes + max(spill_bytes, 0)
    if not items or total <= 0:
        return frozenset(), 0.0, 0
    chosen = _knapsack(items, cal, budget_bytes, total, spill_s_per_byte)
    if grouping is not None and any(b.kv_bucket for b in items):
        chosen = _fit_grouping(
            items, chosen, cal, grouping, budget_bytes, total, spill_s_per_byte
        )
    used = sum(block_bytes(b, cal) for b in chosen)
    used += _padding_delta(chosen, cal, grouping)
    saved = sum(block_gain_s(b, cal) for b in chosen)
    saved -= max(0, used - budget_bytes) * spill_s_per_byte
    return frozenset((b.kind, b.layer_idx) for b in chosen), saved, used


def solve_with_fixed_cost(
    blocks: list[Block],
    cal: Calibration,
    budget_bytes: int,
    spill_bytes: int = 0,
    spill_s_per_byte: float = 0.0,
    grouping: KVGrouping | None = None,
) -> tuple[frozenset[tuple[str, int]], float, int]:
    """`solve`, then replicate nothing unless the plan beats the fixed cost that
    replicating anything pays (`cal.fixed_cost_s`); the saving is net of it."""
    chosen, saved, used = solve(
        blocks, cal, budget_bytes, spill_bytes, spill_s_per_byte, grouping
    )
    fixed = cal.fixed_cost_s or 0.0
    if chosen and saved <= fixed:
        logger.info(
            "TP replication plan: the best plan saves %.3f ms but replicating at "
            "all costs %.3f ms (canonical sparse top-k); replicating nothing.",
            saved * 1e3,
            fixed * 1e3,
        )
        return frozenset(), 0.0, 0
    return chosen, saved - (fixed if chosen else 0.0), used


def parse_spec(spec: str) -> dict[str, set[int]]:
    """Parse "kind:0-3,7;other:1" into {"kind": {0, 1, 2, 3, 7}, "other": {1}}.

    Kind "*" matches every kind; "none" replicates nothing.
    """
    plan: dict[str, set[int]] = {}
    if spec.strip() == "none":
        return plan
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        kind, _, ranges = part.partition(":")
        layers = plan.setdefault(kind.strip(), set())
        for r in filter(None, (r.strip() for r in ranges.split(","))):
            lo, _, hi = r.partition("-")
            layers.update(range(int(lo), int(hi or lo) + 1))
    return plan


# Decisions of this process: kind -> layers to replicate.
_plan: dict[str, set[int]] = {}
_budget_used: int = 0


def _spilled() -> int:
    return _assumed.get("spilled", 0)


def mode() -> str:
    """Plan mode: empty (per-model switches), "auto", or an explicit layer spec."""
    return envs.VLLM_KNAPSACK_PLAN.strip()


def should_replicate(kind: str, layer_idx: int, legacy: bool, cls: str = "") -> bool:
    """Whether layer `layer_idx`'s `kind` block is built whole on every rank.

    `legacy` is the model's own switch, used when no plan is set. `cls` is the
    layer's cost class (see Block.cls): a plan may name "<kind>@<cls>" alone.
    """
    m = mode()
    if not m:
        return legacy
    if m != "auto" and not _plan:
        _plan.update(parse_spec(m) or {"none": set()})
    whole = (
        layer_idx in _plan.get(kind, ())
        or layer_idx in _plan.get("*", ())
        or (cls != "" and layer_idx in _plan.get(f"{kind}@{cls}", ()))
    )
    if whole:
        _replicated.add((kind, layer_idx))
        if cls:
            _replicated_cls.add((f"{kind}@{cls}", layer_idx))
    return whole


def rebuild_first_if_planned(
    vllm_config, layer, kind: str, prefix: str, build: Callable[[], Any]
):
    """Under "auto" a stage's first layer is built plain TP to size the others'
    blocks; if the plan replicates it, build it again whole. Its registrations
    (forward context, MoE layer list) are dropped first so the names stay unique."""
    if mode() != "auto" or layer.layer_idx not in _plan.get(kind, ()):
        return layer
    cc = vllm_config.compilation_config

    def ours(name: str) -> bool:
        return name == prefix or name.startswith(prefix + ".")

    for name in [k for k in cc.static_forward_context if ours(k)]:
        del cc.static_forward_context[name]
    cc.static_all_moe_layers[:] = [k for k in cc.static_all_moe_layers if not ours(k)]
    del layer
    return build()


# Blocks this process built whole, as the model asked; the probe divides by them.
_replicated: set[tuple[str, int]] = set()
_replicated_cls: set[tuple[str, int]] = set()


def replicated_class_counts() -> dict[str, int]:
    """Blocks built whole in this process, per "<kind>@<cls>"."""
    counts: dict[str, int] = {}
    for key, _ in _replicated_cls:
        counts[key] = counts.get(key, 0) + 1
    return counts


def replicated_counts() -> dict[str, int]:
    """Blocks built whole in this process, per kind."""
    counts: dict[str, int] = {}
    for kind, _ in _replicated:
        counts[kind] = counts.get(kind, 0) + 1
    return counts


# Memory besides weights and KV (activations, CUDA graphs, non-torch), measured on
# GB300 with GLM-5.3: GiB, GiB per 1024 batched tokens (0.225) plus per 1024
# tokens at the MoE (0.19, the same tokens under TP). The probe measures it.
ACT_FIXED_GIB, ACT_PER_KTOK_GIB = 1.08, 0.225 + 0.19


def memory_budget(
    vllm_config,
    kv_bytes_per_token: int,
    act_bytes: int | None = None,
    weight_bytes: int | None = None,
    layer_kv_bytes_per_token: int = 0,
) -> int:
    """Extra weight bytes per rank that replication may spend.

    With VLLM_KNAPSACK_SESSIONS = N > 0, the budget is what is left of the
    usable memory after the plain-TP weights (`weight_bytes` from the probe, else
    estimated from the checkpoint), the KV of N sessions of
    VLLM_KNAPSACK_SESSION_TOKENS tokens (default max_model_len) at
    `kv_bytes_per_token` (all layers of the rank), and the reserve for
    activations, CUDA graphs and non-torch memory (`act_bytes` from the probe,
    else the lab estimate).
    Otherwise it is VLLM_KNAPSACK_BUDGET_GIB.
    """
    sessions = envs.VLLM_KNAPSACK_SESSIONS
    if sessions <= 0:
        return int(envs.VLLM_KNAPSACK_BUDGET_GIB * 2**30)
    cc, pc = vllm_config.cache_config, vllm_config.parallel_config
    util = cc.resolved_gpu_memory_utilization
    dev = torch.accelerator.current_device_index()
    usable = torch.cuda.get_device_properties(dev).total_memory * util
    weights = weight_bytes if weight_bytes is not None else tp_checkpoint_bytes(vllm_config)
    # What the estimate misses (post-load copies, buffers; for a probe, the layers
    # it did not build): seen 0.5-4% on GLM-5.3, DeepSeek-V4.1, Nemotron-H, and
    # 1% short with a DeepSeek-V4.1 probe; the KV the sessions need must survive it.
    margin = max(WEIGHT_MARGIN_MIN_GIB * 2**30, WEIGHT_MARGIN_FRAC * weights)
    _assumed["tp_weight_bytes"] = int(weights)
    _assumed["weight_margin"] = int(margin)
    _assumed["weights_from"] = "probe" if weight_bytes is not None else "checkpoint"
    tokens = envs.VLLM_KNAPSACK_SESSION_TOKENS or vllm_config.model_config.max_model_len
    draft_w, draft_kv = draft_memory(
        vllm_config, layer_kv_bytes_per_token, with_mtp_weights=weight_bytes is not None
    )
    weights += draft_w
    kv = sessions * tokens * (kv_bytes_per_token + draft_kv)
    if fixed_kv := getattr(cc, "kv_cache_memory_bytes", None):
        # --kv-cache-memory-bytes fixes the KV per rank; the sessions don't size it.
        logger.info(
            "TP replication budget: KV fixed at %.2f GiB by --kv-cache-memory-bytes "
            "(the sessions would need %.2f GiB).",
            fixed_kv / 2**30,
            kv / 2**30,
        )
        kv = fixed_kv
        _assumed["kv_fixed"] = 1
    mbt = vllm_config.scheduler_config.max_num_batched_tokens
    act = (
        act_bytes
        if act_bytes is not None
        else (ACT_FIXED_GIB + ACT_PER_KTOK_GIB * mbt / 1024) * 2**30
    )
    # The estimate covers torch memory only. Non-torch memory in use now (CUDA
    # context, NCCL) is measured; what comes after planning (graph pools, later
    # NCCL buffers) is not, so a fixed reserve covers it: seen 4.2 GiB on
    # GLM-5.3 TP2 over RoCE. The probe's measured reserve includes both.
    non_torch = (
        non_torch_bytes(dev)
        + max(int(NON_TORCH_GROWTH_GIB * 2**30), extensible_kv_margin(cc, act))
        if act_bytes is None
        else 0
    )
    budget = int(usable - weights - margin - kv - act - non_torch)
    # KV that earlier plans pushed to host RAM is not on the GPU.
    _assumed.update(
        act_bytes=int(act), kv_bytes=int(kv) - _spilled(), sessions=sessions
    )
    _assumed["tokens"] = tokens
    logger.info(
        "TP replication budget: %.2f GiB usable - %.2f GiB TP weights (%s) - %.2f "
        "GiB estimate margin - %.2f "
        "GiB KV (%d sessions x %d tokens x %d B/token) - %.2f GiB activations and "
        "graphs (%s) - %.2f GiB non-torch (CUDA context, NCCL; in use + reserve) = %.2f GiB. Draft: "
        "%.2f GiB weights, %d B/token KV.",
        usable / 2**30,
        weights / 2**30,
        "probe" if weight_bytes is not None else "checkpoint",
        margin / 2**30,
        kv / 2**30,
        sessions,
        tokens,
        kv_bytes_per_token,
        act / 2**30,
        "probe" if act_bytes is not None else "estimate",
        non_torch / 2**30,
        budget / 2**30,
        draft_w / 2**30,
        draft_kv,
    )
    return max(budget, 0)


def extensible_kv_margin(cache_config, act_bytes: float) -> int:
    """What vLLM's extensible KV cache keeps free after warmup besides the
    transient peak (vllm/v1/worker/extensible_kv_cache.py): max(floor, fraction x
    peak) plus its non-torch reserve; 0 without that cache or with a fixed KV."""
    if not getattr(cache_config, "enable_extensible_kv_cache", False) or getattr(
        cache_config, "kv_cache_memory_bytes", None
    ):
        return 0
    try:
        from vllm.v1.worker import extensible_kv_cache as ext
    except ImportError:
        return 0
    floor = getattr(ext, "KV_CACHE_MARGIN_FLOOR_BYTES", 1 << 30)
    frac = getattr(ext, "KV_CACHE_MARGIN_FRACTION", 0.75)
    return int(
        max(floor, frac * act_bytes) + getattr(ext, "KV_CACHE_NON_TORCH_RESERVE_BYTES", 0)
    )


def non_torch_bytes(dev: int) -> int:
    """GPU memory in use outside torch's allocator (CUDA context, NCCL, cuBLAS);
    0 when it cannot be read."""
    try:
        free, total = torch.cuda.mem_get_info(dev)
        return max(int(total - free - torch.cuda.memory_reserved(dev)), 0)
    except Exception:
        return 0


def draft_memory(
    vllm_config, layer_kv_bytes_per_token: int, with_mtp_weights: bool
) -> tuple[float, int]:
    """Per-rank weight bytes and KV bytes per token of the speculative drafter.

    MTP-style drafters (layers past num_hidden_layers of the target checkpoint)
    hold one target layer's KV per draft layer; their weights count here only
    when the target weights were measured without them (`with_mtp_weights`).
    A separate draft checkpoint: its safetensors, and the KV of its config.
    """
    sc = getattr(vllm_config, "speculative_config", None)
    if sc is None:
        return 0.0, 0
    mc = vllm_config.model_config
    tp = getattr(sc, "draft_tensor_parallel_size", None) or (
        vllm_config.parallel_config.tensor_parallel_size
    )
    dm = getattr(sc, "draft_model_config", None)
    if dm is None or str(dm.model) == str(mc.model):
        text = getattr(mc, "hf_text_config", mc.hf_config)
        n = getattr(text, "num_nextn_predict_layers", 0) or 1
        weights = (
            checkpoint_bytes(vllm_config, mtp_only=True) if with_mtp_weights else 0
        )
        return weights / tp, n * layer_kv_bytes_per_token
    hf = dm.hf_config
    itemsize = 1 if "fp8" in str(vllm_config.cache_config.cache_dtype) else 2
    if getattr(hf, "kv_lora_rank", None):
        per_layer = (hf.kv_lora_rank + hf.qk_rope_head_dim) * itemsize
    else:
        kv_heads = getattr(hf, "num_key_value_heads", hf.num_attention_heads)
        head_dim = (
            getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
        )
        per_layer = 2 * max(1, kv_heads // tp) * head_dim * itemsize
    weights = safetensors_bytes(str(dm.model)) / tp
    return weights, hf.num_hidden_layers * per_layer


# What the budget assumed, checked once vLLM has profiled the real model.
_assumed: dict[str, int | str] = {}


def kv_spill(cal: Calibration) -> tuple[int, float]:
    """Idle sessions' KV bytes per rank that replication may push to host RAM,
    and the cost of each in the objective's seconds.

    Of the VLLM_KNAPSACK_SESSIONS sessions, the DECODE_BS running ones keep
    their KV on the GPU; the idle ones may hold theirs in the host pool
    (VLLM_KNAPSACK_KV_OFFLOAD_GIB per rank, e.g. vLLM's KV offloading). A
    request then finds its session's KV on the host with probability spilled /
    idle KV and reloads all of it: spilled / ((sessions - running) x H2D
    bandwidth) seconds per request.
    """
    gib = envs.VLLM_KNAPSACK_KV_OFFLOAD_GIB
    sessions = envs.VLLM_KNAPSACK_SESSIONS
    running = max(envs.VLLM_KNAPSACK_DECODE_BS, 1)
    if gib <= 0 or sessions <= running or "kv_bytes" not in _assumed or "kv_fixed" in _assumed:
        return 0, 0.0
    if cal.h2d_bytes_per_s <= 0:
        return 0, 0.0
    if _objective.startswith("request"):
        requests_per_unit = 1.0
    elif osl := envs.VLLM_KNAPSACK_OSL:
        # Per decode step: a request spans OSL / (1 + accepted) steps.
        requests_per_unit = (1 + max(envs.VLLM_KNAPSACK_SPEC_ACCEPT, 0)) / osl
    else:
        logger.info("TP replication: KV offload not modeled without VLLM_KNAPSACK_OSL.")
        return 0, 0.0
    idle = (_assumed["kv_bytes"] + _spilled()) * (sessions - running) // sessions
    spill = min(int(gib * 2**30), idle)
    cost = requests_per_unit / ((sessions - running) * cal.h2d_bytes_per_s)
    return spill, cost


def check_after_warmup(kv_cache_bytes: int) -> None:
    """Warn if the KV cache vLLM sized after warmup (extensible KV cache) holds
    less than the sessions the plan kept room for."""
    # No sessions (a fixed budget): nothing was assumed about the KV.
    if "kv_bytes" not in _assumed or "kv_fixed" in _assumed:
        return
    need = _assumed["kv_bytes"]
    log = logger.warning if kv_cache_bytes < need else logger.info
    log(
        "TP replication: vLLM sized the KV cache at %.2f GiB after warmup; the "
        "%d sessions x %d tokens planned need %.2f GiB.%s",
        kv_cache_bytes / 2**30,
        _assumed["sessions"],
        _assumed["tokens"],
        need / 2**30,
        " Lower VLLM_KNAPSACK_SESSIONS, leave --gpu-memory-utilization unset, or "
        "run the probe."
        if kv_cache_bytes < need
        else "",
    )


def check_after_profile(reserve_bytes: int, kv_available_bytes: int) -> None:
    """Warn if the real profile run breaks what the plan assumed.

    `reserve_bytes`: requested memory minus weights minus KV, as vLLM sized it.
    """
    if "act_bytes" not in _assumed:
        return
    over = reserve_bytes - _assumed["act_bytes"]
    if over > max(_assumed["act_bytes"] * 0.05, _assumed.get("weight_margin", 0)):
        logger.warning(
            "TP replication: activations, graphs and non-torch memory took %.2f "
            "GiB, the plan assumed %.2f GiB; rerun the probe for this setup.",
            reserve_bytes / 2**30,
            _assumed["act_bytes"] / 2**30,
        )
    if kv_available_bytes < _assumed["kv_bytes"]:
        logger.warning(
            "TP replication: %.2f GiB KV left, %d sessions x %d tokens need %.2f "
            "GiB; lower VLLM_KNAPSACK_SESSIONS or the plan's budget.",
            kv_available_bytes / 2**30,
            _assumed["sessions"],
            _assumed["tokens"],
            _assumed["kv_bytes"] / 2**30,
        )
    else:
        logger.info(
            "TP replication: %.2f GiB KV left for the %d sessions x %d tokens "
            "planned (%.2f GiB).",
            kv_available_bytes / 2**30,
            _assumed["sessions"],
            _assumed["tokens"],
            _assumed["kv_bytes"] / 2**30,
        )


def safetensors_bytes(path: str, keep=lambda name: True) -> int:
    """Bytes of the tensors `keep` accepts in the local safetensors under `path`
    (read from the headers only); 0 when there are none."""
    import glob
    import os
    import struct

    total = 0
    for f_path in glob.glob(os.path.join(path, "*.safetensors")):
        with open(f_path, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        for name, meta in header.items():
            if name != "__metadata__" and keep(name):
                start, end = meta["data_offsets"]
                total += end - start
    return total


# Tensors plain TP keeps whole on every rank (replicated linears, routers, norms):
# a TP rank loads them in full, not 1/TP of them.
WHOLE_IN_TP = re.compile(
    r"(\.q_a_proj\.|\.kv_a_proj_with_mqa\.|\.wq_a\.|\.wkv\.|\.indexer\.(wk|weights_proj)\."
    r"|\.gate\.weight$|\.e_score_correction_bias$|_latent_proj\.|norm\.|\.A_log$"
    r"|\.D$|\.dt_bias$)"
)
WEIGHT_MARGIN_MIN_GIB, WEIGHT_MARGIN_FRAC = 1.0, 0.02
# Non-torch memory allocated after the plan, when no probe measured it.
NON_TORCH_GROWTH_GIB = 4.5


def tp_checkpoint_bytes(vllm_config) -> float:
    """Checkpoint weight bytes one TP rank loads: 1/(TP x PP) of the sharded
    tensors, the WHOLE_IN_TP ones in full (of its PP stage)."""
    pc = vllm_config.parallel_config
    tp, pp = pc.tensor_parallel_size, pc.pipeline_parallel_size
    total = checkpoint_bytes(vllm_config)
    whole = checkpoint_bytes(vllm_config, keep_name=WHOLE_IN_TP.search)
    return (total - whole) / (tp * pp) + whole / pp


def tp_checkpoint_layer_bytes(vllm_config, n: int) -> list[float] | None:
    """Checkpoint bytes one TP rank loads per decoder layer 0..n-1 (WHOLE_IN_TP
    tensors in full, the rest 1/TP), from the local safetensors headers; None
    without them."""
    import glob
    import os
    import struct

    import regex as re

    tp = vllm_config.parallel_config.tensor_parallel_size
    layer = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    sizes = [0.0] * n
    files = glob.glob(os.path.join(str(vllm_config.model_config.model), "*.safetensors"))
    if not files:
        return None
    for f_path in files:
        with open(f_path, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        for name, meta in header.items():
            m = layer.search(name) if name != "__metadata__" else None
            if m is None or int(m.group(1)) >= n:
                continue
            start, end = meta["data_offsets"]
            sizes[int(m.group(1))] += (end - start) / (
                1 if WHOLE_IN_TP.search(name) else tp
            )
    return sizes


def checkpoint_bytes(vllm_config, mtp_only: bool = False, keep_name=None) -> int:
    """Checkpoint weight bytes the model loads.

    For a local checkpoint, the safetensors headers give every tensor's size, and
    tensors of layers past num_hidden_layers (MTP) are left out unless speculative
    decoding loads them (`mtp_only`: those alone). Otherwise, the safetensors
    index's total_size.
    """
    import regex as re

    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    mc = vllm_config.model_config
    # Multimodal configs keep the decoder's layer count in their text config.
    n = getattr(mc, "hf_text_config", mc.hf_config).num_hidden_layers
    with_mtp = vllm_config.speculative_config is not None
    layer = re.compile(r"(?:^|\.)layers\.(\d+)\.")

    def keep(name: str) -> bool:
        if keep_name is not None and not keep_name(name):
            return False
        m = layer.search(name)
        mtp = m is not None and int(m.group(1)) >= n
        return mtp if mtp_only else (with_mtp or not mtp)

    if total := safetensors_bytes(str(mc.model), keep):
        return total
    if mtp_only or keep_name is not None:
        return 0
    index = get_hf_file_to_dict("model.safetensors.index.json", mc.model, mc.revision)
    if index and index.get("metadata", {}).get("total_size"):
        return int(index["metadata"]["total_size"])
    raise ValueError(
        "VLLM_KNAPSACK_SESSIONS needs the checkpoint size: no local "
        "safetensors or index; run the probe or set VLLM_KNAPSACK_BUDGET_GIB."
    )


def plan_blocks(
    blocks: list[Block],
    vllm_config,
    kv_bytes_per_token: int,
    layer_kv_bytes_per_token: int = 0,
    grouping: KVGrouping | None = None,
) -> None:
    """Under "auto", calibrate, agree across TP ranks and choose among `blocks`.

    `kv_bytes_per_token` (all layers of the rank) sizes the KV the budget must
    leave (see `memory_budget`); budget spent by earlier calls is taken off.
    `layer_kv_bytes_per_token`: one full target layer's, for MTP draft layers.
    `grouping`: the hybrid KV grouping, for blocks whose split adds KV layers.
    """
    global _budget_used
    if mode() != "auto" or not blocks:
        return
    from vllm.distributed import get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() == 1:
        return
    start = time.perf_counter()
    cal = calibrate(sorted({b.ar_bytes for b in blocks}))
    apply_probe(cal, vllm_config, blocks)
    cal = agree(cal)
    budget = (
        memory_budget(
            vllm_config,
            kv_bytes_per_token,
            cal.act_peak_bytes,
            cal.tp_weight_bytes,
            layer_kv_bytes_per_token,
        )
        - _budget_used
    )
    budget = agree_budget(budget)
    if grouping is not None or any(
        b.kv_bytes_per_token or b.state_bytes for b in blocks
    ):
        set_held(cal, vllm_config)
    spill, spill_cost = kv_spill(cal)
    chosen, saved, used = solve_with_fixed_cost(
        blocks, cal, budget, max(spill - _spilled(), 0), spill_cost, grouping
    )
    picked = [b for b in blocks if (b.kind, b.layer_idx) in chosen]
    held = sum(block_bytes(b, cal) - b.extra_bytes for b in picked)
    # Padding layers are KV pages too: the profile sees them taken.
    held += _padding_delta(picked, cal, grouping)
    if held and "kv_bytes" in _assumed:
        # Replicated KV and state are KV the profile will see on top of the sessions'.
        _assumed["kv_bytes"] += held
        logger.info(
            "TP replication plan: %.2f GiB of the budget is replicated KV and state "
            "(%d tokens, %d sequences).",
            held / 2**30,
            cal.kv_hold_tokens,
            cal.state_seqs,
        )
    spilled = max(0, used - max(budget, 0))
    if spilled:
        # The GPU now holds that much less KV: the profile check expects it.
        _assumed["kv_bytes"] -= spilled
        _assumed["spilled"] = _spilled() + spilled
        logger.info(
            "TP replication plan: %.2f GiB of idle sessions' KV goes to host RAM, "
            "%.1f us of reloads per %s at %.1f GB/s H2D.",
            spilled / 2**30,
            spilled * spill_cost * 1e6,
            _objective,
            cal.h2d_bytes_per_s / 1e9,
        )
    _budget_used += used
    _assumed["replicated_weight_bytes"] = _assumed.get(
        "replicated_weight_bytes", 0
    ) + sum(b.extra_bytes for b in picked)
    for kind, idx in chosen:
        _plan.setdefault(kind, set()).add(idx)
    for kind in sorted({b.kind for b in blocks}):
        layers = sorted(_plan.get(kind, ()))
        logger.info(
            "TP replication plan: %s replicated in %d/%d layers %s.",
            kind,
            len(layers),
            sum(1 for b in blocks if b.kind == kind),
            _ranges(layers),
        )
    logger.info(
        "TP replication plan: %.3f ms saved per %s, %.2f GiB of %.2f GiB "
        "budget used; AR %s, HBM %.0f GB/s; calibrated and solved in %.2f s.",
        saved * 1e3,
        _objective,
        used / 2**30,
        budget / 2**30,
        ", ".join(f"{s} B {t * 1e6:.1f} us" for s, t in cal.ar_s.items()),
        cal.hbm_bytes_per_s / 1e9,
        time.perf_counter() - start,
    )


def _device_weight_bytes(model) -> int:
    """Bytes of the model's parameters and buffers that occupy device memory.

    Host tensors (e.g. DSV4.1 engram tables with cpu_offload) take no HBM.
    """
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors if t.device.type != "cpu")


def check_after_create(model, vllm_config) -> None:
    """Refuse an explicit layer list that cannot fit, before any weight loads.

    The model is built, so its parameters (replicated blocks included) hold this
    rank's weights; with the estimate margin and the activation reserve they must
    leave room in the usable memory, or vLLM would fail later on the KV cache.
    """
    m = mode()
    if not m or m == "auto" or not _replicated:
        return
    if vllm_config.parallel_config.tensor_parallel_size == 1:
        return
    weights = _device_weight_bytes(model)
    margin = max(WEIGHT_MARGIN_MIN_GIB * 2**30, WEIGHT_MARGIN_FRAC * weights)
    mbt = vllm_config.scheduler_config.max_num_batched_tokens
    act = (ACT_FIXED_GIB + ACT_PER_KTOK_GIB * mbt / 1024) * 2**30
    util = vllm_config.cache_config.resolved_gpu_memory_utilization
    dev = torch.accelerator.current_device_index()
    usable = torch.cuda.get_device_properties(dev).total_memory * util
    left = usable - weights - margin - act
    counts = ", ".join(f"{n} {k}" for k, n in sorted(replicated_counts().items()))
    if left > 0:
        logger.info(
            "TP replication: plan %r (%s blocks) holds %.2f GiB of weights per "
            "rank; %.2f GiB left for the KV cache after margin and activations.",
            m,
            counts,
            weights / 2**30,
            left / 2**30,
        )
        return
    msg = (
        f"TP replication: VLLM_KNAPSACK_PLAN={m!r} replicates {counts} blocks and "
        f"this rank would hold {weights / 2**30:.2f} GiB of weights; with "
        f"{margin / 2**30:.2f} GiB of margin for loading and {act / 2**30:.2f} GiB "
        "for activations and CUDA graphs (estimate) that exceeds the "
        f"{usable / 2**30:.2f} GiB usable, so no KV cache would fit. Use "
        "VLLM_KNAPSACK_PLAN=auto, fewer layers, more GPUs or a higher "
        "--gpu-memory-utilization; VLLM_KNAPSACK_ALLOW_OVERSIZED_PLAN=1 starts anyway."
    )
    if not envs.VLLM_KNAPSACK_ALLOW_OVERSIZED_PLAN:
        raise ValueError(msg)
    logger.warning("%s Starting anyway.", msg)


def check_after_load(model) -> None:
    """Warn if the loaded weights exceed what the plan's budget assumed."""
    if "tp_weight_bytes" not in _assumed:
        return
    loaded = _device_weight_bytes(model)
    assumed = _assumed["tp_weight_bytes"] + _assumed.get("replicated_weight_bytes", 0)
    over = loaded - assumed
    tolerance = max(_assumed.get("weight_margin", 0), 2**28)
    log = logger.warning if over > tolerance else logger.info
    log(
        "TP replication: this rank loaded %.2f GiB of weights; the budget assumed "
        "%.2f GiB (plain TP) + %.2f GiB (replicated) with %.2f GiB of margin.%s",
        loaded / 2**30,
        _assumed["tp_weight_bytes"] / 2**30,
        _assumed.get("replicated_weight_bytes", 0) / 2**30,
        _assumed.get("weight_margin", 0) / 2**30,
        (
            " The KV planned for the sessions may not fit: rerun the probe with "
            "more --layers or lower VLLM_KNAPSACK_SESSIONS."
            if _assumed.get("weights_from") == "probe"
            else " The KV planned for the sessions may not fit: run the probe "
            "(VLLM_KNAPSACK_PROBE=1; on several nodes see the README) or lower "
            "VLLM_KNAPSACK_SESSIONS."
        )
        if over > tolerance
        else "",
    )


def set_held(cal: Calibration, vllm_config) -> None:
    """KV tokens and sequences replicated KV and state are sized for: the
    VLLM_KNAPSACK_SESSIONS sessions (at least one) of the session tokens, and
    max_num_seqs sequences."""
    tokens = _assumed.get("tokens") or (
        envs.VLLM_KNAPSACK_SESSION_TOKENS or vllm_config.model_config.max_model_len
    )
    cal.kv_hold_tokens = max(envs.VLLM_KNAPSACK_SESSIONS, 1) * tokens
    cal.state_seqs = vllm_config.scheduler_config.max_num_seqs


def apply_probe(cal: Calibration, vllm_config, blocks: Iterable[Block] = ()) -> None:
    """Fill `cal` from the startup probe's result, if one matches this setup."""
    from vllm.model_executor.layers import tp_replication_probe

    result = tp_replication_probe.load_result(vllm_config)
    if result is None:
        logger.info(
            "TP replication: no probe result (VLLM_KNAPSACK_PROBE_RESULT); "
            "activations estimated and gains modeled."
        )
        return
    cal.act_peak_bytes = max(result["reserve_bytes"].values())
    # Real decoder layers past the probe's: the last probed layer's size, scaled
    # by their checkpoint size (a DeepSeek-V4.1 Engram layer is ~8x the others).
    lb = result["layer_bytes"]
    mc = vllm_config.model_config
    n = getattr(mc, "hf_text_config", mc.hf_config).num_hidden_layers
    if lb and vllm_config.parallel_config.pipeline_parallel_size == 1:
        ck = tp_checkpoint_layer_bytes(vllm_config, n)
        last = len(lb) - 1

        def size(i: int) -> float:
            if i <= last:
                return lb[i]
            if ck and ck[last] > 0:
                return lb[last] * ck[i] / ck[last]
            return lb[last]

        cal.tp_weight_bytes = int(
            result["other_weight_bytes"] + sum(size(i) for i in range(n))
        )
    step = result["step_s"]
    if step.get("tp") is not None and step.get("rep") is not None:
        _apply_probe_gains(cal, result, vllm_config, blocks)
    logger.info(
        "TP replication probe: decode step %s s at bs %d, ctx %d; prefill chunk %s "
        "s; %d layers; activations, graphs and non-torch %.2f GiB.",
        step,
        result["decode_bs"],
        result["ctx"],
        result.get("prefill_s"),
        result["layers"],
        cal.act_peak_bytes / 2**30,
    )


# What the gains are per: "decode step", or "request" when ISL/OSL weight them.
_objective = "decode step"


def _apply_probe_gains(
    cal: Calibration, result: dict, vllm_config, blocks: Iterable[Block] = ()
) -> None:
    """Per-layer gain and fixed cost from the probe, per request when
    VLLM_KNAPSACK_ISL/OSL say what a request is, else per decode step.

    A request = ISL / max_num_batched_tokens prefill chunks + OSL decode
    steps. Replicating any layer turns the canonical sparse top-k on and ShardQ
    off: a fixed cost, "tpdet_noshardq" - "tp". Per-layer gain: that - "rep".
    Per kind, from "rep:<kind>" (only that kind replicated). Gains are per
    block: over the blocks the probe's "rep" server built whole (all, or that
    kind's); results without those counts divide by the probe layers instead.
    """
    global _objective
    layers = result["layers"]
    already_canonical = envs.VLLM_DETERMINISTIC_SPARSE_TOPK or envs.VLLM_BATCH_INVARIANT
    blocks = list(blocks)

    counts: dict[str, int] = result.get("replicated") or {}
    class_counts: dict[str, int] = result.get("replicated_classes") or {}

    def kind_layers(kind: str) -> int:
        if "@" in kind:
            # 0 when the probe's cut model had no layer of that class.
            return class_counts.get(kind, 0)
        if counts:
            return counts.get(kind) or layers
        n = sum(1 for b in blocks if b.kind == kind and b.layer_idx < layers)
        return n or layers

    kind_gains: dict[str, list[float]] = {}
    # Cost classes whose decode difference the probe could not resolve: too few
    # of their layers in the cut model. They keep the kind's or every layer's gain.
    unresolved: set[str] = set()

    def cost(slow: list[float], fast: list[float]) -> float:
        # A fixed cost is never zeroed as noise: that would favor replication.
        return max(statistics.median(slow) - statistics.median(fast), 0.0)

    def phase(times: dict | None, what: str) -> tuple[float, float]:
        if not times or times.get("rep") is None:
            return 0.0, 0.0
        det, nsq = times.get("tpdet"), times.get("tpdet_noshardq")
        base = nsq or det or times["tp"]
        gain = probe_layer_gain_s(base, times["rep"], sum(counts.values()) or layers)
        for key, rep_times in times.items():
            if key.startswith("rep:") and rep_times is not None:
                kind = key[4:]
                if not kind_layers(kind) or kind in unresolved:
                    continue
                if "@" in kind and what == "decode step" and _within_noise(base, rep_times):
                    unresolved.add(kind)
                    logger.info(
                        "TP replication probe: %s (%d layers in the probe) is within "
                        "the noise; its layers take the gain of every layer replicated. "
                        "A probe with more layers (--layers) can resolve it.",
                        kind,
                        kind_layers(kind),
                    )
                    continue
                kind_gains.setdefault(kind, []).append(
                    probe_layer_gain_s(base, rep_times, kind_layers(kind))
                )
        if det and nsq and times.get("tp_noshardq"):
            # Plan "none" runs the better of ShardQ on and off: on a slow link
            # ShardQ can lose, and turning it off needs no replication.
            on, off = (
                (det, nsq) if already_canonical else (times["tp"], times["tp_noshardq"])
            )
            shardq_loss = probe_layer_gain_s(on, off, 1, f"ShardQ effect on the {what}")
            if shardq_loss > 0:
                logger.warning(
                    "TP replication probe: ShardQ slows the %s by %.1f us (%.0f%%) "
                    "here; plans are compared with plain TP without it. Consider "
                    "--attention-config '{\"sparse_mla_shard_q\": false}'.",
                    what,
                    shardq_loss * 1e6,
                    100 * shardq_loss / statistics.median(on),
                )
            none = off if shardq_loss > 0 else on
            return gain, cost(nsq, none)
        fixed = 0.0
        if det and not already_canonical:
            fixed += cost(det, times["tp"])
        if det and nsq:
            # TP layers of a partial plan lose ShardQ (prefill only).
            fixed += cost(nsq, det)
        return gain, fixed

    g_dec, c_dec = phase(result["step_s"], "decode step")
    dec_kinds = {k: g[0] for k, g in kind_gains.items()}
    kind_gains.clear()
    g_pf, c_pf = phase(result.get("prefill_s"), "prefill chunk")
    pf_kinds = {k: g[0] for k, g in kind_gains.items()}
    isl, osl = envs.VLLM_KNAPSACK_ISL, envs.VLLM_KNAPSACK_OSL
    if isl or osl:
        mbt = result.get("mbt") or vllm_config.scheduler_config.max_num_batched_tokens
        # A chunk's gain scales with its tokens (GEMMs, all-reduce bytes): a
        # request prefills ISL tokens, not ceil(ISL / mbt) full chunks. While it
        # decodes, the other DECODE_BS - 1 requests' prefills stall it too: the
        # planned DECODE_BS, not the batch a cached probe was timed at.
        running = max(envs.VLLM_KNAPSACK_DECODE_BS, 1)
        chunks = running * isl / mbt if isl and result.get("prefill_s") else 0
        # Under speculative decoding a step verifies 1 + k tokens per request
        # (as the probe measured it) and emits 1 + the accepted ones.
        accept = envs.VLLM_KNAPSACK_SPEC_ACCEPT
        if result.get("verify_tokens", 1) > 1 and accept <= 0:
            logger.warning(
                "TP replication: speculative decoding without "
                "VLLM_KNAPSACK_SPEC_ACCEPT; assuming no draft token accepted."
            )
        steps = osl / (1 + max(accept, 0.0))
        _objective = f"request ({chunks:.2f} prefill chunks + {steps:.0f} decode steps)"
    else:
        chunks, steps = 0, 1
        _objective = "decode step (no VLLM_KNAPSACK_ISL/OSL)"
    cal.layer_gain_s = chunks * g_pf + steps * g_dec
    cal.fixed_cost_s = chunks * c_pf + steps * c_dec
    cal.kind_gain_s = {
        k: chunks * pf_kinds.get(k, 0.0) + steps * dec_kinds.get(k, 0.0)
        for k in sorted(set(dec_kinds) | set(pf_kinds))
    }
    cal.decode_steps = steps
    cal.probe_seqs = result.get("decode_bs", 0)
    cal.probe_kv_tokens = cal.probe_seqs * result.get("ctx", 0)
    for k, g in cal.kind_gain_s.items():
        logger.info(
            "TP replication probe: %s %.1f us per layer and %s.", k, g * 1e6, _objective
        )
    logger.info(
        "TP replication probe: per layer %.1f us/decode step, %.1f us/prefill "
        "chunk; fixed %.1f us/decode step, %.1f us/prefill chunk.",
        g_dec * 1e6,
        g_pf * 1e6,
        c_dec * 1e6,
        c_pf * 1e6,
    )


def _diff_noise(tp: list[float], rep: list[float]) -> float:
    """3 standard errors of the difference of the medians (robust sigmas)."""
    import math
    import statistics

    def se(xs: list[float]) -> float:
        m = statistics.median(xs)
        mad = statistics.median(abs(x - m) for x in xs)
        return 1.2533 * 1.4826 * mad / math.sqrt(len(xs))

    return 3 * math.hypot(se(tp), se(rep))


def _within_noise(tp: list[float], rep: list[float]) -> bool:
    """A faster-replicated difference the rounds cannot tell from zero."""
    import statistics

    diff = statistics.median(tp) - statistics.median(rep)
    return 0 < diff <= _diff_noise(tp, rep)


def probe_layer_gain_s(
    tp: list[float], rep: list[float], layers: int, what: str = ""
) -> float:
    """Per-layer gain from the probe's rounds; a gain within the noise is 0.

    A cost (replication slower) is never zeroed: that would favor replication.
    Noise: 3 standard errors of the difference of the medians, from robust
    sigmas (1.4826 x median absolute deviation), so one outlier round cannot
    veto a real difference and ten rounds resolve less than one round's spread.
    """
    import statistics

    diff = statistics.median(tp) - statistics.median(rep)
    noise = _diff_noise(tp, rep)
    if 0 < diff <= noise:
        logger.info(
            "TP replication probe: step difference %.1f us is within the noise "
            "(%.1f us); %s.",
            diff * 1e6,
            noise * 1e6,
            f"{what} counted as zero" if what else "no layer counts as faster replicated",
        )
        return 0.0
    return diff / layers


def _ranges(layers: list[int]) -> str:
    out: list[list[int]] = []
    for i in layers:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(f"{a}-{b}" if a != b else f"{a}" for a, b in out) or "none"


def agree(cal: Calibration) -> Calibration:
    """Gather every TP rank's calibration and merge, so all ranks solve alike."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    gathered: list[Calibration | None] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, cal, group=group.cpu_group)
    return merge_calibrations(c for c in gathered if c is not None)


def agree_budget(budget: int) -> int:
    """The smallest budget of the TP ranks: each measures its own non-torch memory,
    and at the edge of the budget a different plan per rank deadlocks the step."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size == 1:
        return budget
    gathered: list[int | None] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, int(budget), group=group.cpu_group)
    budgets = [b for b in gathered if b is not None]
    agreed = min(budgets)
    if max(budgets) != agreed:
        logger.info(
            "TP replication budget: ranks measured %s GiB; all plan with %.2f GiB.",
            "/".join(f"{b / 2**30:.2f}" for b in budgets),
            agreed / 2**30,
        )
    return agreed


def calibrate(ar_sizes: list[int], iters: int = 50) -> Calibration:
    """Measure the TP all-reduce at `ar_sizes` bytes and the HBM bandwidth (and
    the host-to-device bandwidth when KV offload is on)."""
    return Calibration(
        ar_s={s: _time_allreduce(s, iters) for s in ar_sizes},
        hbm_bytes_per_s=_hbm_bandwidth(),
        h2d_bytes_per_s=(
            _h2d_bandwidth() if envs.VLLM_KNAPSACK_KV_OFFLOAD_GIB > 0 else 0.0
        ),
    )


def _time_events(fn, reps: int) -> float:
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    fn()
    torch.accelerator.synchronize()
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1e3 / reps


def _time_allreduce(nbytes: int, iters: int) -> float:
    """Seconds per all-reduce of `nbytes` (bf16), timed in a CUDA graph if possible."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.parallel_state import graph_capture

    tp = get_tp_group()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    x = torch.ones(max(1, nbytes // 2), dtype=torch.bfloat16, device=device)
    for _ in range(5):
        tp.all_reduce(x)
    try:
        graph = torch.cuda.CUDAGraph()
        with graph_capture(device) as ctx, torch.cuda.graph(graph, stream=ctx.stream):
            for _ in range(iters):
                tp.all_reduce(x)
        return _time_events(graph.replay, 5) / iters
    except Exception as e:  # Some communicators cannot be captured here.
        logger.warning("TP replication: AR timed eagerly, graph capture failed: %s", e)
        return _time_events(lambda: tp.all_reduce(x), iters)


def _h2d_bandwidth(nbytes: int = 1 << 28) -> float:
    """Pinned host-to-device copy bandwidth in bytes/s."""
    src = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    return nbytes / _time_events(lambda: dst.copy_(src, non_blocking=True), 10)


def _hbm_bandwidth(nbytes: int = 1 << 28) -> float:
    """Device-to-device copy bandwidth in bytes/s (read plus write)."""
    src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    seconds = _time_events(lambda: dst.copy_(src), 10)
    return 2 * nbytes / seconds
