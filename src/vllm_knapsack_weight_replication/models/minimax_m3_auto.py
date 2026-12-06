# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online planner on MiniMax-M3: every attention layer replicated, or none.

The MiniMax-M3 pull request (`models.minimax_m3`) sets the indexer and the KV
layout for the whole model, so the plan is all-or-nothing: under
VLLM_KNAPSACK_PLAN the switch VLLM_KNAPSACK_MINIMAX_M3_ATTN reads this choice.
`auto` makes it when the model is built, from the planner's calibration and
memory budget: replicating multiplies the attention KV per token (each rank
holds every KV head), and it is chosen only if it fits and the modeled gain per
request is positive. The probe does not cut MiniMax-M3 to a few layers yet (its
decoder config sits in `text_config`), so the gains are modeled, not measured.
"""

import functools
import math
import os
import time
from typing import Any

from vllm_knapsack_weight_replication import _patching, _transplant

FLAG = "VLLM_KNAPSACK_PLAN"
SWITCH = "VLLM_KNAPSACK_MINIMAX_M3_ATTN"
KIND = "minimax_m3_attn"
_MODEL = "vllm.models.minimax_m3.nvidia.model"
_PLANNER = "vllm.model_executor.layers.tp_replication_planner"

# The auto choice of this process, made when the model is built.
_auto_choice = False


def _planner() -> Any:
    import importlib

    return importlib.import_module(_PLANNER)


def _mode() -> str:
    return os.getenv(FLAG, "").strip()


def explicit_layers(spec: str) -> set[int] | None:
    """Layers an explicit plan names for MiniMax-M3 attention (kind
    `minimax_m3_attn` or `*`); None for "all"."""
    layers: set[int] = set()
    if spec == "none":
        return layers
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        kind, _, ranges = part.partition(":")
        if kind.strip() not in (KIND, "*"):
            continue
        if ranges.strip() == "all":
            return None
        layers |= _planner().parse_spec(f"x:{ranges}").get("x", set())
    return layers


def replicate_attention(legacy: bool) -> bool:
    """What VLLM_KNAPSACK_MINIMAX_M3_ATTN means: the switch with no plan, the
    auto choice under "auto", else whether the explicit plan names the layers."""
    mode = _mode()
    if not mode:
        return legacy
    if mode == "auto":
        return _auto_choice
    layers = explicit_layers(mode)
    return layers is None or bool(layers)


def check_explicit(spec: str, num_layers: int) -> bool:
    """Validate an explicit plan against the model: all layers or none."""
    layers = explicit_layers(spec)
    if layers is None or not layers:
        return layers is None
    if not set(range(num_layers)) <= layers:
        raise ValueError(
            f"VLLM_KNAPSACK_PLAN={spec!r}: MiniMax-M3 replicates every attention "
            f"layer or none ({KIND}:all or none), not a subset of its {num_layers}."
        )
    return True


def kv_bytes_per_token(vllm_config, cfg, num_kv_heads: int) -> int:
    """Main K/V bytes per token of one attention layer, as vLLM sizes its page."""
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    cache_dtype = vllm_config.cache_config.cache_dtype
    block = vllm_config.cache_config.block_size or 16
    spec = AttentionSpec(
        block_size=block,
        num_kv_heads=num_kv_heads,
        head_size=cfg.head_dim,
        head_size_v=cfg.head_dim,
        dtype=kv_cache_dtype_str_to_dtype(cache_dtype, vllm_config.model_config),
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
    )
    return spec.page_size_bytes // block


def indexer_bytes_per_token(vllm_config, cfg) -> int:
    """Index-key bytes per token of one sparse layer: one vector, never sharded."""
    dtype = vllm_config.attention_config.resolve_indexer_kv_dtype("bf16")
    d = cfg.index_head_dim
    if dtype == "nvfp4":
        return d // 2 + d // 16
    return d * (1 if dtype in ("fp8", "fp8_e4m3") else 2)


def kv_heads_per_rank(total: int, tp: int) -> int:
    return max(1, total // tp)


def _shares(cfg, tp: int) -> dict[str, float]:
    """Part of each attention projection one rank holds in plain TP."""
    kv = kv_heads_per_rank(cfg.num_key_value_heads, tp) / cfg.num_key_value_heads
    # index_k is one head, replicated in plain TP too; index_q shards like KV.
    return {"index_k": 1.0, "index_q": kv, "k_proj": kv, "v_proj": kv,
            "q_proj": 1 / tp, "o_proj": 1 / tp}  # fmt: skip


def _kind(name: str) -> str | None:
    # index_* first: "index_q_proj" also contains "q_proj".
    for kind in ("index_k", "index_q", "k_proj", "v_proj", "q_proj", "o_proj"):
        if f".{kind}" in name:
            return kind
    return None


def attention_params(cfg) -> dict[str, int]:
    """Parameters of each attention projection of one layer (config shapes)."""
    h, hd = cfg.hidden_size, cfg.head_dim
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    out = {"q_proj": h * q, "k_proj": h * kv, "v_proj": h * kv, "o_proj": q * h}
    if getattr(cfg, "index_n_heads", 0):
        out["index_q"] = h * cfg.index_n_heads * cfg.index_head_dim
        out["index_k"] = h * cfg.index_head_dim
    return out


def extra_weight_bytes(vllm_config, cfg, tp: int, layers: range) -> tuple[int, str]:
    """Weight bytes per rank that replicating `layers`' attention adds, and
    where they come from: the checkpoint headers, else config shapes."""
    import regex as re

    shares = _shares(cfg, tp)
    path = _local_checkpoint(vllm_config.model_config)
    if path:
        layer = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.")

        def keep(kind: str):
            def f(name: str) -> bool:
                m = layer.search(name)
                return (
                    m is not None
                    and "vision" not in name
                    and int(m.group(1)) in layers
                    and _kind(name) == kind
                )

            return f

        safetensors_bytes = _planner().safetensors_bytes
        by_kind = {k: safetensors_bytes(path, keep(k)) for k in shares}
        if any(by_kind.values()):
            extra = sum(b * (1 - shares[k]) for k, b in by_kind.items())
            return int(extra), "checkpoint"
    import torch

    itemsize = torch.get_default_dtype().itemsize
    params = attention_params(cfg)
    extra = sum(n * (1 - shares[k]) for k, n in params.items()) * itemsize
    return int(extra * len(layers)), "config shapes"


def _local_checkpoint(mc) -> str | None:
    model = str(mc.model)
    if os.path.isdir(model):
        return model
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            model,
            revision=mc.revision,
            local_files_only=True,
            allow_patterns=["*.safetensors"],
        )
    except Exception:
        return None


def modeled_gain_s(
    cfg,
    tp: int,
    sparse: list[bool],
    extra_bytes: int,
    kv_extra_layer: int,
    ar_dec_s: float,
    ar_pf_s: float,
    hbm: float,
    flops: float,
    decode_bs: int,
    ctx: int,
    mbt: int,
    chunks: int,
    steps: float,
) -> tuple[float, float, float]:
    """Seconds saved by replicating every attention layer of a stage:
    (per request, per decode step, per prefill chunk).

    Decode: one all-reduce per layer dropped, minus the extra weights and the
    extra KV heads read. Prefill: the chunk's all-reduce dropped, minus the
    attention FLOPs every rank now runs for all heads.
    """
    window = cfg.index_topk_blocks * cfg.index_block_size
    params = attention_params(cfg)
    shares = _shares(cfg, tp)
    extra_params = sum(n * (1 - shares[k]) for k, n in params.items())
    heads = cfg.num_attention_heads * cfg.head_dim * (1 - 1 / tp)
    dec = -extra_bytes / hbm
    pf = 0.0
    for is_sparse in sparse:
        read = min(ctx, window) if is_sparse else ctx
        dec += ar_dec_s - decode_bs * read * kv_extra_layer / hbm
        seen = ctx // 2 + mbt // 2
        seen = min(seen, window) if is_sparse else seen
        pf += ar_pf_s - (2 * mbt * extra_params + 4 * mbt * seen * heads) / flops
    return chunks * pf + steps * dec, dec, pf


def decide(fits: bool, gain_s: float) -> bool:
    """All-or-nothing: replicate only if it fits and saves time."""
    return fits and gain_s > 0


def _matmul_flops(n: int = 4096) -> float:
    """BF16 GEMM throughput in FLOP/s (a lower bound for FP8 weights)."""
    import torch

    a = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    return 2 * n**3 / _planner()._time_events(lambda: a @ b, 10)


def _agree_min(*values: float) -> list[float]:
    """Per-value minimum over the TP ranks, so every rank decides alike."""
    import torch
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    gathered: list[Any] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, values, group=group.cpu_group)
    return [min(v[i] for v in gathered) for i in range(len(values))]


def plan(vllm_config) -> bool:
    """Under "auto": replicate every attention layer of MiniMax-M3, or none."""
    import torch
    import vllm.envs as envs
    from vllm.distributed import (
        get_pp_group,
        get_tensor_model_parallel_world_size,
    )
    from vllm.distributed.utils import get_pp_indices
    from vllm.logger import init_logger
    from vllm.models.minimax_m3.common.replicate import unsupported_layout

    logger = init_logger(_PLANNER)
    P = _planner()
    tp = get_tensor_model_parallel_world_size()
    if tp == 1:
        return False
    if reason := unsupported_layout(vllm_config.parallel_config):
        logger.info(
            "TP replication plan: %s none (not supported with %s).", KIND, reason
        )
        return False
    start_s = time.perf_counter()
    cfg = vllm_config.model_config.hf_text_config
    pp = get_pp_group()
    start, end = get_pp_indices(cfg.num_hidden_layers, pp.rank_in_group, pp.world_size)
    layers = range(start, end)
    sparse_ids = {i for i, t in enumerate(cfg.layer_types) if t == "minimax_m3_sparse"}
    sparse = [i in sparse_ids for i in layers]

    kv_total = cfg.num_key_value_heads
    kv_tp_layer = kv_bytes_per_token(vllm_config, cfg, kv_heads_per_rank(kv_total, tp))
    kv_rep_layer = kv_bytes_per_token(vllm_config, cfg, kv_total)
    idx = indexer_bytes_per_token(vllm_config, cfg)
    kv_tp = kv_tp_layer * len(layers) + idx * sum(sparse)
    kv_rep = kv_rep_layer * len(layers) + idx * sum(sparse)
    extra_w, source = extra_weight_bytes(vllm_config, cfg, tp, layers)

    sc = vllm_config.speculative_config
    verify = 1 + (sc.num_speculative_tokens if sc is not None else 0)
    itemsize = torch.get_default_dtype().itemsize
    mbt = vllm_config.scheduler_config.max_num_batched_tokens
    ar_dec = envs.VLLM_KNAPSACK_DECODE_BS * verify * cfg.hidden_size * itemsize
    ar_pf = mbt * cfg.hidden_size * itemsize
    cal = P.calibrate(sorted({ar_dec, ar_pf}))
    logger.info(
        "TP replication: the probe does not cut MiniMax-M3 yet; activations "
        "estimated and gains modeled."
    )
    cal = P.agree(cal)

    # Plain TP with its KV first; replicating adds the weights and the KV growth.
    budget = P.memory_budget(vllm_config, kv_tp, None, None, kv_tp_layer + idx)
    sessions = envs.VLLM_KNAPSACK_SESSIONS
    tokens = envs.VLLM_KNAPSACK_SESSION_TOKENS or vllm_config.model_config.max_model_len
    draft_delta = (
        P.draft_memory(vllm_config, kv_rep_layer + idx, False)[1]
        - P.draft_memory(vllm_config, kv_tp_layer + idx, False)[1]
    )
    kv_delta = 0
    if sessions > 0 and "kv_fixed" not in P._assumed:
        kv_delta = sessions * tokens * (kv_rep - kv_tp + draft_delta)
    flops, budget = _agree_min(_matmul_flops(), float(budget))
    cost = extra_w + kv_delta
    logger.info(
        "TP replication budget: %s all needs %.2f GiB more weights (%s) + %.2f GiB "
        "more KV (%d sessions x %d tokens x %d -> %d B/token, x%.1f) = %.2f GiB "
        "of %.2f GiB.%s",
        KIND,
        extra_w / 2**30,
        source,
        kv_delta / 2**30,
        sessions,
        tokens,
        kv_tp,
        kv_rep,
        kv_rep_layer / kv_tp_layer,
        cost / 2**30,
        budget / 2**30,
        "" if sessions > 0 else " KV growth not charged without SESSIONS.",
    )

    isl, osl = envs.VLLM_KNAPSACK_ISL, envs.VLLM_KNAPSACK_OSL
    if isl or osl:
        chunks = math.ceil(isl / mbt) if isl else 0
        steps = osl / (1 + max(envs.VLLM_KNAPSACK_SPEC_ACCEPT, 0.0))
        objective = f"request ({chunks} prefill chunks + {steps:.0f} decode steps)"
        ctx = isl + osl // 2
    else:
        chunks, steps = 0, 1.0
        objective = "decode step (no VLLM_KNAPSACK_ISL/OSL)"
        ctx = envs.VLLM_KNAPSACK_SESSION_TOKENS or 2048
    gain, dec, pf = modeled_gain_s(
        cfg, tp, sparse, extra_w, kv_rep_layer - kv_tp_layer,
        cal.ar_s[ar_dec], cal.ar_s[ar_pf], cal.hbm_bytes_per_s, flops,
        envs.VLLM_KNAPSACK_DECODE_BS, ctx, mbt, chunks, steps,
    )  # fmt: skip
    fits = cost <= budget
    choice = decide(fits, gain)
    if choice and kv_delta:
        P._assumed["kv_bytes"] = P._assumed.get("kv_bytes", 0) + kv_delta
    logger.info(
        "TP replication plan: %s %s (%d layers); modeled %.3f ms saved per %s "
        "(%.1f us/decode step, %.1f us/prefill chunk)%s; AR %s, HBM %.0f GB/s, "
        "%.0f TFLOPS; decided in %.2f s.",
        KIND,
        "all" if choice else "none",
        len(layers),
        gain * 1e3,
        objective,
        dec * 1e6,
        pf * 1e6,
        "" if fits else "; does not fit the budget",
        ", ".join(f"{s} B {t * 1e6:.1f} us" for s, t in cal.ar_s.items()),
        cal.hbm_bytes_per_s / 1e9,
        flops / 1e12,
        time.perf_counter() - start_s,
    )
    return choice


def _decide_at_build(original: Any) -> Any:
    @functools.wraps(original)
    def __init__(self, *, vllm_config, prefix: str = ""):
        global _auto_choice
        mode = _mode()
        cfg = vllm_config.model_config.hf_text_config
        if mode == "auto":
            _auto_choice = plan(vllm_config)
        elif mode:
            from vllm.logger import init_logger

            replicate = check_explicit(mode, cfg.num_hidden_layers)
            init_logger(_PLANNER).info(
                "TP replication plan: %s %s (VLLM_KNAPSACK_PLAN=%s).",
                KIND,
                "all" if replicate else "none",
                mode,
            )
        original(self, vllm_config=vllm_config, prefix=prefix)
        if mode and replicate_attention(False):
            from vllm.model_executor.layers.tp_replication import log_tp_replication

            log_tp_replication(
                "MiniMax-M3 attention",
                self.layers[self.start_layer : self.end_layer],
                ("self_attn",),
            )

    return __init__


def _wrap_model(mod: Any) -> None:
    _patching.require(mod.__name__, "MiniMaxM3Model.__init__")
    _patching.wrap_method(mod.MiniMaxM3Model, "__init__", _decide_at_build)


def is_minimax_m3(model: str, revision: str | None = None) -> bool:
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    try:
        config = get_hf_file_to_dict("config.json", model, revision) or {}
    except Exception:
        return False
    return str(config.get("model_type", "")).startswith("minimax_m3") or any(
        str(a).startswith("MiniMaxM3") for a in config.get("architectures") or ()
    )


def _no_probe(original: Any) -> Any:
    def cmd(args):
        model = getattr(args, "model_tag", None) or getattr(args, "model", None)
        if (
            _mode() == "auto"
            and os.getenv("VLLM_KNAPSACK_PROBE", "0") not in ("", "0")
            and model
            and is_minimax_m3(str(model), getattr(args, "revision", None))
        ):
            from vllm.logger import init_logger

            init_logger(_PLANNER).info(
                "TP replication: the probe does not cut MiniMax-M3 yet; "
                "skipped, the plan models the gains."
            )
            os.environ["VLLM_KNAPSACK_PROBE"] = "0"
        return original(args)

    return cmd


def _wrap_serve(mod: Any) -> None:
    _patching.require(mod.__name__, "ServeSubcommand.cmd")
    cls = mod.ServeSubcommand
    wrapped = _patching._wrap(cls.__dict__["cmd"].__func__, _no_probe)
    if wrapped is not None:
        cls.cmd = staticmethod(wrapped)


def _wrap_switch() -> None:
    import vllm.envs as envs

    read = envs.environment_variables[SWITCH]
    if getattr(read, "_vllm_knapsack_minimax_plan", False):
        return

    def switch() -> bool:
        return replicate_attention(read())

    switch._vllm_knapsack_minimax_plan = True  # type: ignore[attr-defined]
    envs.environment_variables[SWITCH] = switch


def apply() -> None:
    _wrap_switch()
    _transplant.after_import(_MODEL, _wrap_model)
    # Registered after models.dsa_auto's: runs before its probe launch.
    _transplant.after_import("vllm.entrypoints.cli.serve", _wrap_serve)
