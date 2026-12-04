"""Cold planner: pick the replication plan to launch with, from what the deployed vLLM patch can do.

Inputs: a calibrated all-reduce table for this node group (tar_*.txt or calib JSON), the platform's weight bandwidth,
the model (headers.json entry), TP degree, and the expected batch-size mix. For each plan the patch supports
(e.g. GLM-5.x-Next: none / mla / kda / all), predict the decode step time per batch size with the knapsack cost
model and pick the plan with the lowest expected step time that fits in memory.

    python3 tp_plan.py --model nvidia--GLM-5.3-Flash-NVFP4 --sku rtx --tar tar_rtx_multi.txt --tp 4 \
        --bs-mix 1:0.4,2:0.2,4:0.2,8:0.1,16:0.05,32:0.05
"""

import argparse
import json
import re

import knapsack as K

# Per model: plan name -> (env assignment, predicate over (block name, layer kind) choosing replicated blocks).
PLANS = {
    "nvidia--GLM-5.3-Flash-NVFP4": {
        "none": ("VLLM_GLM5NEXT_REPLICATE_MIXER=0", lambda b, kind: False),
        "mla": (
            "VLLM_GLM5NEXT_REPLICATE_MIXER=mla",
            lambda b, kind: b.endswith(".mixer") and kind == "mla",
        ),
        "kda": (
            "VLLM_GLM5NEXT_REPLICATE_MIXER=kda",
            lambda b, kind: b.endswith(".mixer") and kind == "kda",
        ),
        "all": (
            "VLLM_GLM5NEXT_REPLICATE_MIXER=all",
            lambda b, kind: b.endswith(".mixer"),
        ),
    },
    "MiniMaxAI--MiniMax-M3.1-Flash": {
        "none": ("VLLM_MINIMAX_M3_REPLICATE_ATTN=0", lambda b, kind: False),
        "attn": (
            "VLLM_MINIMAX_M3_REPLICATE_ATTN=1",
            lambda b, kind: b.endswith(".mixer"),
        ),
    },
    "local-inference-lab--Qwen3.8-Flash-Next-NVFP4": {
        "none": ("VLLM_QWEN4EXP_REPLICATE_MIXER=0", lambda b, kind: False),
        "mixer": (
            "VLLM_QWEN4EXP_REPLICATE_MIXER=1",
            lambda b, kind: b.endswith(".mixer"),
        ),
    },
    "nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": {
        "none": ("VLLM_NEMOTRON_H_REPLICATE_MIXER=0", lambda b, kind: False),
        "mixer": (
            "VLLM_NEMOTRON_H_REPLICATE_MIXER=1",
            lambda b, kind: kind in ("mamba", "attn"),
        ),
    },
    "nvidia--DeepSeek-V4.1-Flash-1017-NVFP4": {
        "none": ("VLLM_DSV41_REPLICATE_MIXER=0", lambda b, kind: False),
        "mixer": ("VLLM_DSV41_REPLICATE_MIXER=1", lambda b, kind: b.endswith(".mixer")),
    },
    "nvidia--Qwen3.8-27B-NVFP4": {
        "none": ("VLLM_QWEN3_5_REPLICATE_FFN=0", lambda b, kind: False),
        "ffn": ("VLLM_QWEN3_5_REPLICATE_FFN=1", lambda b, kind: b.endswith(".ffn")),
    },
    "meta-models--Muse-Spark-Open-816B-A42B-NVFP4": {
        "none": ("VLLM_MUSE_SPARK_REPLICATE_ATTN=0", lambda b, kind: False),
        "attn": (
            "VLLM_MUSE_SPARK_REPLICATE_ATTN=1",
            lambda b, kind: b.endswith(".mixer"),
        ),
    },
}


def layer_kind(model, block):
    """mla/kda for GLM-5.x-Next mixers (MTP layers are MLA); mamba/attn/moe for Nemotron-H layers
    (from the tensor names in headers.json); 'mixer' elsewhere."""
    if "Nemotron" in model and re.fullmatch(r"L\d+", block):
        names = {
            re.sub(r".*\.mixer\.", "", n).split(".")[0]
            for n in K.HDR[model]
            if re.search(rf"layers\.{block[1:]}\.mixer\.", n)
        }
        return (
            "moe"
            if "experts" in names
            else "mamba"
            if "in_proj" in names
            else "attn"
            if "q_proj" in names
            else "other"
        )
    if "GLM-5.3-Flash" in model and block.endswith(".mixer"):
        cfg = json.load(open(f"cfg_{model}.json"))
        full = set(
            cfg.get("text_config", cfg)["linear_attn_config"]["full_attn_layers"]
        )
        m = re.match(r"(L|mtp)(\d+)\.", block)
        return "mla" if m.group(1) == "mtp" or int(m.group(2)) in full else "kda"
    return "mixer"


def step_time(model, tab, sku, tp, bs, ctx, replicated):
    blocks, T = K.blocks_of(model, bs, ctx)
    msg = K.MODELS[model]["hidden"] * T * 2
    t = extra_mem = 0.0
    for b, x in blocks.items():
        d = 1 if b in replicated else tp
        work = max(
            (x["read"] + x["state"]) / d / sku["bw"], x["flops"] / d / sku["fp4"]
        )
        t += x["passes"] * (work + x["ar"] * K.tar(tab, d, msg))
        if d == 1:
            extra_mem += x["mem"] * (1 - 1 / tp)
    return t, extra_mem


def capacity(model, blocks, tp, replicated):
    """Per rank: KV bytes per token, recurrent bytes per sequence, weight bytes.
    TP splits KV heads down to one per rank (GQA) and never splits an MLA latent; replication stores all."""
    nkv = K.MODELS[model].get("nkv")
    kv = rec = w = 0.0
    for b, x in blocks.items():
        rep = b in replicated
        kv += x["kvtok"] / (1 if rep or not nkv else min(tp, nkv))
        rec += x["recseq"] / (1 if rep else tp)
        w += x["mem"] / (1 if rep else tp)
    return kv, rec, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sku", required=True, choices=K.SKUS)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument(
        "--ctx",
        type=int,
        default=262144,
        help="context per request (agentic default; 2304 = the 2048/256 benchmarks)",
    )
    ap.add_argument(
        "--kv-gib",
        type=float,
        default=None,
        help="KV memory per rank without replication, from vLLM's 'Available KV cache memory' "
        "(default: estimated from the SKU memory and the weights)",
    )
    ap.add_argument("--bs-mix", default="1:1")
    ap.add_argument(
        "--spec",
        type=int,
        default=None,
        help="draft tokens verified per step (overrides the model default)",
    )
    ap.add_argument(
        "--isl",
        type=int,
        default=0,
        help="prompt length; with --osl, adds the other requests' prefill steps",
    )
    ap.add_argument("--osl", type=int, default=256)
    ap.add_argument(
        "--spare-gb",
        type=float,
        default=None,
        help="memory per rank available for replication",
    )
    ap.add_argument(
        "--pcie-gbps",
        type=float,
        default=0.0,
        help="host->device bandwidth for streaming replicated weights from host RAM (0 = off)",
    )
    ap.add_argument(
        "--pcie-slowdown",
        type=float,
        default=0.07,
        help="compute slowdown while the stream saturates PCIe (measured 7%% on RTX PRO 6000)",
    )
    a = ap.parse_args()
    tab, sku = K.load_tar(a.tar), K.SKUS[a.sku]
    if a.spec is not None:
        K.MODELS[a.model]["mtp"] = a.spec
    mix = {int(k): float(v) for k, v in (p.split(":") for p in a.bs_mix.split(","))}
    blocks, _ = K.blocks_of(a.model, 1, a.ctx)
    kinds = {b: layer_kind(a.model, b) for b in blocks}
    print(f"model {a.model}  sku {a.sku}  TP{a.tp}  ctx {a.ctx}  bs mix {mix}")
    print(
        f"{'plan':>6} {'extra GiB':>9} "
        + " ".join(f"{'bs' + str(b):>8}" for b in sorted(mix))
        + "   expected   tok/s/user per bs"
        + f"   KiB/tok  sessions@{a.ctx // 1024}k"
    )
    kv0, _, w0 = capacity(a.model, blocks, a.tp, set())
    kv_gib = (
        a.kv_gib
        if a.kv_gib is not None
        else sku["mem_gb"] * 1e9 / 2**30
        - w0 / 2**30
        - 3.5  # activations + graphs, measured ~3.3
    )
    best = None
    for name, (env, pred) in PLANS[a.model].items():
        rep = {b for b in blocks if pred(b, kinds[b])}
        row, exp, mem = [], 0.0, 0.0
        if a.isl:  # one whole-prompt prefill step (no speculation), spread over the decode steps it interrupts
            spec = K.MODELS[a.model]["mtp"]
            K.MODELS[a.model]["mtp"] = 0
            t_pf, _ = step_time(a.model, tab, sku, a.tp, a.isl, 0, rep)
            K.MODELS[a.model]["mtp"] = spec
        for bs, w in sorted(mix.items()):
            t, mem = step_time(a.model, tab, sku, a.tp, bs, a.ctx, rep)
            if a.isl:
                t += (
                    (bs - 1) / a.osl * t_pf
                )  # each other request's prefill lands in one of its OSL decode steps
            row.append(t)
            exp += w * t
        fits = a.spare_gb is None or mem / 2**30 <= a.spare_gb
        kvt, rec, _ = capacity(a.model, blocks, a.tp, rep)
        sess = int(max(0.0, kv_gib * 2**30 - mem) // (a.ctx * kvt + rec))
        tps = [1 / t for t in row]  # one token per step per request without speculation
        print(
            f"{name:>6} {mem / 2**30:>9.1f} "
            + " ".join(f"{t * 1e3:>6.1f}ms" for t in row)
            + f"   {exp * 1e3:7.2f}ms   "
            + " ".join(f"{x:5.1f}" for x in tps)
            + f"   {kvt / 1024:7.1f}  {sess:>8d}"
            + ("" if fits else "  (does not fit)")
        )
        if fits and (best is None or exp < best[1]):
            best = (name, exp, env)
        if a.pcie_gbps and rep:
            # Streamed: the other ranks' weight shards come from host RAM, prefetched one layer ahead into a
            # staging buffer; VRAM reads as if replicated, no weight memory beyond the staging buffer. Stream a
            # fraction f of the replicated blocks: step time interpolates, the PCIe bytes must fit in the step.
            t0 = [
                step_time(a.model, tab, sku, a.tp, bs, a.ctx, set())[0]
                for bs in sorted(mix)
            ]
            wbytes = sum(
                x["mem"] * (1 - 1 / a.tp) for b, x in blocks.items() if b in rep
            )
            out = []
            for i, bs in enumerate(sorted(mix)):
                tn, tr = t0[i], row[i] - ((bs - 1) / a.osl * t_pf if a.isl else 0.0)
                best_f = (0.0, tn)
                for k in range(1, 21):
                    f = k / 20
                    t = tn + f * (tr - tn)
                    tp_ = f * wbytes / (a.pcie_gbps * 1e9)
                    t_eff = max(t * (1 + a.pcie_slowdown * min(1.0, tp_ / t)), tp_)
                    if t_eff < best_f[1]:
                        best_f = (f, t_eff)
                out.append(best_f)
            print(
                f"{'  stream':>6} {0.0:>9.1f} "
                + " ".join(f"{t * 1e3:>6.1f}ms" for _, t in out)
                + f"   stream {wbytes / 2**30:.1f} GiB/step at full; best fraction per bs "
                + " ".join(f"{f:.2f}" for f, _ in out)
            )
    print(
        f"\nKV memory per rank without replication: {kv_gib:.1f} GiB"
        + (" (estimated; pass --kv-gib from the vLLM log)" if a.kv_gib is None else "")
        + "; a replicated plan loses its extra weight GiB from it"
    )
    print(f"plan: {best[0]}  ->  export {best[2]}")


if __name__ == "__main__":
    main()
