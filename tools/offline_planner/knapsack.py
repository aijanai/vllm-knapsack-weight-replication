"""Which TP blocks to replicate (or run at a lower TP degree) to cut all-reduces.

Multiple-choice knapsack: each TP block (mixer, FFN/MoE, lookup) picks a degree d that
divides N. d=N is plain TP; d<N keeps N/d replicas of a d-way shard, so the block's AR
runs over d ranks (none if d=1) while every rank reads and stores 1/d of its weights.
Minimise decode step time subject to the spare memory per rank (DP over memory units).
"""

import argparse
import collections
import json
import math
import re

HDR = json.load(open("headers.json"))

SKUS = {
    # bw: weight streaming bandwidth per rank; mem: usable bytes per rank for weights + KV.
    # fp4: effective dense NVFP4 FLOP/s (assumed ~50% of spec); fp8 and bf16 run at 1/2 and 1/4 of it.
    "spark": dict(
        bw=200e9, mem_gb=110, kv_reserve_gb=10, fp4=250e12
    ),  # GB10, measured 195-208 GB/s
    "gb300": dict(
        bw=6.8e12, mem_gb=270, kv_reserve_gb=20, fp4=7500e12, mem_free_gib=248.15
    ),  # DGX Station GB300 (mem_free_gib: free at vLLM startup): ~85% of 8 TB/s HBM3e (assumed), 15 PF dense NVFP4 spec
    "rtx": dict(bw=1.5e12, mem_gb=94, kv_reserve_gb=10, fp4=1000e12),
    "rtx5090": dict(
        bw=1.5e12, mem_gb=30, kv_reserve_gb=4, fp4=800e12
    ),  # 32 GB GDDR7, ~85% of 1.79 TB/s (assumed)    # RTX PRO 6000, ~85% of 1.79 TB/s (assumed)
}

MODELS = {
    # mtp: draft tokens verified per step; mtp_passes: times each MTP layer runs per step.
    # rec: recurrent state bytes per seq per recurrent layer; kv: KV bytes per token per attention layer.
    # Capacity only: nkv = KV heads (None = MLA latent, whole on every rank already); kv_mem/rec_mem =
    # stored bytes when they differ from what the step time reads.
    "local-inference-lab--Qwen3.8-Flash-Next-NVFP4": dict(
        hidden=2560,
        E=512,
        k=10,
        mtp=3,
        mtp_passes=3,
        rec=48 * 128 * 128 * 4,
        kv=2 * 2 * 256 * 1,
        ctx_cap=2048,
        nkv=2,
        kv_mem=2 * 2 * 256 * 2,
    ),
    "nvidia--Qwen3.8-27B-NVFP4": dict(
        hidden=5120,
        E=0,
        k=0,
        mtp=3,
        mtp_passes=3,
        rec=48 * 128 * 128 * 4,
        kv=2 * 4 * 256 * 1,
        ctx_cap=None,
        nkv=4,
        kv_mem=2 * 4 * 256 * 2,
    ),
    "nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB": dict(
        hidden=4096,
        E=512,
        k=22,
        mtp=0,
        mtp_passes=0,
        rec=128 * 64 * 128 * 4,
        kv=2 * 2 * 128 * 1,
        ctx_cap=None,
        nkv=2,
    ),
    "nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": dict(
        hidden=4096,
        E=512,
        k=22,
        mtp=3,
        mtp_passes=3,
        rec=128 * 64 * 128 * 4,
        kv=2 * 2 * 128 * 1,
        ctx_cap=None,
        nkv=2,
    ),
    "MiniMaxAI--MiniMax-M3.1-Flash": dict(
        hidden=6144,
        E=128,
        k=4,
        mtp=0,
        mtp_passes=0,
        rec=0,
        kv=2 * 4 * 128 * 1,
        ctx_cap=2048,
        nkv=4,
        kv_mem=2 * 4 * 128 * 2,
    ),
    "nvidia--DeepSeek-V4.1-Flash-1017-NVFP4": dict(
        hidden=5120,
        E=384,
        k=6,
        mtp=3,
        mtp_passes=1,
        rec=0,
        kv=512,
        ctx_cap=512,
        nkv=None,
        offload=r"\.engram\.embed\.",
    ),
    "meta-models--Muse-Spark-Open-816B-A42B-NVFP4": dict(
        hidden=8192,
        E=256,
        k=8,
        mtp=0,
        mtp_passes=0,
        rec=0,
        kv=2 * 16 * 64 * 1,
        ctx_cap=None,
        nkv=16,
    ),
    "nvidia--GLM-5.3-NVFP4": dict(
        hidden=6144,
        E=256,
        k=8,
        mtp=4,
        mtp_passes=4,
        rec=0,
        kv=576,  # MLA latent 512 + rope 64, fp8 cache
        kv_mem=612,  # measured: 21.5 GiB of KV = 483,968 tokens per rank over 78 layers
        ctx_cap=2048,  # DSA top-k
        nkv=None,
        mtp_from=78,
    ),
    "nvidia--GLM-5.3-Flash-NVFP4": dict(
        hidden=4096,
        E=288,
        k=8,
        mtp=3,
        mtp_passes=3,
        rec=0,
        kv=576,
        ctx_cap=2048,
        nkv=None,
        kv_mem=576 * 2,
        rec_mem=64 * 128 * 128 * 4,  # MLA latent; KDA state (fp32)
        mtp_from=45,
    ),
    "nvidia--GLM-5.3-Flash-FP4-Local": dict(
        hidden=4096,
        E=288,
        k=8,
        mtp_passes=3,
        rec=0,
        kv=576,
        ctx_cap=2048,
        nkv=None,
        kv_mem=576,  # fp8 cache on the Station recipe
        mtp=0,  # its MTP layer does not load on knapsack-v9
        rec_mem=64 * 128 * 128 * 4,  # MLA latent; KDA state (fp32)
        mtp_from=45,
    ),
}
SKIP = re.compile(
    r"visual|vision|audio|patch_merge|multi_modal|mlp1\.|lm_head|^head\.|markov_head|aligner"
)
# Already replicated under TP: replicating them saves no AR.
REPL = re.compile(
    r"(norm|\.gate\.weight$|shared_expert_gate|e_score_correction|hyper_connection|hc_(attn|ffn)_fn|A_log|dt_bias|\.D$|conv1d|"
    r"layer_multipliers|ngram_heads|_scale_2$|input_scale$|global_scale$|index_qk_proj|indexer)"
)


def blocks_of(name, bs, ctx):
    cfg = MODELS[name]
    T = bs * (1 + cfg["mtp"])  # tokens per target forward (MTP verify)
    off = re.compile(cfg["offload"]) if cfg.get("offload") else None
    out = collections.defaultdict(
        lambda: dict(
            mem=0.0,
            read=0.0,
            exp=0.0,
            ar=1,
            passes=1,
            kind="",
            state=0.0,
            kvtok=0.0,
            recseq=0.0,
            fl=0.0,
            efl=0.0,
        )
    )
    # Linear-attention mixers named like attention (GLM KDA: self_attn.k_proj next to q/k/v_conv1d).
    lin = {
        m.group(1)
        for k in HDR[name]
        for m in [re.search(r"layers\.(\d+)\.self_attn\.[qkv]_conv1d", k)]
        if m
    }
    for k, (dt, sh, nb) in HDR[name].items():
        if SKIP.search(k) or REPL.search(k):
            continue
        if off and off.search(k):
            continue  # lives in host memory (e.g. DSV4 engram tables)
        m = re.match(r"mtp\.(\d+)\.", k) or re.search(r"\bmtp\.layers\.(\d+)\.", k)
        mtp = bool(m) or k.startswith("mtp.") or ".mtp." in k
        L = (
            m.group(1)
            if m
            else (
                re.search(r"layers\.(\d+)\.", k).group(1)
                if re.search(r"layers\.(\d+)\.", k)
                else "-"
            )
        )
        if not mtp and L.isdigit() and int(L) >= cfg.get("mtp_from", 10**6):
            mtp = True  # GLM: the MTP layer is model.layers.<num_hidden_layers>
        pre = "mtp" if mtp else "L"
        if re.search(r"embed_tokens|backbone\.embeddings|^embed\.weight", k):
            b, kind = "embed", "lookup"
        elif ".ple." in k:
            b, kind = "ple", "lookup"
        elif ".engram." in k:
            b, kind = f"{pre}{L}.engram", "lookup"
        elif ".backbone." in k:  # Nemotron: one block per layer
            b, kind = f"{pre}{L}", "layer"
        elif re.search(r"experts|\.mlp\.|block_sparse_moe|shared_expert|\.ffn\.", k):
            b, kind = f"{pre}{L}.ffn", "ffn"
        elif re.search(r"self_attn|linear_attn|\.attn\.", k):
            b, kind = f"{pre}{L}.mixer", "mixer"
        elif mtp:
            b, kind = "mtp.fc", "dense"
        else:
            continue
        x = out[b]
        x["mem"] += nb
        x["kind"] = x["kind"] or kind
        if mtp:
            x["passes"] = cfg["mtp_passes"] or 1
        if kind == "lookup" and "embed" in k and "proj" not in k:
            pass  # one row per token: no streaming read
        elif (
            re.search(
                r"(experts\.\d+\.|experts\.(gate_up_proj|down_proj|w1|w2|w3)(_weight_scale)?$)",
                k,
            )
            and "shared" not in k
        ):
            x["exp"] += nb
        else:
            x["read"] += nb
        if dt in WCOST and not k.endswith("scale") and kind != "lookup":
            n = math.prod(sh) * (
                2 if dt in ("U8", "I8") else 1
            )  # packed FP4: two params per byte
            fl = 2 * n * WCOST[dt]  # fp4-equivalent FLOPs per token
            if (
                re.search(
                    r"(experts\.\d+\.|experts\.(gate_up_proj|down_proj|w1|w2|w3)(_weight_scale)?$)",
                    k,
                )
                and "shared" not in k
            ):
                x["efl"] += fl
            else:
                x["fl"] += fl
        if "linear_attn.in_proj_qkv.weight" in k or re.search(
            r"backbone\.layers\.\d+\.mixer\.in_proj\.weight$", k
        ):
            x["state"] = cfg["rec"] * bs * 2  # recurrent state read + write per step
            x["recseq"] = cfg.get("rec_mem", cfg["rec"])
        if re.search(
            r"(self_attn|\.attn)\.(k_proj|wkv|kv_a_proj_with_mqa)\.weight$|mixer\.k_proj\.weight$",
            k,
        ):
            c = min(ctx, cfg["ctx_cap"] or ctx)
            x["state"] = cfg["kv"] * c * bs
            if L in lin and not mtp:
                x["recseq"] = cfg.get("rec_mem", cfg["rec"])
            else:
                x["kvtok"] = cfg.get("kv_mem", cfg["kv"])
    if "mtp.fc" in out:
        out["mtp.fc"]["ar"] = 0  # column-parallel only, no AR of its own
    if "embed" in out:
        out["embed"]["ar"] = 1 + cfg["mtp"]  # target + every draft looks up embeddings
    E, kk = cfg["E"], cfg["k"]
    for x in out.values():
        if x["exp"]:
            x["read"] += x["exp"] * (1 - (1 - kk / E) ** T if E else 1)
        x["flops"] = T * (x["fl"] + x["efl"] * (kk / E if E else 1))
    return out, T


# FLOP cost multiplier per weight dtype relative to NVFP4 (U8/I8 here are packed FP4).
WCOST = {"U8": 1, "I8": 1, "F8_E4M3": 2, "BF16": 4, "F16": 4, "F32": 8}


COL = 2  # 2 = graph min, 3 = graph p50


def load_tar(path):
    """t_AR[d] = {bytes: seconds}; first table per degree wins. d=1 -> 0."""
    tab = collections.defaultdict(dict)
    cur = None
    for line in open(path):
        if line.startswith("== TP"):
            d = int(line.split()[1][2:])
            cur = d if d not in tab else None
            continue
        f = line.split()
        if cur and len(f) >= 4 and f[0].isdigit():
            tab[cur][int(f[1])] = float(f[COL].rstrip("us")) * 1e-6
    return tab


def tar(tab, d, nbytes):
    if d == 1:
        return 0.0
    pts = sorted(tab[d].items())
    if nbytes <= pts[0][0]:
        return pts[0][1]
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if nbytes <= b1:
            w = (math.log(nbytes) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return t0 + w * (t1 - t0)
    return pts[-1][1] * nbytes / pts[-1][0]


def solve(name, N, bs, ctx, spare_gb, tab, bw, unit=64e6, fp4=None):
    blocks, T = blocks_of(name, bs, ctx)
    msg = MODELS[name]["hidden"] * T * 2
    degrees = [d for d in (1, 2, 4, 8) if N % d == 0 and d in tab or d in (1, N)]
    items = []
    for b, x in blocks.items():
        opts = []
        for d in sorted(set(degrees)):
            mem = (
                x["mem"] + x["state"] / 2
            ) / d  # state/2: one resident copy of what we r+w
            work = max(
                (x["read"] + x["state"]) / d / bw, x["flops"] / d / fp4
            )  # roofline per block
            t = x["passes"] * (work + x["ar"] * tar(tab, d, msg))
            opts.append((d, mem, t))
        items.append((b, x, opts))
    base_t = sum(o[-1][2] for _, _, o in items)
    base_mem = sum(o[-1][1] for _, _, o in items)
    ar_base = sum(x["passes"] * x["ar"] * tar(tab, N, msg) for _, x, _ in items)
    cap = max(0, int(spare_gb * 1e9 / unit))
    INF = float("inf")
    best = [INF] * (cap + 1)
    best[0] = 0.0
    choice = []
    for b, x, opts in items:
        nb = [INF] * (cap + 1)
        ch = [None] * (cap + 1)
        base = opts[-1]
        for c in range(cap + 1):
            if best[c] == INF:
                continue
            for d, mem, t in opts:
                c2 = c + max(0, math.ceil((mem - base[1]) / unit))
                if c2 <= cap and best[c] + t < nb[c2]:
                    nb[c2] = best[c] + t
                    ch[c2] = (c, d)
        best = nb
        choice.append(ch)
    c = min(range(cap + 1), key=lambda i: best[i])
    used = c * unit
    picks = {}
    for (b, x, opts), ch in zip(reversed(items), reversed(choice)):
        pc, d = ch[c]
        picks[b] = d
        c = pc
    # PP over N ranks: every block at full width on its stage, no per-layer AR; ~N-1 stage hops per forward.
    fwd = 1 + MODELS[name]["mtp"]
    full_t = sum(o[0][2] for _, _, o in items)  # d=1 option = no AR
    pp_t = full_t + (N - 1) * tar(tab, 2, msg) * fwd
    full_mem = sum(o[0][1] for _, _, o in items)
    return dict(
        T=T,
        msg=msg,
        base_t=base_t,
        best_t=min(best),
        base_mem=base_mem,
        used=used,
        pp_t=pp_t,
        full_mem=full_mem,
        ar_base=ar_base,
        picks={b: d for b, d in picks.items() if d != N},
        blocks=blocks,
    )


def summarize(picks, blocks):
    kinds = collections.Counter()
    for b, d in picks.items():
        k = blocks[b]["kind"] if b != "embed" else "embed"
        kinds[f"{k}@d{d}"] += 1
    return ", ".join(f"{v}x{k}" for k, v in sorted(kinds.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--sku", choices=SKUS, required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--ctx", type=int, default=2304)
    ap.add_argument("--bs", type=int, nargs="*", default=[1, 4, 8, 32, 64])
    args = ap.parse_args()
    sku = SKUS[args.sku]
    tab = load_tar(args.tar)
    for name in args.models:
        for N in sorted(tab):
            for bs in args.bs:
                r = solve(name, N, bs, args.ctx, 0, tab, sku["bw"], fp4=sku["fp4"])
                spare = sku["mem_gb"] - sku["kv_reserve_gb"] - r["base_mem"] / 1e9
                if spare < 0:
                    print(
                        f"{name[:44]:44s} {args.sku} TP{N} bs{bs:<3d} does not fit ({r['base_mem'] / 1e9:.0f} GB/rank)"
                    )
                    break
                r = solve(name, N, bs, args.ctx, spare, tab, sku["bw"], fp4=sku["fp4"])
                gain = r["base_t"] - r["best_t"]
                print(
                    f"{name[:44]:44s} {args.sku} TP{N} bs{bs:<3d} T={r['T']:<4d} step~{r['base_t'] * 1e3:6.1f}ms "
                    f"AR {r['ar_base'] * 1e3:5.2f}ms gain {gain * 1e3:6.2f}ms ({gain / r['base_t'] * 100:4.1f}%) "
                    f"| PP{N} {r['pp_t'] * 1e3:6.1f}ms fits1={'Y' if r['full_mem'] / 1e9 < sku['mem_gb'] - sku['kv_reserve_gb'] else 'N'} "
                    f"| spare {spare:5.1f}GB used {r['used'] / 1e9:5.1f}GB  {summarize(r['picks'], r['blocks'])}"
                )
