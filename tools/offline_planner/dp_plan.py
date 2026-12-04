"""Per-layer layout planner over N ranks: every block is TP-sharded, replicated, DP-split or (MoE) expert-parallel.

The residual is FULL (every rank holds every token) or SPLIT (each rank holds its own requests). TP and replicated
blocks read FULL, DP and EP blocks read SPLIT; SPLIT -> FULL costs an all-gather, FULL -> SPLIT is free. A
multiple-choice knapsack over the blocks, in model order, picks the fastest layout whose weights fit per rank.
With --sessions S the budget also holds the KV of S sessions at --ctx, charged per block: a DP block keeps only
its rank's sessions, a TP block shards it only across KV heads (MLA latents stay whole), a replicated one keeps all.
Activations are charged per plan: ACT_FIXED + ACT_PER_KTOK per 1024 --mbt tokens + ACT_PER_KTOK_MOE per 1024
tokens a rank's MoE sees in one prefill step, --mbt for TP/replication, N x --mbt with any DP or EP block (all-gathered). Prefills (--isl) run in --mbt chunks,
priced with the K4b calibration (PF_COMPUTE, PF_COMM, CANON_TOPK for replicated DSA mixers).
EP follows vLLM's allgather_reducescatter all2all: one all-gather plus one reduce-scatter, about one all-reduce.
"""

import argparse
import json
import math
import re

import knapsack as K

HEAD = re.compile(r"lm_head\.weight$|^head\.weight$")


def order(b):
    m = re.match(r"(L|mtp)(\d+)(?:\.(\w+))?$", b)
    if m:
        sub = {"engram": 0, "mixer": 1, "ffn": 2}.get(m.group(3) or "", 1)
        return (1 if m.group(1) == "L" else 3, int(m.group(2)), sub)
    return {"embed": (0, 0, 0), "ple": (0, 1, 0), "head": (2, 0, 0)}.get(b, (3, -1, 0))


def head_block(model):
    """lm_head (SKIP in knapsack.py): bytes, FLOPs per token, vocab."""
    mem = fl = vocab = 0
    for k, (dt, sh, nb) in K.HDR[model].items():
        if HEAD.search(k):
            mem += nb
            fl += 2 * math.prod(sh) * K.WCOST.get(dt, 4)
            vocab = sh[0]
    return mem, fl, vocab


def small_replicated(model):
    """Norms, gates, indexers... (REPL in knapsack.py): whole on every rank in every layout."""
    return sum(
        nb
        for k, (dt, sh, nb) in K.HDR[model].items()
        if K.REPL.search(k) and not K.SKIP.search(k)
    )


class Model:
    def __init__(self, model, n, tab, sku, ctx, spec, on_gpu, roof=1.0, sessions=0):
        self.m, self.n, self.tab, self.sku, self.ctx = model, n, tab, sku, ctx
        self.sessions = sessions  # sessions at ctx whose KV every block is charged for
        self.allowed = None  # restrict per-block choices, e.g. {"tp", "rep"}
        self.roof = roof  # measured steps run slower than the roofline (1.77 on RTX PRO DSV4.1 TP8)
        cfg = K.MODELS[model]
        if spec is not None:
            cfg["mtp"] = spec
        if on_gpu:
            cfg.pop("offload", None)  # e.g. DSV4.1 engram tables with cpu_offload false
        self.cfg = cfg
        blocks, _ = K.blocks_of(model, 1, ctx)
        self.names = sorted(
            (b for b in blocks if cfg["mtp"] or not b.startswith("mtp")), key=order
        )
        self.names.insert(
            next(i for i, b in enumerate(self.names) if order(b) > (2, 0, 0))
            if any(order(b) > (2, 0, 0) for b in self.names)
            else len(self.names),
            "head",
        )
        self.head = head_block(model)
        self.small = small_replicated(model)
        self.mem0 = blocks
        self._cache = {}

    def blocks(self, bs, ctx):
        key = (bs, ctx, self.cfg["mtp"])
        if key not in self._cache:
            self._cache[key] = K.blocks_of(self.m, bs, ctx)[0]
        return self._cache[key]

    def choices(self, b):
        c = ["tp", "rep", "dp"]
        if b != "head" and self.mem0[b]["kind"] == "ffn" and self.mem0[b]["exp"]:
            c.append("ep")
        return tuple(x for x in c if self.allowed is None or x in self.allowed)

    def mem(self, b, ch, kv=True):
        if b == "head":
            return self.head[0] / (self.n if ch == "tp" else 1)
        x = self.mem0[b]
        if ch == "tp":
            w = x["mem"] / self.n
        elif ch == "ep":
            w = x["mem"] - x["exp"] + x["exp"] / self.n
        else:
            w = x["mem"]
        return w + (self.kvmem(b, ch) if kv else 0.0)

    def kvmem(self, b, ch):
        """KV and recurrent state of the sessions on the busiest rank, for one block."""
        if not self.sessions or b == "head":
            return 0.0
        x, nkv = self.mem0[b], self.cfg.get("nkv")
        kt, rs = x.get("kvtok", 0.0), x.get("recseq", 0.0)
        if ch == "dp":
            return math.ceil(self.sessions / self.n) * (self.ctx * kt + rs)
        dkv = min(self.n, nkv) if ch == "tp" and nkv else 1
        drs = self.n if ch == "tp" else 1
        return self.sessions * (self.ctx * kt / dkv + rs / drs)

    def tar(self, nbytes):
        return K.tar(self.tab, self.n, nbytes)

    def comm(self, s, nbytes):
        return self.tar(nbytes) * s.get("xm", 1.0)

    def scen(self, bs, tokens_local_bs, ctx, mtp):
        """One step: bs requests in all, the busiest rank holds tokens_local_bs of them."""
        saved = self.cfg["mtp"]
        self.cfg["mtp"] = mtp
        full, loc = self.blocks(bs, ctx), self.blocks(tokens_local_bs, ctx)
        self.cfg["mtp"] = saved
        T, Tl = bs * (1 + mtp), tokens_local_bs * (1 + mtp)
        return dict(
            full=full, loc=loc, T=T, Tl=Tl, msg=self.cfg["hidden"] * T * 2, pf=False
        )

    def cost(self, b, ch, s):
        bw, fp4, N = self.sku["bw"] / self.roof, self.sku["fp4"] / self.roof, self.n
        if b == "head":
            mem, fl, vocab = self.head
            if ch == "tp":  # vocab-parallel head, logits gathered to every rank
                return max(mem / N / bw, s["T"] * fl / N / fp4) * s.get(
                    "xc", 1.0
                ) + 0.5 * self.comm(s, s["T"] * vocab * 4)
            tok = s["Tl"] if ch == "dp" else s["T"]
            return max(mem / bw, tok * fl / fp4) * s.get("xc", 1.0)
        xf, xl = s["full"][b], s["loc"][b]
        p = xf["passes"]

        def work(x, d):
            return max((x["read"] + x["state"]) / d / bw, x["flops"] / d / fp4) * s.get(
                "xc", 1.0
            )

        if ch == "tp":
            return p * (work(xf, N) + xf["ar"] * self.comm(s, s["msg"]))
        if ch == "rep":
            canon = s.get("canon", 0.0) * s["T"] if xf["kind"] == "mixer" else 0.0
            return p * work(xf, 1) + canon
        if ch == "dp":
            return p * work(xl, 1)
        E, k = self.cfg["E"], self.cfg["k"]
        fr = 1 - (1 - k / E) ** s["T"]
        frl = 1 - (1 - k / E) ** s["Tl"]
        read = xl["read"] - xl["exp"] * frl + xf["exp"] * fr / N + xl["state"]
        flops = (
            xl["flops"] - s["Tl"] * xl["efl"] * k / E + s["T"] * xf["efl"] * k / E / N
        )
        return p * (
            max(read / bw, flops / fp4) * s.get("xc", 1.0) + self.comm(s, s["msg"])
        )

    def kv(self, plan):
        """KV bytes per token per rank for requests every rank stores, and for the rank's own requests only."""
        nkv = self.cfg.get("nkv")
        everyone = own = rec_e = rec_o = 0.0
        for b in self.names:
            if b == "head":
                continue
            x, ch = self.mem0[b], plan[b]
            if ch == "dp":
                own += x["kvtok"]
                rec_o += x["recseq"]
            else:
                everyone += x["kvtok"] / (min(self.n, nkv) if ch == "tp" and nkv else 1)
                rec_e += x["recseq"] / (self.n if ch == "tp" else 1)
        return everyone, own, rec_e, rec_o


def layout(ch):
    return "S" if ch in ("dp", "ep") else "F"


def independent(plan):
    """No collective anywhere: the ranks are separate servers and never wait for each other's prefills."""
    return all(c == "dp" for c in plan.values())


def plan_time(M, plan, scens):
    if independent(plan):
        scens = [(s, w * s["indep"]) if s["pf"] else (s, w) for s, w in scens]
    t, lay = 0.0, "F"
    for b in M.names:
        ch = plan[b]
        if lay == "S" and layout(ch) == "F":
            t += sum(w * 0.5 * M.comm(s, s["msg"]) for s, w in scens)
        t += sum(w * M.cost(b, ch, s) for s, w in scens)
        lay = layout(ch)
    return t


def plan_mem(M, plan, kv=True):
    return M.small + sum(M.mem(b, plan[b], kv) for b in M.names)


# GLM-5.3 on 2x Station, against this planner's weight estimate: dpep at mbt 4096 (8192 gathered) peaked 3.35 GiB
# above weights + KV; mbt 8192 ran out of memory with 4.25 GiB left. Rep at 8192 ran .
# GiB per rank: non-torch + CUDA graphs + torch's reservation for transient activations after warmup. Fixed, per 1024 batched tokens, per 1024 MoE tokens.
ACT_FIXED, ACT_PER_KTOK, ACT_PER_KTOK_MOE = 1.08, 0.225, 0.19
# Prefill vs the roofline: compute runs 3.4x slower, collectives take 0.76x
# the table's time. A replicated DSA mixer forces the canonical top-k on every indexer (unfused path plus
# canonicalize_topk_): 13.9 us/token over 78 layers at 100K mean context, i.e. CANON_TOPK s per token, layer, context token.
PF_COMPUTE, PF_COMM, CANON_TOPK = 3.4, 0.76, 1.78e-12


def gathers(plan):
    return any(c in ("dp", "ep") for c in plan.values())


def act_gib(mbt, moe_tok):
    return ACT_FIXED + (ACT_PER_KTOK * mbt + ACT_PER_KTOK_MOE * moe_tok) / 1024


def act_bytes(M, plan, mbt):
    return act_gib(mbt, mbt * (M.n if gathers(plan) else 1)) * 2**30


def fits(M, plan, cap, mbt):
    return plan is not None and plan_mem(M, plan) + act_bytes(M, plan, mbt) <= cap


def solve_layouts(M, scens, cap, mbt, allowed=None):
    """Fastest plan within cap bytes per rank, activations included. TP/replication-only plans and plans with
    DP/EP blocks are solved apart: the latter all-gather the prefill chunk and need more activations."""
    cands = []
    for grp, tok in ((("tp", "rep"), mbt), (("tp", "rep", "dp", "ep"), M.n * mbt)):
        sel = set(grp) & set(allowed) if allowed else set(grp)
        if not sel:
            continue
        M.allowed = sel
        try:
            p = solve(M, scens, cap - act_gib(mbt, tok) * 2**30)
        finally:
            M.allowed = None
        if fits(M, p, cap, mbt):
            cands.append(p)
    dp = fixed_plans(M)["dp"]
    if (allowed is None or "dp" in allowed) and fits(M, dp, cap, mbt):
        cands.append(dp)
    return min(cands, key=lambda p: plan_time(M, p, scens)) if cands else None


def workload(M, c, mtp, isl, osl, mbt, cached=0):
    """Scenarios per decode step for c concurrent requests: the decode step, plus each request's prefill
    (ISL new tokens over CACHED ones) in mbt-token chunks spread over its OSL decode steps. A chunk step
    carries mbt tokens per rank, N x mbt in all, since the ranks prefill their own or a shared chunk."""
    sc = [(M.scen(c, math.ceil(c / M.n), M.ctx, mtp), 1.0)]
    if isl:
        nch = math.ceil(isl / mbt)
        s = M.scen(M.n * mbt, mbt, cached + isl // 2, 0)
        s["pf"], s["indep"], s["xc"], s["xm"] = True, 1.0, PF_COMPUTE, PF_COMM
        s["canon"] = CANON_TOPK * (cached + isl // 2) if M.cfg.get("ctx_cap") else 0.0
        sc.append((s, c * nch / (M.n * osl)))
    return sc


def solve(M, scens, budget, steps=1500):
    """Fastest plan with weights <= budget: DP over (residual layout, memory units) in model order.
    Units round to nearest; a plan that rounding pushed over budget is re-solved on a tighter budget."""
    base = M.small + sum(min(M.mem(b, c) for c in M.choices(b)) for b in M.names)
    if budget < base:
        return None
    room = budget - base
    for _ in range(8):
        unit = max(2**24, room / steps)
        plan = _solve(M, scens, base, int((budget - base) // unit), unit, room)
        if plan is None or plan_mem(M, plan) <= budget:
            return plan
        room -= (plan_mem(M, plan) - budget + unit) * 4**_
        if room < 0:
            return None
    return None


def _solve(M, scens, base, cap, unit, room):
    cap = int(room // unit)
    INF = float("inf")
    best = {("F", 0): (0.0, None)}
    hist = []
    for b in M.names:
        lo = min(M.mem(b, c) for c in M.choices(b))
        opts = [
            (
                c,
                round((M.mem(b, c) - lo) / unit),
                sum(w * M.cost(b, c, s) for s, w in scens),
            )
            for c in M.choices(b)
        ]
        ag = sum(w * 0.5 * M.comm(s, s["msg"]) for s, w in scens)
        nxt = {}
        for (lay, u), (t, _) in best.items():
            for c, du, dt in opts:
                u2 = u + du
                if u2 > cap:
                    continue
                t2 = t + dt + (ag if lay == "S" and layout(c) == "F" else 0.0)
                key = (layout(c), u2)
                if t2 < nxt.get(key, (INF,))[0]:
                    nxt[key] = (t2, (lay, u, c))
        hist.append(nxt)
        best = nxt
    if not best:
        return None
    key = min(best, key=lambda k: best[k][0])
    plan = {}
    for b, h in zip(reversed(M.names), reversed(hist)):
        prev = h[key][1]
        plan[b] = prev[2]
        key = (prev[0], prev[1])
    return plan


def fixed_plans(M):
    def mk(fn):
        return {b: fn(b) for b in M.names}

    def kind(b):
        return "head" if b == "head" else M.mem0[b]["kind"]

    moe = {b for b in M.names if b != "head" and M.mem0[b]["exp"]}
    return {
        "tp": mk(lambda b: "tp"),
        "rep": mk(lambda b: "rep" if kind(b) in ("mixer",) else "tp"),
        "dpep": mk(lambda b: "ep" if b in moe else "dp"),
        "dp": mk(lambda b: "dp"),
    }


def summary(M, plan):
    cnt = {}
    for b in M.names:
        k = (
            "head"
            if b == "head"
            else M.mem0[b]["kind"] + ("-moe" if M.mem0[b]["exp"] else "")
        )
        k = ("mtp:" if b.startswith("mtp") else "") + k
        cnt.setdefault(k, {}).setdefault(plan[b], 0)
        cnt[k][plan[b]] += 1
    return "; ".join(
        f"{k} " + "/".join(f"{v}{c}" for c, v in sorted(d.items()))
        for k, d in sorted(cnt.items())
    )


def main():
    global ACT_FIXED, ACT_PER_KTOK, ACT_PER_KTOK_MOE, PF_COMPUTE, PF_COMM
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--sku", required=True, choices=K.SKUS)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--n", type=int, default=2, help="ranks (GPUs)")
    ap.add_argument("--bs-mix", default="1:1,8:1,64:1", help="concurrency:weight,...")
    ap.add_argument(
        "--ctx", type=int, default=2304, help="context of the decoding requests"
    )
    ap.add_argument(
        "--spec",
        type=int,
        default=None,
        help="draft tokens per step (0 = no MTP layer)",
    )
    ap.add_argument(
        "--isl", type=int, default=0, help="new (uncached) prompt tokens per request"
    )
    ap.add_argument(
        "--cached",
        type=int,
        default=0,
        help="prefix tokens already in cache per request",
    )
    ap.add_argument("--osl", type=int, default=256)
    ap.add_argument(
        "--mbt", type=int, default=8192, help="max_num_batched_tokens (prefill chunk)"
    )
    ap.add_argument(
        "--mem-gib", type=float, default=None, help="free memory per rank at startup"
    )
    ap.add_argument(
        "--kv-gib", type=float, default=8.0, help="KV memory per rank to keep free"
    )
    ap.add_argument(
        "--sessions",
        type=int,
        default=0,
        help="sessions at --ctx whose KV must fit (replaces --kv-gib)",
    )
    ap.add_argument(
        "--act-fixed",
        type=float,
        default=ACT_FIXED,
        help="GiB of activations per rank, fixed part",
    )
    ap.add_argument(
        "--act-ktok",
        type=float,
        default=ACT_PER_KTOK,
        help="GiB per 1024 batched tokens",
    )
    ap.add_argument(
        "--act-ktok-moe",
        type=float,
        default=ACT_PER_KTOK_MOE,
        help="GiB per 1024 tokens at the MoE",
    )
    ap.add_argument(
        "--pf-compute",
        type=float,
        default=PF_COMPUTE,
        help="slowdown of prefill compute over the roofline",
    )
    ap.add_argument(
        "--pf-comm",
        type=float,
        default=PF_COMM,
        help="prefill collectives over the --tar table's time",
    )
    ap.add_argument(
        "--on-gpu",
        action="store_true",
        help="count tables the model config offloads to host",
    )
    ap.add_argument(
        "--roof",
        type=float,
        default=1.0,
        help="slowdown of measured steps over the roofline",
    )
    ap.add_argument(
        "--json", default=None, help="write per-concurrency step times of every plan"
    )
    a = ap.parse_args()
    ACT_FIXED, ACT_PER_KTOK, ACT_PER_KTOK_MOE = a.act_fixed, a.act_ktok, a.act_ktok_moe
    PF_COMPUTE, PF_COMM = a.pf_compute, a.pf_comm
    tab, sku = K.load_tar(a.tar), K.SKUS[a.sku]
    M = Model(a.model, a.n, tab, sku, a.ctx, a.spec, a.on_gpu, a.roof, a.sessions)
    mtp = M.cfg["mtp"]
    mix = {int(k): float(v) for k, v in (p.split(":") for p in a.bs_mix.split(","))}
    mem_gib = (
        a.mem_gib
        if a.mem_gib is not None
        else sku.get("mem_free_gib", sku["mem_gb"] * 1e9 / 2**30)
    )
    cap = (mem_gib - (0.0 if a.sessions else a.kv_gib)) * 2**30

    def scens_for(c, w):
        return [
            (s, w * ww) for s, ww in workload(M, c, mtp, a.isl, a.osl, a.mbt, a.cached)
        ]

    per_c = {c: scens_for(c, 1.0) for c in mix}
    mixed = [sw for c, w in mix.items() for sw in scens_for(c, w)]
    plans = fixed_plans(M)
    plans["online"] = solve_layouts(M, mixed, cap, a.mbt, allowed=("tp", "rep"))
    plans["best"] = solve_layouts(M, mixed, cap, a.mbt)
    for c in sorted(mix):
        plans[f"best@{c}"] = solve_layouts(M, per_c[c], cap, a.mbt)
    print(
        f"model {a.model}  sku {a.sku}  N={a.n}  spec {mtp}  ctx {a.ctx}  isl {a.isl}  osl {a.osl}  mbt {a.mbt}  "
        f"mix {mix}  memory {mem_gib:.1f} GiB/rank"
        + (
            f", KV of {a.sessions} sessions charged"
            if a.sessions
            else f", {a.kv_gib:.1f} GiB kept for KV"
        )
    )
    print(
        f"{'plan':>9} {'GiB/rank':>8} {'act':>5} {'fits':>4} "
        + " ".join(f"{'c' + str(c):>8}" for c in sorted(mix))
        + f"  {'KiB/tok':>7} {'sess@ctx':>8}"
    )
    out = {}
    for name, plan in plans.items():
        if plan is None:
            print(f"{name:>9}  no plan fits")
            continue
        mem, wts, act = (
            plan_mem(M, plan),
            plan_mem(M, plan, kv=False),
            act_bytes(M, plan, a.mbt),
        )
        ts = [plan_time(M, plan, per_c[c]) for c in sorted(mix)]
        ev, own, re_, ro = M.kv(plan)
        free = mem_gib * 2**30 - wts - act
        per_sess = a.ctx * (ev + own / a.n) + re_ + ro / a.n
        sess = int(max(0.0, free) // per_sess) if per_sess else 0
        out[name] = dict(mem_gib=mem / 2**30, t=dict(zip(sorted(mix), ts)), plan=plan)
        print(
            f"{name:>9} {mem / 2**30:8.1f} {act / 2**30:5.1f} {'Y' if mem + act <= cap else 'N':>4} "
            + " ".join(f"{t * 1e3:6.2f}ms" for t in ts)
            + f"  {(ev + own) / 1024:7.1f} {sess:>8d}"
        )
    for name in [k for k in plans if k in ("online", "best") or k.startswith("best@")]:
        if plans[name]:
            print(f"  {name}: {summary(M, plans[name])}")
    if a.json:
        json.dump(
            {
                k: {kk: vv for kk, vv in v.items() if kk != "plan"}
                for k, v in out.items()
            },
            open(a.json, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
