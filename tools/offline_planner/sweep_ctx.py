"""Two cabled GB300 Stations: plans compared at long context with the KV of every session on the GPU.

For each context and concurrency c (= sessions held), every plan must fit weights, the KV of c sessions and its
activations (dp_plan.act_bytes). Plans: tp, rep (today's knapsack), dpep, online (per-layer tp/rep) and full
(per-layer tp/rep/dp/ep). Workload: each request prefills --isl new tokens in --mbt chunks, then decodes --osl.
"""

import argparse
import json

import dp_plan as D
import knapsack as K

MODELS = [
    ("nvidia--GLM-5.3-NVFP4", (0, 4), False),
    ("nvidia--DeepSeek-V4.1-Flash-1017-NVFP4", (0, 3), True),
]


def times(M, c, mtp, cap, a):
    M.sessions = c
    sc = D.workload(M, c, mtp, a.isl, a.osl, a.mbt, a.cached)
    fx = D.fixed_plans(M)
    plans = {k: fx[k] for k in ("tp", "rep", "dpep")}
    plans["online"] = D.solve_layouts(M, sc, cap, a.mbt, allowed=("tp", "rep"))
    plans["full"] = D.solve_layouts(M, sc, cap, a.mbt)
    out = {}
    for k, p in plans.items():
        ok = D.fits(M, p, cap, a.mbt)
        out[k] = D.plan_time(M, p, sc) if ok else None
        if ok and k in ("online", "full"):
            out[k + "_plan"] = D.summary(M, p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tar", default="tar/tar_gb300_cx8.txt")
    ap.add_argument("--ctx", default="65536,131072,262144")
    ap.add_argument(
        "--isl", type=int, default=2048, help="new prompt tokens per request"
    )
    ap.add_argument(
        "--cached", type=int, default=0, help="prefix tokens already cached per request"
    )
    ap.add_argument("--osl", type=int, default=256)
    ap.add_argument("--mbt", type=int, default=8192)
    ap.add_argument(
        "--host-engram", action="store_true", help="DSV4.1 engram tables in host memory"
    )
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tab, sku = K.load_tar(a.tar), K.SKUS["gb300"]
    cap = sku["mem_free_gib"] * 2**30
    rows = []
    for m, specs, on_gpu in MODELS:
        saved = dict(K.MODELS[m])
        for spec in specs:
            for ctx in map(int, a.ctx.split(",")):
                K.MODELS[m].clear()
                K.MODELS[m].update(saved)
                M = D.Model(m, 2, tab, sku, ctx, spec, on_gpu and not a.host_engram)
                c = 1
                while c <= 1024:
                    r = times(M, c, spec, cap, a)
                    if all(
                        r[k] is None for k in ("tp", "rep", "dpep", "online", "full")
                    ):
                        break
                    row = dict(model=m.split("--")[1], spec=spec, ctx=ctx, c=c, **r)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    c *= 2
        K.MODELS[m].clear()
        K.MODELS[m].update(saved)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
