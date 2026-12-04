"""Predicted step time of tp / rep / dpep / dp and of the per-layer plans (TP+rep only = online, all layouts = full).

Usage: python3 sweep_plans.py OUT.json   (from planner/)
"""

import json
import math
import os
import sys

sys.path.insert(0, os.getcwd())
import dp_plan as D
import knapsack as K

ISL, OSL, CS = 2048, 256, (1, 8, 64)
CONF = [  # (sku, tar, N, mem_gib, kv_gib, models)
    (
        "gb300",
        "tar/tar_gb300_cx8.txt",
        2,
        249.8,
        8,
        [
            "nvidia--GLM-5.3-NVFP4",
            "nvidia--DeepSeek-V4.1-Flash-1017-NVFP4",
            "nvidia--GLM-5.3-Flash-FP4-Local",
            "meta-models--Muse-Spark-Open-816B-A42B-NVFP4",
            "MiniMaxAI--MiniMax-M3.1-Flash",
            "nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            "local-inference-lab--Qwen3.8-Flash-Next-NVFP4",
            "nvidia--Qwen3.8-27B-NVFP4",
        ],
    ),
    (
        "rtx",
        "tar/tar_rtx_multi.txt",
        4,
        None,
        8,
        [
            "MiniMaxAI--MiniMax-M3.1-Flash",
            "local-inference-lab--Qwen3.8-Flash-Next-NVFP4",
            "nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            "nvidia--GLM-5.3-Flash-NVFP4",
            "nvidia--DeepSeek-V4.1-Flash-1017-NVFP4",
            "nvidia--Qwen3.8-27B-NVFP4",
        ],
    ),
    (
        "rtx5090",
        "tar/tar_5090_multi.txt",
        4,
        None,
        4,
        [
            "nvidia--Qwen3.8-27B-NVFP4",
            "nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB",
            "nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
        ],
    ),
    (
        "spark",
        "tar/tar_spark_v2.txt",
        2,
        None,
        8,
        [
            "local-inference-lab--Qwen3.8-Flash-Next-NVFP4",
            "nvidia--Qwen3.8-27B-NVFP4",
            "nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            "MiniMaxAI--MiniMax-M3.1-Flash",
        ],
    ),
]
rows = []
orig_choices = D.Model.choices
for sku_name, tarf, N, memg, kvg, models in CONF:
    sku, tab = K.SKUS[sku_name], K.load_tar(tarf)
    mem_gib = memg or sku["mem_gb"] * 1e9 / 2**30
    budget = (mem_gib - kvg - 3.5) * 2**30
    for m in models:
        saved = dict(K.MODELS[m])
        on_gpu = m.startswith("nvidia--DeepSeek") and sku_name == "gb300"
        M = D.Model(m, N, tab, sku, 2304, 0, on_gpu)
        fx = D.fixed_plans(M)
        for c in CS:
            sc = [(M.scen(c, math.ceil(c / N), 2304, 0), 1.0)]
            if c > 1:
                s = M.scen(ISL, ISL, ISL, 0)
                s["pf"], s["indep"] = True, (math.ceil(c / N) - 1) / (c - 1)
                sc.append((s, (c - 1) / OSL))

            def T(p):
                return (
                    None
                    if p is None or D.plan_mem(M, p) > budget
                    else D.plan_time(M, p, sc)
                )

            r = dict(
                sku=sku_name,
                N=N,
                model=m.split("--")[1],
                c=c,
                tp=T(fx["tp"]),
                rep=T(fx["rep"]),
                dpep=T(fx["dpep"]),
                dp=T(fx["dp"]),
            )
            r["dpnat"] = r["dp"] if r["dp"] else r["dpep"]
            r["dpnat_kind"] = "dp" if r["dp"] else ("dpep" if r["dpep"] else "-")
            D.Model.choices = lambda self, b: tuple(
                x for x in orig_choices(self, b) if x in ("tp", "rep")
            )
            r["online"] = T(D.solve(M, sc, budget))
            D.Model.choices = orig_choices
            full = D.solve(M, sc, budget)
            cands = [p for p in (full, fx["dp"]) if T(p)]
            r["full"] = min((T(p) for p in cands), default=None)
            rows.append(r)
            print(json.dumps(r), flush=True)
        K.MODELS[m].clear()
        K.MODELS[m].update(saved)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
