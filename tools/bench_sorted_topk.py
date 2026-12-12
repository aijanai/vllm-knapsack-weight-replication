# Microbench: the PR's where+sort+where+copy vs the one-launch sort, each 20x in one CUDA graph.
import torch
from vllm_knapsack_weight_replication import sorted_topk


def old(view):
    top = torch.iinfo(view.dtype).max
    ordered = torch.where(view < 0, top, view).sort(dim=-1).values
    view.copy_(torch.where(ordered == top, -1, ordered))


for t, k in ((1, 512), (8, 512), (64, 2048)):
    buf = torch.randint(-1, 100000, (t, k), dtype=torch.int32, device="cuda")
    for name, fn in (("old", old), ("new", sorted_topk.sort_rows_)):
        fn(buf)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(20):
                fn(buf)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s.record()
        for _ in range(50):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        print(f"{t}x{k} {name}: {s.elapsed_time(e) * 1000 / (50 * 20):.2f} us per sort")
