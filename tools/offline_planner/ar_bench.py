"""All-reduce latency on N nodes (one GPU each), NCCL, in CUDA graph. Launch with srun, one task per node.
Measures the full group and every disjoint pair, bf16, sizes = hidden*tokens."""

import os
import time

import torch
import torch.distributed as dist

rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
dist.init_process_group("nccl", rank=rank, world_size=world)
torch.cuda.set_device(0)
dev = torch.device("cuda:0")
HIDDEN = int(
    os.environ.get("HIDDEN", 2560)
)  # model hidden size: message = HIDDEN x tokens x 2 bytes
TOKENS = (1, 2, 4, 8, 16, 32, 64, 256, 512, 1024)
host = os.uname().nodename


def graph_time(n, group, reps=64, replays=30):
    x = torch.randn(n, dtype=torch.bfloat16, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            dist.all_reduce(x, group=group)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            dist.all_reduce(x, group=group)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(5):  # 5 timed batches: report min and median of means
        dist.barrier(group=group)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(replays):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        res.append(e0.elapsed_time(e1) * 1000 / (reps * replays))
    res.sort()
    return res[0], res[len(res) // 2]


def eager_dist(n, group, iters=400):
    # Per-call latency with a host gap before each call, like the first AR of a step.
    x = torch.randn(n, dtype=torch.bfloat16, device=dev)
    ts = []
    for i in range(iters):
        torch.cuda.synchronize()
        dist.barrier(group=group)
        time.sleep(0.002)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        dist.all_reduce(x, group=group)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    ts = sorted(ts[20:])
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]


groups = {f"TP{world} all": list(range(world))}
for a in range(0, world - 1, 2):
    groups[f"TP2 pair {a},{a + 1}"] = [a, a + 1]
pg = {k: dist.new_group(v) for k, v in groups.items()}
names = [None] * world
dist.all_gather_object(names, host)
if rank == 0:
    print(
        "ranks:",
        names,
        "NCCL env=",
        {k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
        flush=True,
    )
for label, members in groups.items():
    if rank == 0:
        print(f"\n== {label} {[names[m] for m in members]}", flush=True)
        print(
            f"{'tokens':>6} {'bytes':>8} {'graph min':>10} {'graph p50':>10} {'eager+gap p50':>14} {'p90':>8}",
            flush=True,
        )
    for t in TOKENS:
        n = HIDDEN * t
        if rank in members:
            gmin, gmed = graph_time(n, pg[label])
            ep50, ep90 = (
                eager_dist(n, pg[label]) if t <= 4 else (float("nan"), float("nan"))
            )
        dist.barrier()
        if rank == members[0]:
            print(
                f"{t:6d} {2 * n:8d} {gmin:8.1f}us {gmed:8.1f}us {ep50:12.1f}us {ep90:6.1f}us",
                flush=True,
            )
        dist.barrier()
dist.barrier()
if rank == 0:
    print("DONE", flush=True)
dist.destroy_process_group()
