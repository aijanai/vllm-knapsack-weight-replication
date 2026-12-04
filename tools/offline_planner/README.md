# Knapsack planner

Offline tool that tells which replication switch to set before launching vLLM, for a model, a platform, a TP degree and an expected mix of batch sizes. It does not change vLLM: it prints the `export VLLM_..._REPLICATE_...=...` line of the best plan that fits in memory.

The switches replicate one kind of block in every layer; the planner compares the plans each switch offers, e.g. `none` / `attn` for MiniMax, `none` / `mla` / `kda` / `all` for GLM-5.3-Flash.

## Cost model

For every block of the model (mixer, FFN, MoE, embedding) the planner knows, from the safetensors headers, how many bytes it holds, how many it reads per decode step at a given batch, its FLOPs, and how many all-reduces it closes. A decode step costs, per block:

```
max(bytes read / d / BW, FLOPs / d / peak)  +  all-reduce(d, message)
```

with `d = 1` for a replicated block (no all-reduce, every rank reads the whole block) and `d = TP` otherwise. The all-reduce time comes from a table measured on the platform (`tar/`), read at the message size `hidden x tokens per step x 2 bytes`. Replicating a block adds `(1 - 1/TP) x` its memory to every rank. The plan with the lowest expected step time over the batch mix that fits the spare memory wins.

It is a roofline: kernel launches, overlap and scheduling are ignored. Its predictions came out optimistic by about a third against measured runs, so treat its output as the plan to measure first, not as a number to publish. The extra weight memory it prints matches the vLLM startup log within 5% (MiniMax 4.8 GiB per rank predicted, 4.76 measured; Flash-Next 2.0 / 1.93; Nemotron 3.3 / 3.26; Qwen3.8-27B TP2 4.7 / 4.5), except DeepSeek-V4.1 (4.5 / 5.04: vLLM converts its FP8 `wo_a` to BF16 after loading, which the headers cannot show). For KV capacity it prints, per plan, the KV bytes per token per rank and how many sessions of `--ctx` tokens (default 262144, an agentic session; 2304 reproduces the 2048/256 benchmarks) fit: TP splits KV heads down to one per rank and never splits an MLA latent, a replicated block stores them all, and recurrent state costs a fixed amount per session. Against Flash-Next TP4 on RTX PRO (vLLM startup log) it predicts 13.0 and 26.0 KiB per token without and with replication, measured 15.5 and 32.1; pass `--kv-gib` from the log's "Available KV cache memory" to replace the estimated KV memory (60.1 GiB predicted, 62.0 measured). The KV sizes of DeepSeek-V4.1 and Muse are not validated.

## Usage

```bash
cd tools/offline_planner
export HF_TOKEN=...
python3 hf_headers.py MiniMaxAI/MiniMax-M3.1-Flash      # writes headers.json (about 10 MB per model, no weights)
python3 tp_plan.py --model MiniMaxAI--MiniMax-M3.1-Flash --sku rtx --tar tar/tar_rtx_multi.txt --tp 4 \
    --bs-mix 1:0.4,8:0.3,32:0.3
```

Output:

```
  plan extra GiB      bs1      bs8     bs32   expected   tok/s/user per bs
  none       0.0   12.2ms   31.2ms   65.7ms     33.94ms    81.9  32.1  15.2
  attn       4.8   11.2ms   24.9ms   52.0ms     27.56ms    89.6  40.1  19.2

plan: attn  ->  export VLLM_MINIMAX_M3_REPLICATE_ATTN=1
```

Options: `--sku` (`rtx` = RTX PRO 6000, `rtx5090`, `spark`), `--spare-gb` (memory per rank available for replicated weights; plans above it are marked "does not fit"), `--spec K` (draft tokens verified per step), `--isl/--osl` (adds the other requests' prefill steps), `--ctx` (context length per request).

Models with plans: MiniMax-M3.1-Flash, GLM-5.3-Flash (needs the checkpoint config, fetched by `hf_headers.py` as `cfg_<org>--<model>.json`, to tell MLA from KDA layers), Qwen3.8-Flash-Next, Nemotron 3.5 Super VL (layer types read from the tensor names), DeepSeek-V4.1-Flash, Qwen3.8-27B, Muse Spark. GLM-5.3 (DSA) is not in the planner yet. Model constants (hidden size, experts, MTP, KV bytes) live in `MODELS` in `knapsack.py`; a new model needs an entry there and a plan in `PLANS` in `tp_plan.py`.

## All-reduce tables

`tar/` holds tables measured with `ar_bench.py` (NCCL, BF16, CUDA graph, one GPU per node):

| File | Platform |
| --- | --- |
| `tar_rtx_multi.txt` | 4 x RTX PRO 6000, one per node, 25 GbE RoCE (TP4 and TP2 pairs) |
| `tar_rtx_node.txt` | RTX PRO 6000 inside one node (PCIe) |
| `tar_5090_multi.txt` | 4 x RTX 5090, one per node, 25 GbE |
| `tar_spark_v2.txt` | DGX Spark, ConnectX-7 |
| `tar_rtx_multi_tp8hyp.txt` | TP8 on RTX PRO 6000: the TP8 rows are an estimate (2 x TP4), not a measurement |

To measure a new node group, inside an allocation and an image with PyTorch and NCCL, with the same NCCL variables as the runs:

```bash
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1) MASTER_PORT=29611
srun --ntasks-per-node=1 env HIDDEN=<model hidden size> python3 ar_bench.py > tar/tar_<name>.txt
```

On the RTX PRO 6000 partition the nodes come as het-job components (one per node); there use `srun --het-group=0-<N-1>` and the first component's host as `MASTER_ADDR`.
