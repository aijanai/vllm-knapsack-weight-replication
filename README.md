# vllm-knapsack-weight-replication

TP block replication for vLLM. Under tensor parallelism every attention or MLP block ends with an all-reduce. On slow links between GPUs (PCIe, Ethernet between nodes) those all-reduces dominate the step. Replication keeps chosen blocks whole on every TP rank: each rank computes the block's full output, so the all-reduce after it disappears, at the cost of the block's weights on every rank. The method, the measurements and where it does not help are in the RFC, vllm-project/vllm#66873.

This package carries the code of the vLLM pull requests as a vLLM general plugin, so it runs on an upstream vLLM without waiting for the reviews. Each feature keeps the switch name of its pull request, and the plugin steps aside for any feature the installed vLLM already ships.

## Use

```bash
pip install vllm-knapsack-weight-replication          # inside the vLLM environment or image
vllm serve <model> --tensor-parallel-size 2            # unchanged command
```

Since 0.6.0 installing the package turns replication on: with no `VLLM_KNAPSACK_*` variable set, the plugin plans as with `VLLM_KNAPSACK_PLAN=auto` (see [Default plan](#default-plan)). `VLLM_KNAPSACK_PLAN=none` turns it off. Setting a per-model switch (e.g. `VLLM_KNAPSACK_QWEN3_5_FFN=1`) or any `VLLM_KNAPSACK_PLAN` value, even empty, keeps the behaviour of 0.5.x, where the plugin did nothing without a switch.

Formerly `vllm-tp-replication`: the module is now `vllm_knapsack_weight_replication`, and the replication switches and planner knobs moved from `VLLM_TP_REPLICATION_*` and `VLLM_<MODEL>_REPLICATE_*` to `VLLM_KNAPSACK_*`, the same names as in the pull requests. `VLLM_TRITON_SYNC_AUTOTUNE_TP` and `VLLM_DETERMINISTIC_SPARSE_TOPK` keep their names.

## Where it fits

Replication pays off where tensor parallelism has to cross a slow link, and that is the setup it is built for:

- Several DGX Stations (one GB300 each) serving one model with TP across the machines, over their network links.
- Several multi-GPU nodes, for example 4 GPUs per node, with TP spanning the nodes: the all-reduces cross the node boundary on every layer, and replicating the blocks the planner picks removes them.
- GPUs in one box without a fast interconnect (PCIe only).

On NVLink-connected GPUs inside one node the all-reduce is cheap and replication rarely helps; the online planner returns an empty plan whenever replication does not beat plain TP.

## What is in it

| Switch | Pull request | Status |
| --- | --- | --- |
| `VLLM_TRITON_SYNC_AUTOTUNE_TP` | vllm-project/vllm#66526: every TP rank adopts rank 0's Triton autotune choice | ported |
| `VLLM_DETERMINISTIC_SPARSE_TOPK` | vllm-project/vllm#67044: canonical sparse-indexer top-k, the same set and order on every rank | ported |
| `VLLM_KNAPSACK_QWEN3_5_FFN` | vllm-project/vllm#67285: dense Qwen3.5 keeps every MLP whole | ported |
| `VLLM_KNAPSACK_MINIMAX_M3_ATTN` | vllm-project/vllm#66378: MiniMax-M3 keeps every attention layer whole | ported |
| `VLLM_KNAPSACK_DSA_ATTN` (+ `VLLM_KNAPSACK_DSA_ATTN_MIN_TOKENS`) | vllm-project/vllm#66867: DSA (DeepSeek-V3.2, GLM-5.x) keeps every sparse-MLA layer whole; small steps can run head-sharded | ported |
| `VLLM_KNAPSACK_GLM5NEXT_MIXER` (+ `VLLM_KNAPSACK_MIN_KV_TOKENS`) | vllm-project/vllm#66868: GLM-5.x-Next keeps its KDA and/or MLA mixers whole | ported |
| `VLLM_KNAPSACK_DSV41_MIXER` | vllm-project/vllm#66869: DeepSeek-V4.1 keeps every attention layer whole | ported |
| `VLLM_KNAPSACK_QWEN4EXP_MIXER` | vllm-project/vllm#66870: Qwen4Exp keeps every GDN and QSA mixer whole | ported |
| `VLLM_KNAPSACK_MUSE_SPARK_ATTN` | vllm-project/vllm#66871: Muse Spark keeps every attention layer whole | ported |
| `VLLM_KNAPSACK_NEMOTRON_H_MIXER` | vllm-project/vllm#66872: Nemotron-H keeps every Mamba2 and attention mixer whole | ported |
| `VLLM_KNAPSACK_ERGO_ATTN` | No pull request (Ergo ships only in the `vllm/vllm-openai:amazon-fmr-ergo` image): Ergo keeps every attention layer whole | ported onto that image |
| `VLLM_KNAPSACK_INKLING2_ATTN` | No pull request: Inkling 2 (Small and the looped Mini) keeps every attention layer whole | ported onto vLLM 0.35.0 |
| `VLLM_KNAPSACK_PLAN` | Online planner (this package, not a pull request): per-layer plans, picked at startup from a probe and a memory budget | DSA models, DeepSeek-V4.1, GLM-5.x-Next MLA, dense Qwen3.5 MLP, MiniMax-M3 attention, Nemotron-H attention and Mamba2 (per layer) |

A replication switch installs what it needs underneath: the synced autotune for every model, and the canonical top-k for the sparse-attention models. Without them the ranks of a replicated block drift apart in the last bits, and nothing re-syncs them.

`VLLM_KNAPSACK_QWEN4EXP_MIXER` and `VLLM_KNAPSACK_NEMOTRON_H_MIXER` each install their own version of the same KV block-size helpers in `vllm.platforms.interface`, so set at most one of them per server (one model per server anyway).

## Switch reference

All switches are environment variables read when vLLM starts. Write booleans as `0`/`1`: the package also takes `true`, but the pull requests (except #66526) parse an integer, so `true` would fail on a vLLM that ships them.

| Variable | Values (default) | Effect |
| --- | --- | --- |
| `VLLM_TRITON_SYNC_AUTOTUNE_TP` | `0`/`1` (`0`) | Every TP rank uses rank 0's Triton autotune choice. Turned on by any replication switch. Under `VLLM_KNAPSACK_PLAN` it applies only once the model is built and only if the plan replicated a block: an empty plan keeps plain TP's own autotune. |
| `VLLM_DETERMINISTIC_SPARSE_TOPK` | `0`/`1` (`0`) | Canonical sparse-indexer top-k: same set and order on every rank. Turned on by replication on sparse-attention models. |
| `VLLM_KNAPSACK_QWEN3_5_FFN` | `0`/`1` (`0`) | Dense Qwen3.5: every MLP whole on each rank. |
| `VLLM_KNAPSACK_MINIMAX_M3_ATTN` | `0`/`1` (`0`) | MiniMax-M3: every attention layer whole on each rank. |
| `VLLM_KNAPSACK_DSA_ATTN` | `0`/`1` (`0`) | DSA models (DeepSeek-V3.2, GLM-5.x): every sparse-MLA layer whole on each rank. |
| `VLLM_KNAPSACK_DSA_ATTN_MIN_TOKENS` | integer (`0`) | With `VLLM_KNAPSACK_DSA_ATTN`: steps with fewer tokens than this run head-sharded on slices of the replicated weights, then all-reduce. `0`: never. |
| `VLLM_KNAPSACK_DSV41_MIXER` | `0`/`1` (`0`) | DeepSeek-V4.1: every attention layer whole on each rank. |
| `VLLM_KNAPSACK_GLM5NEXT_MIXER` | `0`, `1`/`all`, `mla`, `kda` or a comma list (`0`) | GLM-5.x-Next: the named mixers whole on each rank. |
| `VLLM_KNAPSACK_MIN_KV_TOKENS` | integer (`0`) | Startup fails if replication leaves fewer KV cache tokens than this. `0`: no minimum. Read by the GLM-5.x-Next port so far. |
| `VLLM_KNAPSACK_QWEN4EXP_MIXER` | `0`/`1` (`0`) | Qwen4Exp: every GDN and QSA mixer whole on each rank. |
| `VLLM_KNAPSACK_MUSE_SPARK_ATTN` | `0`/`1` (`0`) | Muse Spark: every attention layer whole on each rank. |
| `VLLM_KNAPSACK_NEMOTRON_H_MIXER` | `0`/`1` (`0`) | Nemotron-H: every Mamba2 and attention mixer whole on each rank. Under `VLLM_KNAPSACK_PLAN` (other than `none`) it means every non-MTP layer through the head-group split, and `auto` is not planned (a warning says so). |
| `VLLM_KNAPSACK_ERGO_ATTN` | `0`/`1` (`0`) | Ergo (`vllm/vllm-openai:amazon-fmr-ergo` image only): every attention layer whole on each rank; MoE and MLP stay tensor-parallel. Not planned by `VLLM_KNAPSACK_PLAN`. |
| `VLLM_KNAPSACK_INKLING2_ATTN` | `0`/`1` (`0`) | Inkling 2 (vLLM 0.35.0): every attention layer whole on each rank, with its K/V short convs and conv-state heads; the routed experts stay expert-parallel over the TP group and the DSpark draft stays tensor-parallel. Not with LoRA, KV transfer or context parallel. Not planned by `VLLM_KNAPSACK_PLAN`. |
| `VLLM_KNAPSACK_PLAN` | unset, `auto`, `none` or a layer list (unset) | Online planner. Unset: the [default plan](#default-plan) if no switch above is set, else the switches apply (set but empty: the switches, as before 0.6.0). `none`: the plugin is off. `auto`: the planner picks the layers. A list is `kind:ranges` parts joined by `;`, ranges like `0-3,7`, kinds `dsa_attn`, `dsv41_mixer`, `glm5next_mla`, `qwen35_ffn`, `minimax_attn`, `nemotronh_attn`, `nemotronh_mamba` or `*` (any), e.g. `dsa_attn:0-77`; the 0.5.2 MiniMax-M3 spelling `minimax_m3_attn:all` still means every attention layer. |
| `VLLM_KNAPSACK_PROBE` | `0`/`1` (`0`) | `vllm serve` runs the probe first (single node) unless a result for the same arguments exists. |
| `VLLM_KNAPSACK_PROBE_RESULT` | path (empty) | Probe result JSON that `auto` reads. Empty with the probe on: `$VLLM_CACHE_ROOT/tp_replication/<hash of the serve arguments>.json`. Without a result `auto` estimates activations and models the gains instead of measuring them; a result taken with other server settings is ignored with a warning, and a path that cannot be read stops the start. The checkpoint is matched by the hash of its `config.json`, not by its path, so a probe can mount it elsewhere than the server (results written before 0.5.15 still match on the path). |
| `VLLM_KNAPSACK_SESSIONS` | integer (`0`) | Sessions whose KV stays resident; sizes the memory budget. `0`: use `VLLM_KNAPSACK_BUDGET_GIB`. |
| `VLLM_KNAPSACK_SESSION_TOKENS` | integer (`0`) | Tokens per session for that KV. `0`: `max_model_len` (a plan that holds for any load). |
| `VLLM_KNAPSACK_BUDGET_GIB` | float (`0`) | Fixed GiB per rank for replicated weights, used when `VLLM_KNAPSACK_SESSIONS` is `0`. |
| `VLLM_KNAPSACK_ALLOW_OVERSIZED_PLAN` | `0`/`1` (`0`) | Start an explicit `VLLM_KNAPSACK_PLAN` layer list that does not fit the memory budget (a warning instead of the error). |
| `VLLM_KNAPSACK_DECODE_BS` | integer (`1`) | Decode batch the gain is weighed at. |
| `VLLM_KNAPSACK_ISL` | integer (`0`) | New prompt tokens of a typical request (prefill gain). |
| `VLLM_KNAPSACK_OSL` | integer (`0`) | Output tokens of a typical request (decode gain). |
| `VLLM_KNAPSACK_SPEC_ACCEPT` | float (`0`) | Mean accepted draft tokens per verify step: decode steps are `OSL / (1 + SPEC_ACCEPT)`. |
| `VLLM_KNAPSACK_KV_OFFLOAD_GIB` | float (`0`) | Host RAM per rank for KV (as given to the server's KV offloading); lets the plan move idle sessions' KV there to replicate more. |

`VLLM_KNAPSACK_PROBE_OUT` is set by the probe for the servers it starts; do not set it yourself.

## Default plan

With nothing set (0.6.0 and later) the plugin plans as `VLLM_KNAPSACK_PLAN=auto`:

- **Load.** Unless set, the planner takes the load from the server: `VLLM_KNAPSACK_DECODE_BS` = `--max-num-seqs` (the all-reduce a replicated block drops is timed at that batch, with the draft's verify tokens) and, unless `VLLM_KNAPSACK_SESSIONS` or `VLLM_KNAPSACK_BUDGET_GIB` is set, the KV of `--max-num-seqs` sessions of `min(--max-model-len, 4096)` tokens stays on the GPU. Without a probe the gains are modeled from the all-reduce and HBM bandwidth timed at startup; with one (`VLLM_KNAPSACK_PROBE=1` or `VLLM_KNAPSACK_PROBE_RESULT`) they are measured.
- **Where it is not worth it.** TP 1 is never planned. A TP group on one node whose GPUs are all NVLink-connected is not planned either (set `VLLM_KNAPSACK_PLAN=auto` to plan it anyway).
- **Failures.** If this vLLM does not fit a base patch, or planning fails (e.g. no local checkpoint to size the weights), the server starts in plain TP with a warning. A model whose own patch does not fit this vLLM still stops the start when served, as under `auto`: set `VLLM_KNAPSACK_PLAN=none` there.

The models without a planner (Qwen4Exp, Muse Spark, Ergo, Inkling 2) are not replicated by default: use their switches.

Measured on two DGX Station GB300 (TP2 over two ConnectX-8 ports, vLLM 0.35.0, speculative decoding, 16 concurrent coding requests, 2-3 server starts per arm): with nothing set, total output throughput over plain TP was +35% on Qwen3.8-27B (all 64 MLPs), +5.4% on MiniMax-M3.1-Flash (all attention layers) and +4.3% on GLM-5.3 (all 78 sparse-MLA layers), matching or beating the explicit recipe settings (+33%, +4.7%, +3.4%). On H100 TP2 over NVLink it stays plain TP.

## Online planner

Instead of replicating every layer, `VLLM_KNAPSACK_PLAN` picks which ones:

```bash
export VLLM_KNAPSACK_PLAN=auto VLLM_KNAPSACK_PROBE=1
export VLLM_KNAPSACK_SESSIONS=4 VLLM_KNAPSACK_ISL=2048 VLLM_KNAPSACK_OSL=256
vllm serve <model> --tensor-parallel-size 2   # unchanged command
```

- With `VLLM_KNAPSACK_PROBE=1`, `vllm serve` first runs a probe on small copies of the same server, with the decoder cut to a few layers and the real weights of those layers. It starts the server twice to measure memory, then times decode and prefill steps with `vllm bench forward` in five variants: plain TP, TP without ShardQ, TP with the canonical top-k, both, and every layer replicated. The result is cached per server command (`VLLM_KNAPSACK_PROBE_RESULT`). The cut goes where the decoder config sits: top level, or `text_config`/`llm_config`/`language_config` for multimodal checkpoints (MiniMax-M3 VL, Nemotron 3.5 Super VL), with per-layer lists and pattern strings cut too.
- The plan spends the memory left after the plain-TP weights, the KV of `VLLM_KNAPSACK_SESSIONS` x `VLLM_KNAPSACK_SESSION_TOKENS` (default `max_model_len`), activations and the drafter. It replicates layers only if the gain per request (`ISL` prefill chunks plus `OSL / (1 + VLLM_KNAPSACK_SPEC_ACCEPT)` decode steps at `VLLM_KNAPSACK_DECODE_BS`) beats the fixed cost of replicating at all, measured against the better of TP with and without ShardQ. Otherwise the plan is empty, and the TP-synced autotune and deterministic Inductor stay off. The measured prefill gain counts `DECODE_BS x ISL / max_num_batched_tokens` chunks: a request's own prompt (a fraction of a chunk when it is shorter) plus the prompts of the other running requests, whose prefill chunks stall its decode.
- Without the probe, the plain-TP weights per rank are estimated from the checkpoint: 1/TP of the sharded tensors plus, in full, the tensors plain TP keeps whole on every rank (replicated MLA a-projections, routers, latent projections, indexer keys, norms), plus a margin of 2% (at least 1 GiB) for what loading adds (e.g. MLA's absorbed copies). The same margin applies to the probe's weights, which extrapolate the layers the probe did not build. Without the probe, the budget also takes off the GPU memory in use outside torch when it plans (CUDA context, NCCL) plus a fixed 4.5 GiB for what is allocated outside torch afterwards (seen 4.2 GiB on GLM-5.3 TP2 over RoCE); on a tight budget this keeps the plan smaller than a probed one would be. With vLLM's extensible KV cache (0.35), which sizes the KV after warmup and keeps max(1 GiB, 0.75 x the transient peak) free, the reserve is at least that margin; after warmup the log compares the KV vLLM committed with what the planned sessions need and warns when it is short. After loading, the log compares the weights each rank holds with what the budget assumed, and warns when they exceed it. A multi-node server without `VLLM_KNAPSACK_PROBE_RESULT` (see [Probe on several nodes](#probe-on-several-nodes)) plans from this estimate and modeled gains.
- An explicit layer list is checked once the model is built and before any weight loads: each rank's parameters (replicated blocks included), plus the same margin and the activation reserve, must fit the usable memory. A list that does not fit stops the start with an error naming the weights per rank and the usable memory, instead of failing minutes later with no memory for the KV cache.
- With `VLLM_KNAPSACK_KV_OFFLOAD_GIB` (host RAM per rank for KV, as given to the server's KV offloading), the plan may also push the KV of idle sessions (all but `DECODE_BS` of the `SESSIONS`) to host RAM to replicate more. Each byte is charged its reload: a resumed request finds its KV on the host with probability spilled / idle KV, and reloads it at the measured host-to-device bandwidth. So the plan weighs replication against plain TP with every session's KV on the GPU.
- An explicit plan names the layers instead: `VLLM_KNAPSACK_PLAN="dsa_attn:0-77"` (DSA attention), `"dsv41_mixer:0-60"` (the DeepSeek-V4.1 attention mixer), `"glm5next_mla:3-43"` (the GLM-5.x-Next MLA mixers; on GLM-5.3-Flash every fourth layer, 3, 7, ..., 43), `"qwen35_ffn:0-63"` (the dense Qwen3.5 MLPs), `"nemotronh_attn:7,16,25"` and `"nemotronh_mamba:0-6"` (Nemotron-H attention and Mamba2 layers, by decoder layer index) or `"minimax_attn:0-9"` (MiniMax-M3 attention; `"minimax_m3_attn:all"` for every layer); `*` matches any. With the variable unset, the per-model switches apply unchanged.
- Startup logs the budget, the plan and the replicated GiB per rank (`TP replication budget/plan:`).
- DSA models (DeepSeek-V3.2, GLM-5.x), DeepSeek-V4.1, the GLM-5.x-Next MLA layers and the dense Qwen3.5 MLPs, MiniMax-M3 and Nemotron-H read the plan; the probe runs on a single node. On a multi-node server see [Probe on several nodes](#probe-on-several-nodes). Under a DeepSeek-V4.1 plan the attention class is the one that serves the sharded layers, and the specialized decode (`decode_backend=latency_specialized`) is off.
- Under `auto` the first layer of each PP stage (for GLM-5.x-Next, its first MLA layer) is built plain TP to size the others, and is offered to the planner too: when the plan takes it, it is built again whole (DSA, DeepSeek-V4.1, GLM-5.x-Next, dense Qwen3.5; MiniMax-M3 and Nemotron-H still leave it plain TP). On a DGX Station GB300 pair this closed the gap between DeepSeek-V4.1 `auto` and the explicit all-layer plan; on GLM-5.3 and Qwen3.8-27B, one layer in 64-78, it is within noise.
- GLM-5.x-Next: the plan decides the MLA layers only; KDA layers keep `VLLM_KNAPSACK_GLM5NEXT_MIXER` (their recurrent state shape is set for the whole model). Replicating MLA does not change the KV (the latent and indexer keys are whole on every rank); it turns the canonical top-k on (the probe measures that fixed cost) and ShardQ off on every MLA layer.
- Dense Qwen3.5 (Qwen3.5/Qwen3.8 27B): the plan picks the MLPs; attention and GDN stay tensor-parallel, so the KV and GDN state do not change. In the CUDA model, which defers each MLP's all-reduce to the next layer's input norm, each norm reduces only what the previous layer left partial. An MTP layer's MLP counts as layer 0 of an explicit list.
- MiniMax-M3 is planned per layer (kind `minimax_attn`). A replicated layer keeps `o_proj` whole on every rank, so no all-reduce follows it, and runs its attention as head groups: each group's paged KV is a sub-layer `<attn>.g<i>` with a TP rank's KV heads, and every kernel call takes a TP rank's query heads (two calls per group at TP8 with 4 KV heads). The KV manager, metadata builders and kernels see plain-TP shapes in every layer, so replicated and sharded layers share one KV group with no padding. Sparse layers project per group (one TP-rank-shaped QKV+indexer GEMM each, the same fused kernels as that rank) and run indexer then attention per group in one eager break; the indexer cache stays one per layer. Each layer offered to the planner adds its q/k/v rows and the rest of `o_proj` as weights and (KV heads per group x groups / KV heads per rank - 1) x its main KV per token (x4 at TP4 and TP8 with 4 KV heads; the indexer keys do not grow), and drops one decode all-reduce. The first layer of each PP stage stays plain TP and sizes the others. MTP layers are never replicated, and the specialized decode (`decode_backend=latency_specialized`) refuses replication. Under a plan this replaces the MiniMax-M3 pull request's patch (`VLLM_KNAPSACK_MINIMAX_M3_ATTN=1` then means every layer through the split); with no plan, the switch keeps the pull request's whole-layer version. A sparse layer's extra KV read per decode step is capped at its top-k window (`index_topk_blocks` x `index_block_size`, 2048 tokens on MiniMax-M3.1-Flash), while every head group's indexer reads all index keys, (g - 1) x the index keys per token more. The probe cuts the decoder in `text_config`, so `VLLM_KNAPSACK_PROBE=1` measures MiniMax-M3 too (attention on all heads and the g kernel launches per layer, which the model leaves out).
- Nemotron-H reads the plan per attention layer (kind `nemotronh_attn`) and per Mamba2 layer (kind `nemotronh_mamba`). A replicated Mamba2 mixer builds in_proj/out_proj whole and keeps its conv/SSM state as TP sub-layers `<prefix>.g<i>`, each a TP rank's state; in_proj rows and conv1d channels are loaded shard-major (B/C repeated when n_groups < TP, as the TP ranks do), so the conv + SSM kernels run once per group on a contiguous slice and the state spec stays the plain-TP one. A replicated attention layer builds qkv/o whole (no all-reduce) and keeps its KV as `min(TP, kv heads)` sub-layers `<prefix>.attn.g<i>`, each holding a TP rank's kv heads, so the KV manager sees only more layers of the plain-TP spec (same page, same block size) and the kernel runs once per group. Each replicated layer adds one KV layer per extra group, which can change vLLM's hybrid KV grouping (Mamba2 vs attention layer counts): the planner charges the padding layers that would add. MTP attention layers are never replicated under a plan. A Mamba2 layer whose in_proj is block-quantized (e.g. FP8 128x128) stays plain TP with a warning: the shard-major rows would cross the scale blocks (per-tensor FP8, NVFP4, MXFP8 and BF16 split fine). The probe cuts Nemotron 3.5 Super VL in its `llm_config`. Under a plan `VLLM_KNAPSACK_NEMOTRON_H_MIXER=1` means every non-MTP layer through the split, and with `VLLM_KNAPSACK_PLAN=auto` the planner is skipped (a warning says so).


### Probe on several nodes

`VLLM_KNAPSACK_PROBE=1` runs the probe only when `vllm serve` serves from one node. With `--nnodes` > 1 or `--headless`, the probe needs every node at the same time, so `vllm serve` skips it, warns, and plans from the cost model. To measure the plan, run the probe yourself on every node at once, with the same serve arguments as the server, including `--nnodes`, `--node-rank`, `--master-addr` and `--distributed-executor-backend mp`, and with the same `VLLM_KNAPSACK_*` workload variables. The head measures and writes the result; the other nodes add `--headless`:

```bash
# on every node at once, inside the same image with the plugin installed (node rank k)
python3 -c 'from vllm.plugins import load_general_plugins as l; l(); from vllm.model_executor.layers import tp_replication_probe as p; import sys; p.main(sys.argv[1:])' \
  --output /shared/probe.json $( [ "$k" != 0 ] && echo --headless ) -- <model> <serve args> --nnodes 2 --node-rank $k --master-addr <head>
```

Then put the head's JSON at the same path on every node and start the server with `VLLM_KNAPSACK_PLAN=auto VLLM_KNAPSACK_PROBE_RESULT=/shared/probe.json`. The server log no longer says "no probe result" when the result is used.

## Offline planner

`tools/offline_planner/` holds the roofline planner used to choose the per-model switches before the online planner existed: safetensors headers plus measured all-reduce tables (`tar/`) give the expected step time of each plan. It is a research tool, kept in the repository but not shipped in the package; see its README.

## How it works

- The files the pull requests add (`tp_synced_autotune.py`, `canonical_topk.py`, `qwen3_5_replicate.py`) are copied unchanged and exposed under their upstream module names, so code written against the pull requests imports them as is. `qwen3_5_replicate.py` comes from the planner branch on top of the PR (amassidda/tp-auto-pkg-qwen35): its per-layer helpers are inert with the plan unset. One local change: `canonical_topk.py` skips the blocks past each row's end, so its CUDA-graph grid sized by `max_model_len` costs little at short contexts (72 to 14 us for 32 rows of 2K in a 200K buffer, output unchanged).
- Where a pull request edits vLLM, the plugin wraps the function or class at that point instead. For example, it wraps the sparse-indexer top-k entry points rather than each caller, and the model's MLP class rather than the line that builds it.
- The model pull requests edit constructors and forward passes deep inside the model files, where a wrapper cannot reach. For those the package carries the PR's files unchanged (`upstream/<feature>/`) and a manifest of the symbols each PR changes, with the hash of their source at the PR base. When vLLM imports the module, each listed symbol is checked against the installed source and replaced in memory by the PR's version, compiled in the module's own namespace. `tools/sync_pr.py` regenerates the copies and the manifest from the PR branches.
- Every patch checks that its hook point exists, and the transplanted symbols must match the PR base exactly. On a vLLM where one moved, the plugin stops with an error naming it and patches nothing, never silently. Files on disk are never modified.
- `VLLM_KNAPSACK_PLAN` installs every model's pull request, so there a model patch that does not fit is fatal only for its own model: the plugin logs a warning and leaves that model's code untouched, and stops with the error as soon as vLLM's model registry resolves that model (before loading it, checking its files not imported yet). Serving Qwen3.5 on a vLLM whose GLM-5.x-Next code moved works; serving GLM-5.x-Next there fails. The per-model switches stay strict: they name their model.
- The planner, its probe and the replication helpers (`vllm.model_executor.layers.tp_replication{,_planner,_probe}`) exist in one copy, `upstream/planner/`, synced from one vLLM branch (amassidda/tp-auto-pkg-94e) and served by `models.planner`, which the plugin applies before every `*_auto` feature. The `*_auto` features carry only their model files.
- A transplanted method keeps the class decorator around it: where vLLM's `support_torch_compile` wraps `__init__`, the PR's `__init__` goes beneath the wrapper instead of replacing it.
- On 85a084c38c the DSA PR's one-line change to `SparseMLACommonImpl` (the masked-MHA head count) is not carried: the PR's own attention layer recomputes that gate for replicated layers, which is the only case where it differs. On 94e09ea83c it is, the same source as GLM-5.x-Next's.

## Compatibility

Supported bases: vLLM 0.35.0, the oldest supported release, and vLLM main at 94e09ea83c and at 85a084c38c (2026-11-25, the base of the pull requests). 0.35.0 is 0.35.0rc2 plus CI-only changes, so the plugin treats them alike. The releases 0.33 and 0.34 are not supported (see below). Newer vLLM builds work while the hook points stay and, for the model pull requests, while the patched symbols keep their source; the error above names the one that moved.

GLM-5.x-Next (`glm5next`, `glm5next_auto`) also carries the pull request rebased onto 94e09ea83c (the vllm/vllm-openai:nightly-94e09ea83c… image): each base has its own copy and manifest (`upstream/glm5next/` for 94e09ea83c, `upstream/glm5next_85a/` for 85a084c38c), and the plugin uses the one whose base hashes the installed vLLM matches. DSA (`dsa`, `dsa_auto`) does the same (`upstream/dsa/` and `upstream/dsa_auto/` for 94e09ea83c, `upstream/dsa_85a/` and `upstream/dsa_auto_85a/` for 85a084c38c). On 0.35.0, DSA, GLM-5.x-Next and Qwen4Exp carry the pull requests ported onto v0.35.0rc2 (the same source as 0.35.0) (`upstream/dsa_035/`, `upstream/glm5next_035/`, `upstream/qwen4exp_035/`); `dsa_auto` and `glm5next_auto` use their 94e09ea83c copies, whose symbols did not change. On 0.35.0, vLLM's sequence-sharded ShardQ (vllm-project/vllm#66041) stays off for replicated DSA layers, which run their whole query projection on every rank. On 94e09ea83c, vLLM's residual sequence parallelism (vllm-project/vllm#68074) is kept off whenever a DSA layer is replicated, by the switch or the plan: the replicated layer's input is whole on every rank.

Features that fit each base (as the test suite reports them): on 0.35.0 every feature; on 94e09ea83c every feature except Qwen4Exp (`QwenGatedDeltaNetAttention.__init__` moved); on 85a084c38c every feature. The test suite skips the tests of a feature that does not fit the vLLM it runs against.

### Compatibility matrix

What has run with the plugin installed, per model family and GPU, and on which vLLM. ✓: the model started and generated in plain TP and with replication on, and the greedy text with replication drifts from plain TP about as much as two plain TP starts drift from each other. –: not tried yet. Interconnects and CUDA versions are in the next section.

| Model family (checkpoint run) | H100 / GH200 (sm_90) | L40S (sm_89) | RTX PRO 6000 Blackwell Server (sm_120) | DGX Station GB300 (sm_103) |
|---|---|---|---|---|
| Qwen3.5 dense MLP (Qwen3.8-27B NVFP4) | ✓ 0.35.0: every layer, `auto`, served | ✓ 0.35.0: every layer, `auto` | – | ✓ 0.35.0, TP2 across nodes: every layer, `auto` |
| GLM-5.x-Next MLA (GLM-5.3-Flash NVFP4) | ✓ 0.35.0: every layer, `auto`, served; ✓ main 94e09ea83c across nodes (NDR InfiniBand) | vLLM has no sparse-MLA backend on sm_89 | – | ✓ main 85a084c38c, across nodes; ✓ 0.35.0, TP2 across nodes: every layer, `auto` (0.5.7 or later) |
| DSA (GLM-5.3 NVFP4) | ✓ 0.35.0, TP8: `auto`, 10 layers; every layer does not fit (below) | – | – | ✓ main 85a084c38c, across nodes; ✓ 0.35.0, TP2 across nodes: `auto` with a probe result (56/77 layers); every layer does not fit |
| DeepSeek-V4.1 (DeepSeek-V4.1-Flash NVFP4) | ✓ 0.35.0, TP8: `auto`, 10 layers; every layer does not fit (below) | – | – | ✓ 0.35.0, TP2 across nodes: every layer, `auto` |
| MiniMax-M3 (MiniMax-M3.1-Flash) | ✓ 0.35.0, TP8 with `--moe-backend marlin --linear-backend marlin` (below): every layer, `auto` | ✓ 0.35.0, TP8: `auto`; every layer does not fit in 48 GB | ✓ main 94e09ea83c, TP4/TP8 over RoCE | ✓ 0.35.0, TP2 across nodes: every layer, `auto` |
| Nemotron-H (Nemotron-3-Super-120B-A12B NVFP4) | ✓ 0.35.0: switch (every mixer), `auto` | ✓ 0.35.0: switch (every mixer), `auto` | – | ✓ 0.35.0, TP2 across nodes: switch (every mixer), `auto` |
| Qwen4Exp (Qwen3.8-Flash-Next NVFP4) | ✓ 0.35.0: switch (every mixer) | ✓ 0.35.0: switch (every mixer) | – | ✓ 0.35.0, TP2 across nodes: switch (every mixer) |
| Ergo (Ergo MXFP4, `amazon-fmr-ergo` image) | – | – | – | ✓ TP2 across nodes: switch (every attention layer), with 100 GiB/GPU of experts offloaded to host memory (`--cpu-offload-gb`); slower than plain TP there (below) |
| Muse Spark (Muse-Spark-Open-816B-A42B NVFP4) | does not fit on 8x 80 GB, plain TP included | – | – | ✓ 0.35.0, TP2 across nodes: switch (every attention layer); fits only with a 9 GiB KV cache and CUDA graphs up to 32, and gains nothing at 1 request (101.0 vs 100.4 tok/s per user) |

"Served" means also measured end to end with a client at 1 to 32 concurrent requests. On NVLink, replication only adds weight reads (the all-reduce is already cheap): replicating every layer served 15% (GLM-5.3-Flash) to 36-44% (Qwen3.8-27B) fewer tokens per second than plain TP4 on H100, and `auto` chose no layers and matched plain TP. Replication pays off on slow links (PCIe, Ethernet between nodes); see the RFC.

On Ergo across two GB300 Stations the replicated attention (+13 GiB per GPU) comes out of the KV cache while 100 GiB per GPU of experts already stream from host memory, which dominates the step: 48.4 vs 49.3 tok/s per user at 1 request, 113.7 vs 119.4 tok/s at 16 (one start against the median of three). The switch is for setups where the experts fit in GPU memory (TP4 and up).

### Where it has run

Runs where the server started and served with the plugin installed, in plain TP and with replication on (every listed layer, `VLLM_KNAPSACK_PLAN=auto`, or both). With replication on, greedy outputs drift from plain TP about as much as two plain TP starts drift from each other, and the text stays sound. A row lists only the models run on that hardware; other combinations have not been tried.

| GPU | Interconnect | vLLM | CUDA (image / driver) | Models |
|---|---|---|---|---|
| H100 SXM (sm_90) | NVLink, TP4 and TP8 | 0.35.0 (vllm/vllm-openai:v0.35.0) | 13.2.1 / 13.5 | Qwen3.8-27B NVFP4, GLM-5.3-Flash NVFP4, GLM-5.3 NVFP4, DeepSeek-V4.1-Flash NVFP4, Nemotron-3-Super-120B-A12B NVFP4, Qwen3.8-Flash-Next NVFP4, MiniMax-M3.1-Flash (Marlin backends) |
| H100 SXM (sm_90) | NVLink, TP4 | main 94e09ea83c | 13.2.1 / 13.5 | Qwen3.8-27B NVFP4 (`qwen35_ffn`), GLM-5.3-Flash NVFP4 (`glm5next_mla`) |
| H100 SXM, 2 nodes | NDR InfiniBand 400G, TP8 = 4+4 | main 94e09ea83c | 13.2.1 / 13.5 | GLM-5.3-Flash NVFP4 |
| GH200 | NDR InfiniBand 400G, TP4 = 2+2 (NVLink P2P off) | main 94e09ea83c | 13.2.1 / 13.2 | GLM-5.3-Flash NVFP4 |
| L40S (sm_89) | PCIe, TP4 and TP8 | 0.35.0 (vllm/vllm-openai:v0.35.0) | 13.2.1 / 13.5 | Qwen3.8-27B NVFP4, Nemotron-3-Super-120B-A12B NVFP4, Qwen3.8-Flash-Next NVFP4, MiniMax-M3.1-Flash |
| L40S (sm_89) | PCIe, TP4 | main 94e09ea83c | 13.2.1 | Qwen3.8-27B NVFP4 |
| RTX PRO 6000 Blackwell Server (sm_120) | ConnectX-8 400G RoCE, TP4/TP8 | main 94e09ea83c | 13.2.1 / 13.5 | MiniMax-M3.1-Flash (`minimax_attn`) |
| DGX Station GB300 (sm_103), 2 nodes | ConnectX-8 back to back, TP2 = 1+1 | 0.35.0 (vllm/vllm-openai:v0.35.0, arm64) | 13.2.1 / 13.3 | Qwen3.8-27B NVFP4, GLM-5.3 NVFP4, DeepSeek-V4.1-Flash NVFP4, Nemotron-3-Super-120B-A12B NVFP4, Qwen3.8-Flash-Next NVFP4, MiniMax-M3.1-Flash, GLM-5.3-Flash NVFP4 (0.5.7) |
| DGX Station GB300 (sm_103), 2 nodes | ConnectX-8 back to back, TP2 = 1+1 | main 85a084c38c (wheel) | 13.2.1 / 13.3 | GLM-5.3 NVFP4 (`dsa_attn`), GLM-5.3-Flash NVFP4 (`VLLM_KNAPSACK_GLM5NEXT_MIXER`) |
| RTX 4090 (sm_89) | single GPU | main 85a084c38c | 13.0 | test suite and GPU tests |

Not supported:
- GLM-5.3-Flash on sm_89 (L40S, RTX 4090): vLLM itself has no sparse-MLA attention backend there, so it fails in plain TP too.
- vLLM releases 0.33.0 and 0.34.0: the plugin stops at startup with `HookPointMissing` (`SparseIndexerTopk.forward_prefill`), before loading anything. They will not be supported.
- NVFP4 checkpoints on Hopper with vLLM 0.35.0: vLLM picks its HUMMING NVFP4 kernels by default, and some checkpoints refuse them in plain TP too: MiniMax-M3.1-Flash (`Per-token NVFP4 activation scales are not supported by HUMMING`) and Muse Spark (`MuseSpark NVFP4 MoE requires FLASHINFER_TRTLLM or Marlin on Hopper`). Pass `--moe-backend marlin --linear-backend marlin`; with them MiniMax-M3.1-Flash runs with and without replication.
- Before 0.5.7, GLM-5.x-Next replication on DGX Station GB300 with vLLM 0.35.0 failed at startup with an illegal memory access in the canonical sparse top-k (warmup over an uninitialized KV cache left top-k slots unwritten); fixed in 0.5.7.
- Replicating every layer can leave no memory for the KV cache: at TP8 on 80 GB H100, every DSA layer of GLM-5.3 (78 layers, +18.9 GiB per GPU) and every attention mixer of DeepSeek-V4.1-Flash (+11.4 GiB per GPU) do not fit, and vLLM stops at startup (CUDA out of memory, or no memory for the cache blocks). Use `VLLM_KNAPSACK_PLAN=auto`, which sizes the plan to the memory left, or name fewer layers.

Two traps of vLLM main 94e09ea83c in multi-node serving, with or without the plugin:
- Automatic NUMA binding crashes the headless node (`Executable was changed during NUMA binding context`): pass `--no-numa-bind`.
- vLLM counts the ranks per node from the visible GPUs. When a node runs fewer ranks than it has GPUs, expose only those GPUs (e.g. Slurm `--gres=gpu:4`), or the head node fails with `assert remote_message_queue is not None`.

## Tests

The pull requests' own tests run unchanged against an upstream vLLM with the plugin applied, plus the plugin's own tests:

```bash
pip install -e '.[test]'
pytest tests
```

The suite runs on CPU, plus a few tests that need a CUDA GPU and skip without one; on an RTX 4090 against 85a084c38c: 325 passed, 3 skipped; against 0.35.0rc2: 327 passed, 2 skipped; in the vllm/vllm-openai:v0.35.0 image on an H100: 336 passed, 1 skipped (`test_nemotron_h_mamba_head_groups_gpu.py` needs vLLM's own `tests` package, which the image does not ship). Without the patches, the top-k tests fail (negative control). End-to-end runs of the plugin are listed under [Where it has run](#where-it-has-run).

## License

Apache-2.0, like vLLM.

## Releases

Pushing a GitHub release whose tag is `v<version>` (the `__version__` in `src/vllm_knapsack_weight_replication/__init__.py`) publishes the wheel and sdist to PyPI through trusted publishing: no PyPI token is stored in the repository. The workflow refuses a tag that does not match the version, and checks that the wheel carries every file the plugin loads.
