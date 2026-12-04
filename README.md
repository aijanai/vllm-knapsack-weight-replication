# vllm-knapsack-weight-replication

TP block replication for vLLM. Under tensor parallelism every attention or MLP block ends with an all-reduce. On slow links between GPUs (PCIe, Ethernet between nodes) those all-reduces dominate the step. Replication keeps chosen blocks whole on every TP rank: each rank computes the block's full output, so the all-reduce after it disappears, at the cost of the block's weights on every rank. The method, the measurements and where it does not help are in the RFC, vllm-project/vllm#66873.

This package carries the code of the vLLM pull requests as a vLLM general plugin, so it runs on an upstream vLLM without waiting for the reviews. Each feature keeps the switch name of its pull request, and the plugin steps aside for any feature the installed vLLM already ships.

## Use

```bash
pip install vllm-knapsack-weight-replication          # inside the vLLM environment or image
export VLLM_KNAPSACK_QWEN3_5_FFN=1                     # pick a replication switch (table below)
vllm serve Qwen/Qwen3.5-27B --tensor-parallel-size 4   # unchanged command
```

With no switch set the plugin does nothing.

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
| GLM-5.x-Next KDA and MLA mixers | vllm-project/vllm#66868 | to do |
| `VLLM_KNAPSACK_DSV41_MIXER` | vllm-project/vllm#66869: DeepSeek-V4.1 keeps every attention layer whole | ported |
| Qwen4Exp GDN and QSA mixers | vllm-project/vllm#66870 | to do |
| Muse Spark attention | vllm-project/vllm#66871 | to do |
| NemotronH Mamba2 and attention mixers | vllm-project/vllm#66872 | to do |
| `VLLM_KNAPSACK_PLAN` | Online planner (this package, not a pull request): per-layer plans, picked at startup from a probe and a memory budget | DSA models, DeepSeek-V4.1 |

A replication switch installs what it needs underneath: the synced autotune for every model, and the canonical top-k for the sparse-attention models. Without them the ranks of a replicated block drift apart in the last bits, and nothing re-syncs them.

## Online planner

Instead of replicating every layer, `VLLM_KNAPSACK_PLAN` picks which ones:

```bash
export VLLM_KNAPSACK_PLAN=auto VLLM_KNAPSACK_PROBE=1
export VLLM_KNAPSACK_SESSIONS=4 VLLM_KNAPSACK_ISL=2048 VLLM_KNAPSACK_OSL=256
vllm serve <model> --tensor-parallel-size 2   # unchanged command
```

- With `VLLM_KNAPSACK_PROBE=1`, `vllm serve` first runs a probe on small copies of the same server, with the decoder cut to a few layers and the real weights of those layers. It starts the server twice to measure memory, then times decode and prefill steps with `vllm bench forward` in five variants: plain TP, TP without ShardQ, TP with the canonical top-k, both, and every layer replicated. The result is cached per server command (`VLLM_KNAPSACK_PROBE_RESULT`).
- The plan spends the memory left after the plain-TP weights, the KV of `VLLM_KNAPSACK_SESSIONS` x `VLLM_KNAPSACK_SESSION_TOKENS` (default `max_model_len`), activations and the drafter. It replicates layers only if the gain per request (`ISL` prefill chunks plus `OSL / (1 + VLLM_KNAPSACK_SPEC_ACCEPT)` decode steps at `VLLM_KNAPSACK_DECODE_BS`) beats the fixed cost of replicating at all, measured against the better of TP with and without ShardQ. Otherwise the plan is empty.
- With `VLLM_KNAPSACK_KV_OFFLOAD_GIB` (host RAM per rank for KV, as given to the server's KV offloading), the plan may also push the KV of idle sessions (all but `DECODE_BS` of the `SESSIONS`) to host RAM to replicate more. Each byte is charged its reload: a resumed request finds its KV on the host with probability spilled / idle KV, and reloads it at the measured host-to-device bandwidth. So the plan weighs replication against plain TP with every session's KV on the GPU.
- An explicit plan names the layers instead: `VLLM_KNAPSACK_PLAN="dsa_attn:0-77"` (DSA attention) or `"dsv41_mixer:0-60"` (the DeepSeek-V4.1 attention mixer); `*` matches either. With the variable unset, the per-model switches apply unchanged.
- Startup logs the budget, the plan and the replicated GiB per rank (`TP replication budget/plan:`).
- DSA models (DeepSeek-V3.2, GLM-5.x) and DeepSeek-V4.1 read the plan; the probe runs on a single node. Under a DeepSeek-V4.1 plan the attention class is the one that serves the sharded layers, and the specialized decode (`decode_backend=latency_specialized`) is off.
- MiniMax-M3 does not read the plan yet: its indexer and KV layout are set for the whole model by the switch, so a per-layer plan needs changes beyond the model file.

## Offline planner

`tools/offline_planner/` holds the roofline planner used to choose the per-model switches before the online planner existed: safetensors headers plus measured all-reduce tables (`tar/`) give the expected step time of each plan. It is a research tool, kept in the repository but not shipped in the package; see its README.

## How it works

- The files the pull requests add (`tp_synced_autotune.py`, `canonical_topk.py`, `qwen3_5_replicate.py`) are copied unchanged and exposed under their upstream module names, so code written against the pull requests imports them as is. One local change: `canonical_topk.py` skips the blocks past each row's end, so its CUDA-graph grid sized by `max_model_len` costs little at short contexts (72 to 14 us for 32 rows of 2K in a 200K buffer, output unchanged).
- Where a pull request edits vLLM, the plugin wraps the function or class at that point instead. For example, it wraps the sparse-indexer top-k entry points rather than each caller, and the model's MLP class rather than the line that builds it.
- The model pull requests edit constructors and forward passes deep inside the model files, where a wrapper cannot reach. For those the package carries the PR's files unchanged (`upstream/<feature>/`) and a manifest of the symbols each PR changes, with the hash of their source at the PR base. When vLLM imports the module, each listed symbol is checked against the installed source and replaced in memory by the PR's version, compiled in the module's own namespace. `tools/sync_pr.py` regenerates the copies and the manifest from the PR branches.
- Every patch checks that its hook point exists, and the transplanted symbols must match the PR base exactly. On a vLLM where one moved, the plugin stops with an error naming it and patches nothing, never silently. Files on disk are never modified.
- The DSA PR's one-line change to `SparseMLACommonImpl` (the masked-MHA head count) is not carried: the PR's own attention layer recomputes that gate for replicated layers, which is the only case where it differs.

## Compatibility

Tested against vLLM main at 85a084c38c (2026-11-25), the base of the pull requests. Newer vLLM builds work while the hook points stay and, for the model pull requests, while the patched symbols keep their source; the error above names the one that moved.

## Tests

The pull requests' own tests run unchanged against an upstream vLLM with the plugin applied, plus the plugin's own tests:

```bash
pip install -e '.[test]'
pytest tests
```

Validated so far: the tests above on an RTX 4090 (86 passed; 2 skipped, which need SM90+), including the DSA and MiniMax-M3 pull requests' own tests and the transplant checks, and a serve smoke test with Qwen3.5-0.8B. Without the patches, the top-k tests fail (negative control). Measurements of the method on multi-node setups are in the RFC; end-to-end runs of the plugin itself on them are in progress.

## License

Apache-2.0, like vLLM.

## Releases

Pushing a GitHub release whose tag is `v<version>` (the `__version__` in `src/vllm_knapsack_weight_replication/__init__.py`) publishes the wheel and sdist to PyPI through trusted publishing: no PyPI token is stored in the repository. The workflow refuses a tag that does not match the version, and checks that the wheel carries every file the plugin loads.
