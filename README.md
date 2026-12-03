# vllm-tp-replication

TP block replication for vLLM. Under tensor parallelism every attention or MLP block ends with an all-reduce. On slow links between GPUs (PCIe, Ethernet between nodes) those all-reduces dominate the step. Replication keeps chosen blocks whole on every TP rank: each rank computes the block's full output, so the all-reduce after it disappears, at the cost of the block's weights on every rank. The method, the measurements and where it does not help are in the RFC, vllm-project/vllm#66873.

This package carries the code of the vLLM pull requests as a vLLM general plugin, so it runs on an upstream vLLM without waiting for the reviews. Each feature keeps the switch name of its pull request, and the plugin steps aside for any feature the installed vLLM already ships.

## Use

```bash
pip install vllm-tp-replication              # inside the vLLM environment or image
export VLLM_QWEN3_5_REPLICATE_FFN=1          # pick a replication switch (table below)
vllm serve Qwen/Qwen3.5-27B --tensor-parallel-size 4   # unchanged command
```

With no switch set the plugin does nothing.

## What is in it

| Switch | Pull request | Status |
| --- | --- | --- |
| `VLLM_TRITON_SYNC_AUTOTUNE_TP` | vllm-project/vllm#66526: every TP rank adopts rank 0's Triton autotune choice | ported |
| `VLLM_DETERMINISTIC_SPARSE_TOPK` | vllm-project/vllm#67044: canonical sparse-indexer top-k, the same set and order on every rank | ported |
| `VLLM_QWEN3_5_REPLICATE_FFN` | vllm-project/vllm#67285: dense Qwen3.5 keeps every MLP whole | ported |
| MiniMax-M3 attention | vllm-project/vllm#66378 | to do |
| DSA (DeepSeek-V3.2, GLM-5.x) sparse-MLA attention | vllm-project/vllm#66867 | to do |
| GLM-5.x-Next KDA and MLA mixers | vllm-project/vllm#66868 | to do |
| DeepSeek-V4.1 attention | vllm-project/vllm#66869 | to do |
| Qwen4Exp GDN and QSA mixers | vllm-project/vllm#66870 | to do |
| Muse Spark attention | vllm-project/vllm#66871 | to do |
| NemotronH Mamba2 and attention mixers | vllm-project/vllm#66872 | to do |

A replication switch installs what it needs underneath: the synced autotune for every model, and the canonical top-k for the sparse-attention models. Without them the ranks of a replicated block drift apart in the last bits, and nothing re-syncs them.

## How it works

- The files the pull requests add (`tp_synced_autotune.py`, `canonical_topk.py`, `qwen3_5_replicate.py`) are copied unchanged and exposed under their upstream module names, so code written against the pull requests imports them as is.
- Where a pull request edits vLLM, the plugin wraps the function or class at that point instead. For example, it wraps the sparse-indexer top-k entry points rather than each caller, and the model's MLP class rather than the line that builds it.
- Every patch checks that its hook point exists. On a vLLM where one moved, the plugin stops with an error naming it, never silently.

## Compatibility

Tested against vLLM main at 85a084c38c (2026-11-25), the base of the pull requests. Newer vLLM builds work while the hook points stay; the error above names the one that moved.

## Tests

The pull requests' own tests run unchanged against an upstream vLLM with the plugin applied, plus the plugin's own tests:

```bash
pip install -e '.[test]'
pytest tests
```

Validated so far: the tests above on an RTX 4090 (60 passed; 2 skipped, which need SM90+), and a serve smoke test with Qwen3.5-0.8B. Without the patches, the top-k tests fail (negative control). Multi-GPU runs, where replication actually matters, are still to be done.

## License

Apache-2.0, like vLLM.
