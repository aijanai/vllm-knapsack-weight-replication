# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron-H layers split into head groups (VLLM_KNAPSACK_PLAN) on one GPU.

A tiny random Nemotron-H (Mamba2 + attention + MLP) generates greedily twice at
TP=1: plain, and with every attention and/or Mamba2 layer planned and split
into the head groups a TP=2 rank would hold (two KV or state sub-layers, two
kernel calls per layer, outputs concatenated before o_proj/out_proj). Same
weights, so the tokens and their logprobs must match: the split only regroups
the heads.
"""

import pytest
import torch
from transformers import NemotronHConfig

from vllm.model_executor.layers import tp_replication_planner
from vllm.model_executor.layers.tp_replication import HeadGroupSplit

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"
)

KV_HEADS, GROUPS = 2, 2
PROMPTS = [[1, 5, 9, 13, 17, 21, 25, 29], [3, 4, 5], list(range(2, 70))]


def _tiny_checkpoint(path) -> str:
    NemotronHConfig(
        architectures=["NemotronHForCausalLM"],
        vocab_size=512,
        hidden_size=256,
        layers_block_type=["mamba", "attention", "mlp", "mamba", "attention", "mlp"],
        num_attention_heads=4,
        num_key_value_heads=KV_HEADS,
        head_dim=64,
        mamba_num_heads=8,
        mamba_head_dim=64,
        n_groups=2,
        ssm_state_size=64,
        conv_kernel=4,
        chunk_size=128,
        intermediate_size=512,
        max_position_embeddings=1024,
        num_nextn_predict_layers=0,
        torch_dtype="bfloat16",
    ).save_pretrained(path)
    return str(path)


def _generate(model: str, eager: bool) -> list:
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    llm = LLM(
        model=model,
        load_format="dummy",
        skip_tokenizer_init=True,
        enforce_eager=eager,
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.3,
        seed=0,
    )
    params = SamplingParams(temperature=0, max_tokens=24, logprobs=3, detokenize=False)
    outs = llm.generate([{"prompt_token_ids": p} for p in PROMPTS], params)
    result = [
        (
            list(o.outputs[0].token_ids),
            [
                {t: lp.logprob for t, lp in step.items()}
                for step in o.outputs[0].logprobs
            ],
        )
        for o in outs
    ]
    del llm
    cleanup_dist_env_and_memory()
    return result


# Eager, and compiled with CUDA graphs (the serving path).
# Attention alone, or with Mamba2 (with the fake TP=2 an unsplit attention
# layer would be sharded, so Mamba2 is not split alone here).
@pytest.mark.parametrize("plan", ["nemotronh_attn:0-5", "*:0-5"])
@pytest.mark.parametrize("eager", [True, False])
def test_head_groups_generate_like_one_call(tmp_path, monkeypatch, eager, plan):
    from triton.runtime.autotuner import Autotuner

    from vllm.model_executor.models import nemotron_h
    from vllm.platforms import interface
    from vllm.triton_utils import tp_synced_autotune

    # The engine runs in this process: keep the autotune sync it installs
    # (hooks, layout check, cached imports) from leaking into later tests.
    for name in ("_installed", "_layout_ok", "_deps"):
        monkeypatch.setattr(tp_synced_autotune, name, getattr(tp_synced_autotune, name))
    for name in ("run", "check_disk_cache"):
        monkeypatch.setattr(Autotuner, name, getattr(Autotuner, name))
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # Greedy needs no FlashInfer sampling kernel (a JIT build on some hosts).
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    monkeypatch.setenv("VLLM_KNAPSACK_NEMOTRON_H_MIXER", "0")
    monkeypatch.delenv("VLLM_KNAPSACK_PLAN", raising=False)
    model = _tiny_checkpoint(tmp_path / "nemotron_h_tiny")
    plain = _generate(model, eager)

    # Split as at TP=2, on one GPU: the layer asks for the groups of TP=2, and
    # the platform sizes the KV page for the groups' kv heads.
    monkeypatch.setattr(tp_replication_planner, "_plan", {})
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", plan)
    monkeypatch.setattr(
        nemotron_h,
        "attn_head_groups",
        lambda cfg, tp: HeadGroupSplit(
            cfg.num_attention_heads, cfg.num_key_value_heads, GROUPS
        ),
    )
    monkeypatch.setattr(
        nemotron_h, "get_tensor_model_parallel_world_size", lambda: GROUPS
    )
    monkeypatch.setattr(
        interface, "_attn_kv_heads_per_rank", lambda cfg: KV_HEADS // GROUPS
    )
    built, built_mamba = [], []
    init = nemotron_h.NemotronHAttention.__init__
    init_mamba = nemotron_h.MambaMixer2.__init__

    def record(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.head_groups is not None:
            built.append(self)

    def record_mamba(self, *args, **kwargs):
        init_mamba(self, *args, **kwargs)
        if self.head_groups:
            built_mamba.append(self)

    monkeypatch.setattr(nemotron_h.NemotronHAttention, "__init__", record)
    monkeypatch.setattr(nemotron_h.MambaMixer2, "__init__", record_mamba)
    split = _generate(model, eager)

    assert len(built) == 2
    assert len(built_mamba) == (0 if plan.startswith("nemotronh_attn") else 2)
    for mixer in built_mamba:
        assert [g.prefix.rpartition(".")[2] for g in mixer.groups] == ["g0", "g1"]
    for attn in built:
        assert attn.head_groups is not None and list(attn.attn) == ["g0", "g1"]
        for sub in attn.attn.values():
            assert (sub.num_heads, sub.num_kv_heads) == (2, 1)
    for (p_tok, p_lp), (s_tok, s_lp) in zip(plain, split):
        assert p_tok == s_tok
        for a, b in zip(p_lp, s_lp):
            assert a.keys() == b.keys()
            for t in a:
                assert a[t] == pytest.approx(b[t], abs=1e-3)
