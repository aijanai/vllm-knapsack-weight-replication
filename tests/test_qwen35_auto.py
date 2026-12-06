# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The planner on dense Qwen3.5: per-layer MLP plans through the PR's wrappers.

The helper tests are amassidda/tp-auto-pkg-qwen35's
(tests/models/test_qwen3_5_replicate_ffn.py); the decoder tests check this
package's wrappers, which stand in for the branch's model-file edits.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models import qwen3_5_replicate as replicate

from vllm_knapsack_weight_replication.models import qwen3_5, qwen35_auto


def _config(model_type="qwen3_5_text"):
    return SimpleNamespace(model_type=model_type)


def _layout(dcp=1, pcp=1, ep=False, sp_moe=False):
    return SimpleNamespace(
        decode_context_parallel_size=dcp,
        prefill_context_parallel_size=pcp,
        enable_expert_parallel=ep,
        use_sequence_parallel_moe=sp_moe,
    )


# Per-layer plans (VLLM_KNAPSACK_PLAN, kind "qwen35_ffn").


@pytest.fixture
def plan(monkeypatch: pytest.MonkeyPatch):
    from vllm.model_executor.layers import tp_replication_planner as planner

    monkeypatch.setattr(planner, "_plan", {})
    setups: list[int] = []
    monkeypatch.setattr(replicate, "setup_replicated_ffn", lambda *a: setups.append(1))

    def set_plan(value: str, switch: bool = False) -> list[int]:
        monkeypatch.setenv("VLLM_KNAPSACK_PLAN", value)
        monkeypatch.setenv("VLLM_KNAPSACK_QWEN3_5_FFN", str(int(switch)))
        return setups

    return set_plan


_CFG = SimpleNamespace(
    model_config=SimpleNamespace(hf_text_config=_config()),
    parallel_config=_layout(),
)


@pytest.mark.parametrize("switch", [False, True])
def test_unset_plan_is_the_switch(plan, switch):
    setups = plan("", switch)
    assert all(replicate.replicate_ffn(i, _CFG) == switch for i in range(4))
    # The model's __init__ runs the switch's setup, as before.
    assert setups == []


def test_plan_names_the_layers_and_sets_up_once_per_layer(plan):
    setups = plan("qwen35_ffn:1-2", switch=True)
    assert [replicate.replicate_ffn(i, _CFG) for i in range(4)] == [
        False,
        True,
        True,
        False,
    ]
    assert setups == [1, 1]
    plan("none", switch=True)
    from vllm.model_executor.layers import tp_replication_planner as planner

    planner._plan.clear()
    assert not replicate.replicate_ffn(1, _CFG)


# Qwen3.8-27B: three GDN layers, then one full-attention layer (64 layers).
_LAYER_TYPES = [
    "full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)
]


def _vllm_config(tp=4, num_spec=0, **parallel):
    hf = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        num_key_value_heads=4,
        head_dim=256,
        layer_types=_LAYER_TYPES,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=hf, dtype=torch.bfloat16, max_model_len=4096
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            **{**_layout().__dict__, **parallel},
        ),
        speculative_config=(
            SimpleNamespace(num_speculative_tokens=num_spec) if num_spec else None
        ),
    )


@pytest.fixture
def gdn_state(monkeypatch: pytest.MonkeyPatch):
    from vllm.model_executor.models import qwen3_5

    base = qwen3_5.Qwen3_5ForCausalLMBase
    # One GDN layer: 100 + 300 fp32 elements per request.
    monkeypatch.setattr(
        base, "get_mamba_state_shape_from_config", lambda cfg: ((100,), (3, 100))
    )
    monkeypatch.setattr(
        base,
        "get_mamba_state_dtype_from_config",
        lambda cfg: (torch.float32, torch.float32),
    )


def test_kv_bytes_count_attention_per_token_and_gdn_per_request(monkeypatch, gdn_state):
    monkeypatch.setenv("VLLM_KNAPSACK_SESSION_TOKENS", "1000")
    total, layer = replicate.kv_bytes_per_token(_vllm_config(tp=4), 0, 64)
    # 4 KV heads at TP4: one per rank, k and v, 256 x bf16.
    assert layer == 2 * 1 * 256 * 2
    assert total == 16 * layer + 48 * (400 * 4) // 1000
    # TP8 cannot split 4 KV heads further: still one per rank.
    assert replicate.kv_bytes_per_token(_vllm_config(tp=8), 0, 4)[1] == layer


@pytest.mark.parametrize("num_spec", [0, 3])
def test_auto_offers_every_mlp_after_the_first(monkeypatch, gdn_state, num_spec):
    from vllm.model_executor.layers import tp_replication_planner as planner

    calls = []
    monkeypatch.setattr(planner, "plan_blocks", lambda *a: calls.append(a))
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "auto")
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", "8")
    mlp = torch.nn.Linear(10, 10, bias=False, dtype=torch.bfloat16)  # 200 B
    first = SimpleNamespace(layer_idx=32, mlp=mlp)
    cfg = _vllm_config(tp=4, num_spec=num_spec)

    replicate.plan_ffn_replication(cfg, first, 32, 64)

    ((blocks, _, kv, layer_kv),) = calls
    assert [b.layer_idx for b in blocks] == list(range(33, 64))
    assert {b.kind for b in blocks} == {"qwen35_ffn"}
    assert {b.extra_bytes for b in blocks} == {200 * 3}
    itemsize = torch.get_default_dtype().itemsize
    assert {b.ar_bytes for b in blocks} == {8 * (1 + num_spec) * 5120 * itemsize}
    assert (kv, layer_kv) == replicate.kv_bytes_per_token(cfg, 32, 64)


@pytest.mark.parametrize(
    "plan_value, parallel",
    [
        ("", {}),
        ("qwen35_ffn:3", {}),
        ("auto", {"enable_expert_parallel": True}),
        ("auto", {"decode_context_parallel_size": 2}),
    ],
)
def test_no_auto_plan_without_auto_or_in_refused_layouts(
    monkeypatch, plan_value, parallel
):
    from vllm.model_executor.layers import tp_replication_planner as planner

    calls = []
    monkeypatch.setattr(planner, "plan_blocks", lambda *a: calls.append(a))
    monkeypatch.setenv("VLLM_KNAPSACK_PLAN", plan_value)
    first = SimpleNamespace(layer_idx=0, mlp=torch.nn.Linear(2, 2))
    replicate.plan_ffn_replication(_vllm_config(**parallel), first, 0, 64)
    assert calls == []


def test_partial_outputs_chain_through_a_mixed_plan():
    flags = [True, False, True, True]
    layers = [
        SimpleNamespace(
            layer_idx=i,
            mlp_output_is_partial=f,
            input_layernorm=SimpleNamespace(reduce_inputs=f),
        )
        for i, f in enumerate(flags)
    ]
    partial = replicate.chain_partial_outputs(layers)
    # Each input norm reduces what the previous layer left partial.
    assert [x.input_layernorm.reduce_inputs for x in layers] == [
        True,
        True,
        False,
        True,
    ]
    assert partial == {1, 3, 4}


class _Recorder(torch.nn.Module):
    """Stands in for the mixers and the MLP base class; records disable_tp."""

    def __init__(self, *args, disable_tp: bool = False, **kwargs) -> None:
        super().__init__()
        self.disable_tp = disable_tp


def _module(monkeypatch, module: str):
    if module == "generic":
        from vllm.model_executor.models import qwen3_5 as mod
    else:
        from vllm.models.qwen3_5.nvidia import model as mod

        monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 2)
        monkeypatch.setattr(mod, "flashinfer_trtllm_fused_allreduce_norm", object())
    monkeypatch.setattr(mod, "QwenGatedDeltaNetAttention", _Recorder)
    # The PR's wrapper around a stand-in MLP: it makes the per-layer choice.
    monkeypatch.setattr(mod, "Qwen3NextMLP", qwen3_5._replicating(_Recorder))
    return mod


def _decoder_config(monkeypatch, num_layers: int = 3):
    import vllm.config

    cfg = _vllm_config(tp=2)
    hf = cfg.model_config.hf_text_config
    hf.hidden_act, hf.intermediate_size, hf.rms_norm_eps = "silu", 8, 1e-6
    hf.num_hidden_layers = num_layers
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.quant_config = None
    # The MLP wrapper reads the config vLLM sets while it builds the model.
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: cfg)
    return cfg


@pytest.mark.parametrize("module", ["generic", "cuda"])
def test_wrapped_mlp_follows_the_plan(monkeypatch, default_vllm_config, plan, module):
    mod = _module(monkeypatch, module)
    plan("qwen35_ffn:1")
    cfg = _decoder_config(monkeypatch)
    layers = [
        mod.Qwen3_5DecoderLayer(cfg, "linear_attention", prefix=f"model.layers.{i}")
        for i in range(3)
    ]
    assert [x.mlp.disable_tp for x in layers] == [False, True, False]
    if module == "cuda":
        # As built by the PR: the replicated layer's own norm reduces nothing.
        assert [x.mlp_output_is_partial for x in layers] == [True, False, True]
        assert [x.input_layernorm.reduce_inputs for x in layers] == [
            True,
            False,
            True,
        ]
        # The model wrapper then chains each norm to the previous MLP.
        assert replicate.chain_partial_outputs(layers) == {1, 3}
        assert [x.input_layernorm.reduce_inputs for x in layers] == [
            True,
            True,
            False,
        ]


@pytest.mark.parametrize("module", ["generic", "cuda"])
def test_switch_alone_replicates_every_mlp_and_its_norm(
    monkeypatch, default_vllm_config, plan, module
):
    mod = _module(monkeypatch, module)
    plan("", switch=True)
    cfg = _decoder_config(monkeypatch)
    layers = [
        mod.Qwen3_5DecoderLayer(cfg, "linear_attention", prefix=f"model.layers.{i}")
        for i in range(2)
    ]
    assert all(x.mlp.disable_tp for x in layers)
    if module == "cuda":
        # The PR builds the input norm after clearing the flag: no all-reduce.
        assert not any(x.mlp_output_is_partial for x in layers)
        assert not any(x.input_layernorm.reduce_inputs for x in layers)


def test_only_the_models_first_layer_plans(monkeypatch, default_vllm_config, plan):
    import vllm.distributed

    mod = _module(monkeypatch, "generic")
    plan("auto")
    calls = []
    monkeypatch.setattr(
        replicate, "plan_ffn_replication", lambda *a: calls.append(a[1:])
    )
    monkeypatch.setattr(
        vllm.distributed,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    cfg = _decoder_config(monkeypatch, num_layers=3)
    # An MTP layer (built outside the model) never plans.
    mod.Qwen3_5DecoderLayer(cfg, "linear_attention", prefix="mtp.layers.0")
    assert calls == []
    monkeypatch.setattr(qwen35_auto, "_building_model", 1)
    for i in range(3):
        mod.Qwen3_5DecoderLayer(cfg, "linear_attention", prefix=f"model.layers.{i}")
    ((first, start, end),) = calls
    assert (first.layer_idx, start, end) == (0, 0, 3)
