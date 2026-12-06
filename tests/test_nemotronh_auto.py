# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The planner on Nemotron-H: which planner copy is served, and the probe skip."""

import json

from vllm.model_executor.layers import tp_replication, tp_replication_planner
from vllm.model_executor.models import nemotron_h

from vllm_knapsack_weight_replication.models import nemotronh_auto


def test_newer_planner_modules_are_served():
    # nemotronh_auto's copies (KV grouping, head groups), not dsa_auto's.
    assert "nemotronh_auto" in tp_replication_planner.__file__
    assert hasattr(tp_replication_planner, "KVGrouping")
    assert hasattr(tp_replication, "HeadGroupSplit")
    assert nemotron_h.ATTN_KIND == "nemotronh_attn"


def test_probe_skips_configs_it_cannot_cut(tmp_path):
    def config(name: str, cfg: dict) -> str:
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(cfg))
        return str(tmp_path / name)

    vl = config(
        "vl", {"model_type": "nemotron_h_omni", "llm_config": {"hidden_size": 8}}
    )
    text = config(
        "text",
        {
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "num_hidden_layers": 4,
            "hybrid_override_pattern": "M*M-",
        },
    )
    other = config("other", {"model_type": "llama"})
    assert nemotronh_auto.probe_cannot_cut(vl)
    assert not nemotronh_auto.probe_cannot_cut(text)
    assert not nemotronh_auto.probe_cannot_cut(other)


def test_model_init_keeps_the_compile_wrapper():
    init = nemotron_h.NemotronHModel.__init__
    # The support_torch_compile wrapper, holding this feature's __init__.
    assert "old_init" in init.__code__.co_freevars
    inner = init.__closure__[init.__code__.co_freevars.index("old_init")]
    assert "nemotronh_auto" in inner.cell_contents.__code__.co_filename


def test_mamba_head_groups_are_served():
    import inspect

    from vllm.model_executor.layers.mamba import mamba_mixer2, mamba_mixer2_groups

    assert "nemotronh_auto" in mamba_mixer2_groups.__file__
    params = inspect.signature(mamba_mixer2.MambaMixer2.__init__).parameters
    assert "head_groups" in params
    assert nemotron_h.MAMBA_KIND == "nemotronh_mamba"
