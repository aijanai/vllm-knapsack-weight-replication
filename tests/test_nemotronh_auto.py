# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The planner on Nemotron-H: which planner copy is served, and the compile wrapper."""

from vllm.model_executor.layers import tp_replication, tp_replication_planner
from vllm.model_executor.models import nemotron_h


def test_the_one_planner_copy_is_served():
    # models.planner's copies (KV grouping, head groups, shard_major_index).
    assert "upstream/planner/" in tp_replication_planner.__file__
    assert hasattr(tp_replication_planner, "KVGrouping")
    assert hasattr(tp_replication, "HeadGroupSplit")
    assert hasattr(tp_replication, "shard_major_index")
    assert nemotron_h.ATTN_KIND == "nemotronh_attn"


def test_model_init_keeps_the_compile_wrapper():
    init = nemotron_h.NemotronHModel.__init__
    # The support_torch_compile wrapper, kept by the transplant around this
    # feature's __init__.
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
