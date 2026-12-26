# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The pull requests' own tests run here unchanged: the patches are applied first,
so `vllm.triton_utils.tp_synced_autotune` and friends resolve to this package."""

import pytest
import torch

from vllm_knapsack_weight_replication import (
    _envs,
    _served,
    _transplant,
    autotune_patch,
    topk_patch,
)
from vllm_knapsack_weight_replication._patching import HookPointMissing
from vllm_knapsack_weight_replication.models import (
    deepseek_v41,
    dsa,
    dsa_auto,
    dsv41_auto,
    ergo,
    glm5next,
    glm5next_auto,
    inkling2,
    minimax_m3_auto,
    muse_spark,
    nemotron_h,
    nemotronh_auto,
    planner,
    qwen3_5,
    qwen4exp,
    qwen35_auto,
)

_envs.register()
autotune_patch.apply()
topk_patch.apply()

# Applied as the plan does (a misfit warns), so one vLLM can test every feature
# that fits it; the tests of a feature that does not are skipped.
_MODEL_PATCHES = {
    # The one planner copy every *_auto feature reads.
    "planner": planner,
    "qwen3_5": qwen3_5,
    "dsa": dsa,
    "dsa_auto": dsa_auto,
    "dsv41": deepseek_v41,
    "dsv41_auto": dsv41_auto,
    # Carries the MiniMax-M3 PR and replaces minimax_m3, as the plugin does.
    "minimax_m3_auto": minimax_m3_auto,
    "glm5next": glm5next,
    "glm5next_auto": glm5next_auto,
    "qwen35_auto": qwen35_auto,
    "muse_spark": muse_spark,
    "ergo": ergo,
    "inkling2": inkling2,
    # Qwen4Exp and Nemotron-H patch the same Platform helpers; Nemotron-H's tests
    # check them, so its version goes last.
    "qwen4exp": qwen4exp,
    "nemotron_h": nemotron_h,
    "nemotronh_auto": nemotronh_auto,
}
UNFIT: dict[str, str] = {}
for _feature, _module in _MODEL_PATCHES.items():
    with _served.lenient((f"test:{_feature}",)):
        try:
            _module.apply()
            _manifests = getattr(_module, "MANIFESTS", None)
            _manifest = getattr(_module, "manifest", None)
            if _manifests is not None:
                _manifest = _transplant.pick(_manifests, _feature)
            if _manifest is not None:
                _transplant.check_manifest(_manifest, _feature, imported=True)
        except HookPointMissing as err:
            UNFIT[_feature] = str(err)

# Test file -> the features it needs.
_NEEDS = {
    "test_glm5next_replicate_mixer.py": ("glm5next",),
    "test_glm5next_auto.py": ("glm5next", "glm5next_auto"),
    "test_dsa_replicate_routing.py": ("dsa",),
    "test_dsv41_auto.py": ("dsv41", "dsv41_auto"),
    "test_minimax_m3_replicate_attn.py": ("minimax_m3_auto",),
    "test_minimax_m3_auto.py": ("minimax_m3_auto",),
    "test_qwen3_5_replicate_ffn.py": ("qwen3_5",),
    "test_qwen35_auto.py": ("qwen3_5", "qwen35_auto"),
    "test_muse_spark_replicate_attn.py": ("muse_spark",),
    "test_ergo_replicate_attn.py": ("ergo",),
    "test_inkling2_replicate_attn.py": ("inkling2",),
    "test_nemotron_h_replicate_mixer.py": ("nemotron_h",),
    "test_nemotronh_auto.py": ("nemotron_h", "nemotronh_auto"),
    "test_nemotron_h_head_groups_gpu.py": ("nemotron_h", "nemotronh_auto"),
}


# Single tests needing a feature their file does not.
_TEST_NEEDS = {"test_cut_model_skips_layers_it_does_not_build": ("dsa_auto",)}


def pytest_report_header(config):
    fit = [f for f in _MODEL_PATCHES if f not in UNFIT]
    return [f"knapsack features fitting this vLLM: {', '.join(fit)}"] + [
        f"knapsack feature {f} does not fit: {e}" for f, e in UNFIT.items()
    ]


def pytest_collection_modifyitems(config, items):
    for item in items:
        needs = _NEEDS.get(item.path.name, ()) + _TEST_NEEDS.get(item.name, ())
        callspec = getattr(item, "callspec", None)
        if callspec is not None and "entry" in callspec.params:
            needs = (callspec.id.split(":")[0],)
        unfit = [f for f in needs if f in UNFIT]
        if unfit:
            item.add_marker(pytest.mark.skip(reason=f"{unfit[0]}: {UNFIT[unfit[0]]}"))


@pytest.fixture
def workspace_init():
    """vLLM's tests/conftest.py fixture: a workspace manager on the GPU."""
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    if torch.accelerator.is_available():
        init_workspace_manager(torch.device(0))
    yield
    reset_workspace_manager()


_WORKLOAD_ENVS = (
    "VLLM_KNAPSACK_SESSIONS",
    "VLLM_KNAPSACK_SESSION_TOKENS",
    "VLLM_KNAPSACK_DECODE_BS",
    "VLLM_KNAPSACK_ISL",
    "VLLM_KNAPSACK_OSL",
    "VLLM_KNAPSACK_SPEC_ACCEPT",
    "VLLM_KNAPSACK_BUDGET_GIB",
    "VLLM_KNAPSACK_KV_OFFLOAD_GIB",
    "VLLM_KNAPSACK_PROBE",
    "VLLM_KNAPSACK_PROBE_RESULT",
)


@pytest.fixture(autouse=True)
def _no_workload_envs(monkeypatch):
    """The planner tests assume the defaults: a shell that exports the workload
    inputs (as a benchmark job does) would change their expected numbers."""
    for name in _WORKLOAD_ENVS:
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture(autouse=True)
def _switches_only_unless_set(monkeypatch):
    """Unset, VLLM_KNAPSACK_PLAN plans by default (0.6.0); the tests written for the
    switches set it empty, and the default-plan tests unset it themselves."""
    import os

    if "VLLM_KNAPSACK_PLAN" not in os.environ:
        monkeypatch.setenv("VLLM_KNAPSACK_PLAN", "")
    yield


@pytest.fixture(autouse=True)
def _unshadow_envs():
    """monkeypatch.setattr(envs, NAME, ...) leaves a real attribute on teardown
    when vLLM served NAME through its module __getattr__; drop such leftovers so
    later tests read the environment again."""
    import vllm.envs as envs

    for name in list(envs.environment_variables):
        envs.__dict__.pop(name, None)
    yield


@pytest.fixture
def dist_init():
    """vLLM's tests/conftest.py fixture: a one-rank distributed environment."""
    import contextlib
    import os
    import tempfile

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


@pytest.fixture
def default_vllm_config():
    """vLLM's tests/conftest.py fixture: a default VllmConfig as the current one."""
    from vllm.config import VllmConfig, set_current_vllm_config

    config = VllmConfig()
    with set_current_vllm_config(config):
        yield config
