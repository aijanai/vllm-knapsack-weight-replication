# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The pull requests' own tests run here unchanged: the patches are applied first,
so `vllm.triton_utils.tp_synced_autotune` and friends resolve to this package."""

import pytest
import torch

from vllm_knapsack_weight_replication import _envs, autotune_patch, topk_patch
from vllm_knapsack_weight_replication.models import (
    deepseek_v41,
    dsa,
    dsa_auto,
    dsv41_auto,
    glm5next,
    minimax_m3_auto,
    muse_spark,
    nemotron_h,
    qwen3_5,
    qwen4exp,
)

_envs.register()
autotune_patch.apply()
topk_patch.apply()
qwen3_5.apply()
dsa.apply()
dsa_auto.apply()
deepseek_v41.apply()
dsv41_auto.apply()
# minimax_m3_auto carries the MiniMax-M3 pull request and replaces minimax_m3, as the
# plugin does under a plan; after dsa_auto, whose planner modules it updates.
minimax_m3_auto.apply()
glm5next.apply()
muse_spark.apply()
# Qwen4Exp and Nemotron-H patch the same Platform helpers; Nemotron-H's tests
# check them, so its version goes last.
qwen4exp.apply()
nemotron_h.apply()


@pytest.fixture
def workspace_init():
    """vLLM's tests/conftest.py fixture: a workspace manager on the GPU."""
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    if torch.accelerator.is_available():
        init_workspace_manager(torch.device(0))
    yield
    reset_workspace_manager()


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
