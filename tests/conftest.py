# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The pull requests' own tests run here unchanged: the patches are applied first,
so `vllm.triton_utils.tp_synced_autotune` and friends resolve to this package."""

import pytest
import torch

from vllm_tp_replication import _envs, autotune_patch, topk_patch
from vllm_tp_replication.models import deepseek_v41, dsa, minimax_m3, qwen3_5

_envs.register()
autotune_patch.apply()
topk_patch.apply()
qwen3_5.apply()
dsa.apply()
deepseek_v41.apply()
minimax_m3.apply()


@pytest.fixture
def workspace_init():
    """vLLM's tests/conftest.py fixture: a workspace manager on the GPU."""
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    if torch.accelerator.is_available():
        init_workspace_manager(torch.device(0))
    yield
    reset_workspace_manager()
