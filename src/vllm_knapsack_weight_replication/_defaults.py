# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The default plan: VLLM_KNAPSACK_PLAN=auto when no switch is set (0.6.0).

Installing the package asks for replication, so it plans by default:
- the load follows the server (`_envs._load_default`): decode batch and resident
  sessions = --max-num-seqs, each of min(--max-model-len, 4096) tokens of KV;
- a TP group on one node whose GPUs are all NVLink-connected is not planned;
- a planning error leaves plain TP with a warning instead of stopping the start.
VLLM_KNAPSACK_PLAN=none turns the plugin off; any explicit setting plans as before.
"""

import functools
from typing import Any

from vllm.logger import init_logger

from vllm_knapsack_weight_replication import _envs

logger = init_logger("vllm.knapsack.defaults")


def _nvlink_only() -> bool:
    """The TP group sits on one node and its GPUs are all NVLink-connected."""
    try:
        import torch
        from vllm.distributed.parallel_state import get_tp_group, in_the_same_node_as
        from vllm.platforms import current_platform

        group = get_tp_group()
        if group.world_size == 1:  # TP 1: the planner itself skips it.
            return False
        if not all(in_the_same_node_as(group.cpu_group, source_rank=0)):
            return False
        ids = [None] * group.world_size
        torch.distributed.all_gather_object(
            ids, _physical_id(torch.cuda.current_device()), group=group.cpu_group
        )
        return bool(current_platform.is_fully_connected(ids))
    except Exception as err:  # Unknown topology: let the planner measure it.
        logger.debug("NVLink check failed: %s", err)
        return False


def _physical_id(dev: int) -> int:
    import os

    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible:
        return int(visible.split(",")[dev])
    return dev


def _plan_blocks(original: Any) -> Any:
    @functools.wraps(original)
    def plan_blocks(blocks, vllm_config, *args, **kwargs):
        if not _envs.default_plan():
            return original(blocks, vllm_config, *args, **kwargs)
        if _nvlink_only():
            logger.info(
                "TP replication: the TP GPUs are NVLink-connected; plain TP "
                "(set VLLM_KNAPSACK_PLAN=auto to plan anyway)."
            )
            return None
        try:
            return original(blocks, vllm_config, *args, **kwargs)
        except Exception as err:
            logger.warning(
                "TP replication: the default plan failed (%s); serving plain TP. "
                "Set VLLM_KNAPSACK_PLAN=none to skip the plugin.",
                err,
            )
            return None

    return plan_blocks


def wrap_planner(planner: Any) -> None:
    """Install the guards on the planner module; they act under the default plan."""
    if getattr(planner.plan_blocks, "_knapsack_default", False):
        return
    planner.plan_blocks = _plan_blocks(planner.plan_blocks)
    planner.plan_blocks._knapsack_default = True
