# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The default plan: VLLM_KNAPSACK_PLAN=auto when no switch is set (0.6.0).

Installing the package asks for replication, so it plans by default, on the
cautious side of the planner, through four guards on its module:
- the memory budget keeps the KV of max_num_seqs sequences of
  min(max_model_len, DEFAULT_SESSION_TOKENS) tokens, unless
  VLLM_KNAPSACK_SESSIONS or VLLM_KNAPSACK_BUDGET_GIB say otherwise;
- without a probe result, the modeled all-reduce saving counts for
  MODELED_GAIN_SCALE of itself (the model has been optimistic);
- a TP group on one node whose GPUs are all NVLink-connected is not planned;
- a planning error leaves plain TP with a warning instead of stopping the start.
VLLM_KNAPSACK_PLAN=none turns the plugin off; any explicit setting plans as before.
"""

import functools
from typing import Any

from vllm.logger import init_logger

from vllm_knapsack_weight_replication import _envs

logger = init_logger("vllm.knapsack.defaults")

DEFAULT_SESSION_TOKENS = 4096
MODELED_GAIN_SCALE = 0.5

_config: Any = None


class _DefaultEnvs:
    """vllm.envs as the planner sees it under the default plan."""

    def __init__(self, envs: Any) -> None:
        self._envs = envs

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._envs, name)
        if _config is None or not _envs.default_plan() or not _sized_by_default():
            return value
        sc, mc = _config.scheduler_config, _config.model_config
        if name == "VLLM_KNAPSACK_SESSIONS":
            return sc.max_num_seqs
        if name == "VLLM_KNAPSACK_SESSION_TOKENS" and not value:
            return min(mc.max_model_len, DEFAULT_SESSION_TOKENS)
        return value


def _sized_by_default() -> bool:
    return not (
        _envs.get("VLLM_KNAPSACK_SESSIONS") or _envs.get("VLLM_KNAPSACK_BUDGET_GIB")
    )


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
        global _config
        if not _envs.default_plan():
            return original(blocks, vllm_config, *args, **kwargs)
        _config = vllm_config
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


def _block_gain_s(planner: Any) -> Any:
    original = planner.block_gain_s

    @functools.wraps(original)
    def block_gain_s(block, cal):
        gain = original(block, cal)
        if not _envs.default_plan():
            return gain
        measured = cal.kind_gain_s.get(block.kind, cal.layer_gain_s)
        if block.cls:
            measured = cal.kind_gain_s.get(f"{block.kind}@{block.cls}", measured)
        if measured is None:
            gain -= (1 - MODELED_GAIN_SCALE) * cal.ar_s[block.ar_bytes]
        return gain

    return block_gain_s


def wrap_planner(planner: Any) -> None:
    """Install the guards on the planner module; they act under the default plan."""
    if isinstance(planner.envs, _DefaultEnvs):
        return
    planner.envs = _DefaultEnvs(planner.envs)
    planner.plan_blocks = _plan_blocks(planner.plan_blocks)
    planner.block_gain_s = _block_gain_s(planner)
