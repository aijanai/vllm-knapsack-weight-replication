# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import logging
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers import tp_replication_planner as P
from vllm.model_executor.layers import tp_replication_probe as Q

GiB = 2**30
MiB = 2**20


def _cal(ar_us: float = 50.0, gbps: float = 100000.0) -> P.Calibration:
    return P.Calibration(ar_s={14336: ar_us * 1e-6}, hbm_bytes_per_s=gbps * 1e9)


def _blocks(n: int, extra: int = 500 * MiB) -> list[P.Block]:
    return [P.Block("dsa_attn", i, extra, 14336) for i in range(n)]


def test_solve_fills_budget_with_whole_blocks():
    chosen, saved, used = P.solve(_blocks(10), _cal(), 2 * GiB)
    # 500 MiB each: four fit in 2 GiB, a fifth would not.
    assert len(chosen) == 4
    assert used == 4 * 500 * MiB <= 2 * GiB
    assert saved == pytest.approx(4 * (50e-6 - 500 * MiB / 1e14))


def test_solve_skips_blocks_that_cost_more_than_they_save():
    # 500 MiB read at 1 GB/s is ~0.5 s, more than a 50 us all-reduce.
    chosen, saved, used = P.solve(_blocks(4), _cal(ar_us=50, gbps=1), 100 * GiB)
    assert chosen == frozenset() and saved == 0 and used == 0


def test_solve_prefers_the_better_gain_per_byte():
    blocks = [
        P.Block("a", 0, 1 * GiB, 1),
        P.Block("b", 0, 1 * GiB, 2),
        P.Block("b", 1, 1 * GiB, 2),
    ]
    cal = P.Calibration(ar_s={1: 10e-3, 2: 30e-3}, hbm_bytes_per_s=1e15)
    chosen, _, _ = P.solve(blocks, cal, 2 * GiB)
    assert chosen == {("b", 0), ("b", 1)}


def test_solve_is_deterministic():
    blocks = _blocks(30, extra=300 * MiB)
    first = P.solve(blocks, _cal(), 5 * GiB)
    assert all(
        P.solve(list(reversed(blocks)), _cal(), 5 * GiB) == first for _ in range(3)
    )


def test_merge_keeps_slowest_allreduce_and_lowest_bandwidth():
    merged = P.merge_calibrations(
        [
            P.Calibration({8: 1e-5, 16: 3e-5}, 2e12),
            P.Calibration({8: 2e-5, 16: 1e-5}, 1e12),
        ]
    )
    assert merged.ar_s == {8: 2e-5, 16: 3e-5}
    assert merged.hbm_bytes_per_s == 1e12


def test_parse_spec_and_ranges():
    assert P.parse_spec("dsa_attn:0-3,7; kda:1") == {
        "dsa_attn": {0, 1, 2, 3, 7},
        "kda": {1},
    }
    assert P._ranges([0, 1, 2, 3, 7, 9, 10]) == "0-3,7,9-10"
    assert P._ranges([]) == "none"


@pytest.fixture
def plan_env(monkeypatch):
    monkeypatch.setattr(P, "_plan", {})
    monkeypatch.setattr(P, "_budget_used", 0)

    def set_plan(value: str):
        monkeypatch.setenv("VLLM_KNAPSACK_PLAN", value)

    return set_plan


def test_should_replicate_modes(plan_env):
    plan_env("")
    assert P.should_replicate("dsa_attn", 3, legacy=True)
    assert not P.should_replicate("dsa_attn", 3, legacy=False)
    plan_env("dsa_attn:2-4")
    assert P.should_replicate("dsa_attn", 3, legacy=False)
    assert not P.should_replicate("dsa_attn", 5, legacy=True)
    assert not P.should_replicate("kda", 3, legacy=True)


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)


@requires_cuda
def test_calibrate_and_agree_single_rank(dist_init):
    cal = P.calibrate([4096, 1 << 20], iters=10)
    assert set(cal.ar_s) == {4096, 1 << 20}
    assert all(t > 0 for t in cal.ar_s.values())
    assert cal.hbm_bytes_per_s > 1e10
    agreed = P.agree(cal)
    assert agreed.ar_s == cal.ar_s
    assert agreed.hbm_bytes_per_s == cal.hbm_bytes_per_s


@requires_cuda
def test_plan_blocks_auto_single_rank_is_a_noop(dist_init, plan_env, monkeypatch):
    plan_env("auto")
    P.plan_blocks(_blocks(4), None, 612 * 4)
    # TP=1 has nothing to drop.
    assert not P.should_replicate("dsa_attn", 0, legacy=True)


@requires_cuda
def test_memory_budget_from_sessions(monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_SESSIONS", "8")
    monkeypatch.setenv("VLLM_KNAPSACK_SESSION_TOKENS", "131072")
    # No tensor of this fake checkpoint is whole in plain TP.
    monkeypatch.setattr(
        P, "checkpoint_bytes", lambda mc, keep_name=None: 0 if keep_name else 400 * GiB
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=0.9),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4, pipeline_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=262144),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
    )
    total = torch.cuda.get_device_properties(0).total_memory
    budget = P.memory_budget(vllm_config, kv_bytes_per_token=612 * 78)
    kv = 8 * 131072 * 612 * 78
    act = (P.ACT_FIXED_GIB + P.ACT_PER_KTOK_GIB * 8) * GiB
    margin = max(P.WEIGHT_MARGIN_MIN_GIB * GiB, P.WEIGHT_MARGIN_FRAC * 100 * GiB)
    assert budget == max(int(total * 0.9 - 100 * GiB - margin - kv - act), 0)
    monkeypatch.setenv("VLLM_KNAPSACK_SESSIONS", "0")
    monkeypatch.setenv("VLLM_KNAPSACK_BUDGET_GIB", "3")
    assert P.memory_budget(vllm_config, 612 * 78) == 3 * GiB


def test_memory_budget_arithmetic(monkeypatch):
    """Same as above without a GPU: fixed device size, budget can go positive."""
    monkeypatch.setattr(P, "non_torch_bytes", lambda dev: 0)  # a real GPU has some
    monkeypatch.setenv("VLLM_KNAPSACK_SESSIONS", "2")
    monkeypatch.setenv("VLLM_KNAPSACK_SESSION_TOKENS", "0")
    monkeypatch.setattr(
        P, "checkpoint_bytes", lambda mc, keep_name=None: 0 if keep_name else 80 * GiB
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(total_memory=100 * GiB),
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=1.0),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=1 << 20),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
    )
    # 100 - 40 weights - 1 GiB margin (at least 1 GiB, 2% of 40 is less)
    # - 2 x 1Mi x 1 KiB = 2 GiB KV - (1.08 + 0.415) activations - the non-torch
    # reserve (nothing measurable without a GPU).
    budget = P.memory_budget(vllm_config, kv_bytes_per_token=1024)
    assert budget == int((100 - 40 - 1 - 2 - 1.495 - P.NON_TORCH_GROWTH_GIB) * GiB)
    # Probe-measured weights and reserve replace the estimates; the margin stays
    # (the probe extrapolates the layers it did not build).
    budget = P.memory_budget(
        vllm_config, 1024, act_bytes=1 * GiB, weight_bytes=30 * GiB
    )
    assert budget == int((100 - 30 - 1 - 2 - 1) * GiB)
    # --kv-cache-memory-bytes fixes the KV instead of the sessions.
    vllm_config.cache_config.kv_cache_memory_bytes = 20 * GiB
    budget = P.memory_budget(
        vllm_config, 1024, act_bytes=1 * GiB, weight_bytes=30 * GiB
    )
    assert budget == int((100 - 30 - 1 - 20 - 1) * GiB)


def test_parse_spec_wildcard_and_none(plan_env):
    plan_env(Q.REPLICATE_ALL)
    assert P.should_replicate("dsa_attn", 7, legacy=False)
    assert P.should_replicate("kda", 0, legacy=False)
    P._plan.clear()
    plan_env(Q.REPLICATE_NONE)
    assert not P.should_replicate("dsa_attn", 7, legacy=True)


def test_measured_gain_replaces_the_model():
    cal = _cal(ar_us=1.0)  # the model alone would see no gain
    cal.layer_gain_s = 20e-6
    chosen, saved, _ = P.solve(_blocks(3), cal, 10 * GiB)
    assert len(chosen) == 3 and saved == pytest.approx(60e-6)
    cal.layer_gain_s = -1e-6
    assert P.solve(_blocks(3), cal, 10 * GiB)[0] == frozenset()


def test_merge_probe_fields():
    a = P.Calibration({8: 1e-5}, 1e12, act_peak_bytes=3 * GiB, layer_gain_s=2e-5)
    b = P.Calibration({8: 1e-5}, 1e12)  # a rank whose node only ran headless
    c = P.Calibration({8: 1e-5}, 1e12, act_peak_bytes=4 * GiB, layer_gain_s=1e-5)
    m = P.merge_calibrations([a, b, c])
    assert m.act_peak_bytes == 4 * GiB and m.layer_gain_s == 1e-5
    assert P.merge_calibrations([b]).act_peak_bytes is None


def _vllm_config(**over):
    fields = dict(
        model_config=SimpleNamespace(
            model="m", hf_config=SimpleNamespace(num_hidden_layers=10)
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=64),
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
    )
    fields.update(over)
    return SimpleNamespace(**fields)


def test_apply_probe_result(tmp_path, monkeypatch):
    vc = _vllm_config()
    path = tmp_path / "probe.json"
    path.write_text(
        __import__("json").dumps(
            dict(
                fields=Q.config_fields(vc),
                layers=4,
                decode_bs=8,
                ctx=4096,
                reserve_bytes={"tp": 5 * GiB, "rep": 6 * GiB},
                layer_bytes=[1 * GiB, 1 * GiB, 3 * GiB, 3 * GiB],
                other_weight_bytes=2 * GiB,
                step_s={"tp": [1.0e-3, 1.01e-3, 0.99e-3], "rep": [0.8e-3] * 3},
            )
        )
    )
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE_RESULT", str(path))
    cal = _cal()
    P.apply_probe(cal, vc)
    assert cal.act_peak_bytes == 6 * GiB
    # 2 + 1 + 1 + 3 x 8 (layers 2..9 take the last probe layer's size).
    assert cal.tp_weight_bytes == 28 * GiB
    assert cal.layer_gain_s == pytest.approx(0.05e-3)
    # A result taken with another setup is ignored.
    other = _vllm_config(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4, pipeline_parallel_size=1
        )
    )
    cal = _cal()
    P.apply_probe(cal, other)
    assert cal.act_peak_bytes is None and cal.layer_gain_s is None


def test_probe_bench_args_keep_engine_options_only():
    serve = [
        "zai/GLM", "--tensor-parallel-size", "2", "--nnodes", "2",
        "--master-addr", "10.0.0.1", "--enable-prefix-caching", "--port", "8000",
        "--attention-config", '{"x": 1}', "--compilation-config.mode=3",
        "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}',
    ]  # fmt: skip
    assert Q.bench_args(serve) == [
        "--model", "zai/GLM", "--tensor-parallel-size", "2",
        "--attention-config", '{"x": 1}', "--compilation-config.mode=3",
    ]  # fmt: skip
    assert Q.spec_shape(serve) == (3, True)
    dflash = [
        "m",
        "--speculative-config",
        '{"method": "dflash", "num_speculative_tokens": 7}',
    ]
    assert Q.spec_shape(dflash) == (7, False)
    assert Q.spec_shape(["m"]) == (0, False)


def test_probe_gains_count_accepted_draft_tokens(monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_ISL", "8192")
    monkeypatch.setenv("VLLM_KNAPSACK_OSL", "10")
    monkeypatch.setenv("VLLM_KNAPSACK_SPEC_ACCEPT", "1.5")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(verify_tokens=4), _vllm_config())
    # 10 tokens in 10 / 2.5 = 4 verify steps.
    assert cal.layer_gain_s == pytest.approx(2 * 0.03 + 4 * 50e-6)


def test_check_after_profile_warns(monkeypatch, caplog):
    monkeypatch.setattr(
        P,
        "_assumed",
        dict(act_bytes=2 * GiB, kv_bytes=10 * GiB, sessions=4, tokens=1000),
    )
    warnings = []
    monkeypatch.setattr(P.logger, "warning", lambda *a: warnings.append(a[0]))
    P.check_after_profile(2 * GiB, 11 * GiB)
    assert warnings == []
    P.check_after_profile(3 * GiB, 9 * GiB)
    assert len(warnings) == 2


def test_probe_gain_inside_noise_is_zero():
    assert P.probe_layer_gain_s([1.0, 1.2, 0.9], [0.95, 1.0, 0.97], 4) == 0.0
    assert P.probe_layer_gain_s([1.0, 1.01], [0.8, 0.81], 4) == pytest.approx(0.05)
    # Replication slower beyond the noise: negative gain, never chosen.
    assert P.probe_layer_gain_s([0.8, 0.81], [1.0, 1.01], 4) < 0


def test_probe_cost_is_never_zeroed_as_noise():
    # GLM-5.3 NVFP4, MTP 4, bs16 on GB300: rep 0.5 ms slower per decode step on 8
    # layers, inside 3 sigmas of one round; zeroed, the plan lost 1.5% served.
    tpdet_nsq = [7.318, 6.992, 7.321, 7.117, 7.228, 7.084, 6.978, 6.949, 7.052, 7.172]
    rep = [7.623, 7.495, 7.849, 7.443, 7.61, 7.474, 7.788, 7.729, 7.582, 7.478]
    g = P.probe_layer_gain_s([t * 1e-3 for t in tpdet_nsq], [t * 1e-3 for t in rep], 8)
    assert g == pytest.approx(-(7.5961 - 7.1007) * 1e-3 / 8, rel=0.01)
    # A gain needs 3 standard errors of the medians, not 3 sigmas of a round.
    assert P.probe_layer_gain_s(rep, tpdet_nsq, 8) > 0


def test_probe_gain_ignores_one_outlier_round():
    # GB300 probe: one 164.9 ms tpdet chunk among ~117 ms vetoed a 32 ms gain.
    tpdet = [0.1172, 0.1175, 0.1169, 0.1649, 0.1173, 0.1171]
    rep = [0.0846, 0.0849, 0.0845, 0.0848, 0.0847, 0.0846]
    assert P.probe_layer_gain_s(tpdet, rep, 8) == pytest.approx(0.0326 / 8, rel=0.02)


def test_probe_arg_parsing():
    args = ["m", "--nnodes", "2", "--master-addr=10.0.0.1", "--node-rank", "1"]
    assert Q._arg(args, "--nnodes") == "2"
    assert Q._arg(args, "--master-addr") == "10.0.0.1"
    assert Q._arg(args, "--port", "x") == "x"
    kv = ["m", "--kv-cache-memory-bytes", "20G", "--seed", "0"]
    assert Q._without(kv, "--kv-cache-memory-bytes") == ["m", "--seed", "0"]
    assert Q._without(
        ["m", "--kv-cache-memory-bytes=1"], "--kv-cache-memory-bytes"
    ) == ["m"]
    with pytest.raises(SystemExit):
        Q.main(["--", *args])


def test_layer_overrides_cut_per_layer_lists(tmp_path):
    cfg = dict(
        num_hidden_layers=6,
        indexer_types=["full", "shared"] * 3,
        hidden_size=64,
        layer_types=["a"] * 5,  # not per layer: left alone
    )
    (tmp_path / "config.json").write_text(__import__("json").dumps(cfg))
    o = Q.layer_overrides([str(tmp_path), "--served-model-name", "glm"], 4)
    assert o == {"num_hidden_layers": 4, "indexer_types": ["full", "shared"] * 2}


def test_checkpoint_bytes_skips_mtp_layers(tmp_path):
    from safetensors.torch import save_file

    save_file(
        {
            "model.layers.0.w": torch.zeros(4, dtype=torch.bfloat16),
            "model.layers.1.w": torch.zeros(8, dtype=torch.bfloat16),
            "model.layers.2.w": torch.zeros(100, dtype=torch.bfloat16),  # MTP
            "model.embed_tokens.weight": torch.zeros(16, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    mc = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=SimpleNamespace(num_hidden_layers=2),
    )
    vc = SimpleNamespace(model_config=mc, speculative_config=None)
    assert P.checkpoint_bytes(vc) == 2 * (4 + 8 + 16)
    vc.speculative_config = object()
    assert P.checkpoint_bytes(vc) == 2 * (4 + 8 + 100 + 16)


def test_fixed_cost_vetoes_small_plans():
    cal = _cal()
    cal.layer_gain_s = 10e-6
    cal.fixed_cost_s = 35e-6
    # Three layers save 30 us < 35 us fixed: nothing.
    assert P.solve_with_fixed_cost(_blocks(3), cal, 10 * GiB)[0] == frozenset()
    chosen, saved, _ = P.solve_with_fixed_cost(_blocks(5), cal, 10 * GiB)
    assert len(chosen) == 5 and saved == pytest.approx(15e-6)


def _probe_result(**over):
    r = dict(
        layers=4,
        mbt=4096,
        step_s={"tp": [1.00e-3] * 3, "tpdet": [1.10e-3] * 3, "rep": [0.90e-3] * 3},
        prefill_s={"tp": [0.50] * 3, "tpdet": [0.52] * 3, "rep": [0.40] * 3},
    )
    r.update(over)
    return r


def test_probe_gains_per_decode_step(monkeypatch):
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config())
    # Per layer (tpdet - rep) / 4 = 50 us; fixed tpdet - tp = 100 us.
    assert cal.layer_gain_s == pytest.approx(50e-6)
    assert cal.fixed_cost_s == pytest.approx(100e-6)


def test_probe_prefill_counts_the_running_requests_prompts(monkeypatch):
    # GLM-5.3 NVFP4 2k/256 on GB300: at 64 running requests the 56-layer plan
    # served +5-7%, at 1-4 -2% per user; 0.25 own chunks alone said "none".
    monkeypatch.setenv("VLLM_KNAPSACK_ISL", "2048")
    monkeypatch.setenv("VLLM_KNAPSACK_OSL", "256")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    step = {"tp": [6.461e-3] * 3, "tpdet": [6.461e-3] * 3, "rep": [6.795e-3] * 3}
    pf = {"tp": [0.123456] * 3, "tpdet": [0.123456] * 3, "rep": [0.082346] * 3}
    g_dec, g_pf = (6.461e-3 - 6.795e-3) / 8, (0.123456 - 0.082346) / 8
    # The planned DECODE_BS counts, not the batch the cached probe ran at (0.5.9
    # took the probe's 64 and planned 1-56 at DECODE_BS=1 too).
    for running, chunks in ((64, 16), (1, 0.25)):
        monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", str(running))
        r = _probe_result(layers=8, mbt=8192, decode_bs=64, step_s=step, prefill_s=pf)
        cal = _cal()
        P._apply_probe_gains(cal, r, _vllm_config())
        assert cal.layer_gain_s == pytest.approx(chunks * g_pf + 256 * g_dec)
        assert (cal.layer_gain_s > 0) == (running == 64)


def test_probe_gains_per_request(monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_ISL", "8192")
    monkeypatch.setenv("VLLM_KNAPSACK_OSL", "10")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config())
    # 2 chunks x (0.52 - 0.40) / 4 + 10 steps x 50 us; fixed 2 x 20 ms + 10 x 100 us.
    assert cal.layer_gain_s == pytest.approx(2 * 0.03 + 10 * 50e-6)
    assert cal.fixed_cost_s == pytest.approx(2 * 0.02 + 10 * 100e-6)


def test_probe_no_fixed_cost_when_canonical_is_forced(monkeypatch):
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "1")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config())
    assert cal.fixed_cost_s == 0.0 and cal.layer_gain_s == pytest.approx(50e-6)


def test_probe_gains_price_shardq_loss(monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_ISL", "8192")
    monkeypatch.setenv("VLLM_KNAPSACK_OSL", "10")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result()
    r["step_s"]["tpdet_noshardq"] = [1.10e-3] * 3
    r["prefill_s"]["tpdet_noshardq"] = [0.60] * 3
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    # Prefill: per layer (0.60 - 0.40) / 4; fixed canonical 0.02 + ShardQ 0.08.
    assert cal.layer_gain_s == pytest.approx(2 * 0.05 + 10 * 50e-6)
    assert cal.fixed_cost_s == pytest.approx(2 * 0.10 + 10 * 100e-6)


def test_without_shardq_merges_attention_config():
    out = Q.without_shardq(["m", "--attention-config", '{"backend": "X"}'])
    assert out[-2] == "--attention-config"
    assert json.loads(out[-1]) == {"backend": "X", "sparse_mla_shard_q": False}
    assert Q.without_shardq(["m"])[-1] == '{"sparse_mla_shard_q": false}'
    assert Q.without_shardq(["m", "--attention-config.backend=X"])[-1] == (
        "--attention-config.sparse_mla_shard_q=false"
    )


def test_cut_model_skips_layers_it_does_not_build(tmp_path):
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader.weight_utils import (
        filter_safetensors_files_by_weight_name,
    )

    dsa = pytest.importorskip("vllm.models.deepseek_v32.nvidia.model")
    if not hasattr(dsa, "_beyond_built_layers"):
        pytest.skip("the DSA replication PR is not on this branch")
    _beyond_built_layers = dsa._beyond_built_layers

    config = SimpleNamespace(num_hidden_layers=2)
    unused = lambda name: _beyond_built_layers(config, name)  # noqa: E731
    assert not unused("model.layers.1.mlp.w")
    assert unused("model.layers.2.mlp.w") and unused("layers.78.eh_proj.weight")
    assert not unused("model.embed_tokens.weight") and not unused("lm_head.weight")

    a, b = str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors")
    save_file(
        {"model.layers.0.w": torch.zeros(1), "model.layers.5.w": torch.ones(1)}, a
    )
    save_file(
        {"model.layers.3.w": torch.zeros(1), "model.layers.4.w": torch.ones(1)}, b
    )
    # Whole shards only: load_weights drops the rest (layer 5 in shard a).
    assert filter_safetensors_files_by_weight_name([a, b], unused) == [a]


def test_draft_memory_of_mtp_layers():
    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=None),
        model_config=SimpleNamespace(
            model="m", hf_config=SimpleNamespace(num_nextn_predict_layers=1)
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    # One MTP layer holds one target layer's KV; its weights are already in
    # the checkpoint estimate.
    assert P.draft_memory(cfg, 700, with_mtp_weights=False) == (0.0, 700)
    assert P.draft_memory(SimpleNamespace(), 700, False) == (0.0, 0)


def test_probe_compares_with_plain_tp_without_shardq_when_it_loses(monkeypatch):
    monkeypatch.setenv("VLLM_KNAPSACK_ISL", "8192")
    monkeypatch.setenv("VLLM_KNAPSACK_OSL", "0")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result()
    # Cross-node pair: ShardQ costs 20 ms of a 117 ms chunk.
    r["prefill_s"] = {
        "tp": [0.117] * 3,
        "tp_noshardq": [0.097] * 3,
        "tpdet": [0.118] * 3,
        "tpdet_noshardq": [0.098] * 3,
        "rep": [0.090] * 3,
    }
    r["step_s"]["tp_noshardq"] = r["step_s"]["tp"]
    r["step_s"]["tpdet_noshardq"] = r["step_s"]["tpdet"]
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    # 2 chunks: per layer (0.098 - 0.090) / 4; fixed 0.098 - 0.097, not < 0.
    assert cal.layer_gain_s == pytest.approx(2 * 0.002)
    assert cal.fixed_cost_s == pytest.approx(2 * 0.001)


# Per-layer KV and state blocks (head-group split): MiniMax-like GQA layer at
# TP=4, 8 kv heads x 128 x bf16 x (k, v) = 1 KiB/token per rank, x4 replicated.
KV_EXTRA = 3 * 1024


def _kv_blocks(n: int, kind: str = "attn") -> list[P.Block]:
    return [
        P.Block(kind, i, 10 * MiB, 14336, kv_bytes_per_token=KV_EXTRA) for i in range(n)
    ]


def _load(monkeypatch, isl: int, osl: int, bs: int = 1):
    monkeypatch.setenv("VLLM_KNAPSACK_ISL", str(isl))
    monkeypatch.setenv("VLLM_KNAPSACK_OSL", str(osl))
    monkeypatch.setenv("VLLM_KNAPSACK_DECODE_BS", str(bs))
    cal = _cal(ar_us=50.0, gbps=1800.0)
    cal.kv_hold_tokens = 2 * (isl + osl)  # 2 sessions
    cal.state_seqs = 64
    return cal


def test_kv_blocks_fill_at_short_context(monkeypatch):
    cal = _load(monkeypatch, 2048, 256)
    chosen, saved, used = P.solve(_kv_blocks(8), cal, 10 * GiB)
    assert len(chosen) == 8
    # Memory: weights + 2 sessions x 2304 tokens of replicated KV.
    assert used == 8 * (10 * MiB + 2 * 2304 * KV_EXTRA)
    # Gain: 50 us AR - weight read - (2048 + 128) tokens x 3 KiB of KV read.
    read = (10 * MiB + 2176 * KV_EXTRA) / 1.8e12
    assert saved == pytest.approx(8 * (50e-6 - read))


def test_kv_blocks_empty_at_long_context(monkeypatch):
    cal = _load(monkeypatch, 200_000, 256)
    # ~615 MB more KV read per step (~340 us) beats a 50 us all-reduce.
    assert P.solve(_kv_blocks(8), cal, 100 * GiB)[0] == frozenset()
    # Measured gains pay the KV read beyond the probe's context.
    cal.layer_gain_s, cal.probe_kv_tokens, cal.probe_seqs = 20e-6, 2048, 1
    assert P.solve(_kv_blocks(8), cal, 100 * GiB)[0] == frozenset()
    cal = _load(monkeypatch, 2048, 0)
    cal.layer_gain_s, cal.probe_kv_tokens, cal.probe_seqs = 20e-6, 2048, 1
    chosen, saved, _ = P.solve(_kv_blocks(8), cal, 100 * GiB)
    assert len(chosen) == 8 and saved == pytest.approx(8 * 20e-6)


def test_kv_memory_limits_the_plan(monkeypatch):
    cal = _load(monkeypatch, 2048, 256)
    cal.kv_hold_tokens = 1 << 20  # long sessions: 3 GiB of KV per layer
    chosen, _, used = P.solve(_kv_blocks(8), cal, 10 * GiB)
    assert len(chosen) == 3 and used <= 10 * GiB


def test_state_blocks_are_cheap(monkeypatch):
    cal = _load(monkeypatch, 200_000, 256)
    # Mamba2 layer: 1 MiB of state per sequence per rank, x4 replicated.
    mamba = [
        P.Block("mamba", i, 10 * MiB, 14336, state_bytes=3 * MiB) for i in range(4)
    ]
    chosen, _, used = P.solve(mamba + _kv_blocks(4), cal, 10 * GiB)
    assert chosen == {("mamba", i) for i in range(4)}
    assert used == 4 * (10 * MiB + 64 * 3 * MiB)


def test_old_blocks_ignore_the_load(monkeypatch):
    plain = P.solve(_blocks(10), _cal(), 2 * GiB)
    cal = _load(monkeypatch, 200_000, 256, bs=32)
    cal.ar_s, cal.hbm_bytes_per_s = _cal().ar_s, _cal().hbm_bytes_per_s
    cal.decode_steps = 100.0
    assert P.solve(_blocks(10), cal, 2 * GiB) == plain
    b = _blocks(1)[0]
    assert P.block_bytes(b, cal) == b.extra_bytes
    assert P.block_gain_s(b, cal) == pytest.approx(50e-6 - 500 * MiB / 1e14)


def test_kv_read_counts_per_request(monkeypatch):
    cal = _load(monkeypatch, 2048, 256)
    cal.layer_gain_s, cal.decode_steps = 1e-3, 256.0
    b = _kv_blocks(1)[0]
    # Probe at ctx 0: the whole read, on each of the 256 decode steps.
    assert P.block_gain_s(b, cal) == pytest.approx(
        1e-3 - 256 * 2176 * KV_EXTRA / 1.8e12
    )


def test_probe_gains_per_kind(monkeypatch):
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result(decode_bs=4, ctx=2048)
    r["step_s"]["rep:attn"] = [1.00e-3] * 3  # 2 attn layers, 50 us each
    r["step_s"]["rep:mamba"] = [1.08e-3] * 3  # 2 mamba layers, 10 us each
    blocks = [P.Block("attn" if i % 2 else "mamba", i, 1, 14336) for i in range(10)]
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config(), blocks)
    assert cal.kind_gain_s == pytest.approx({"attn": 50e-6, "mamba": 10e-6})
    assert cal.layer_gain_s == pytest.approx(50e-6)  # "rep", for other kinds
    assert cal.probe_kv_tokens == 4 * 2048 and cal.decode_steps == 1
    assert P.block_gain_s(P.Block("mamba", 0, 1, 14336), cal) == pytest.approx(10e-6)
    assert P.block_gain_s(P.Block("x", 0, 1, 14336), cal) == pytest.approx(50e-6)
    # Old results (no "rep:<kind>") keep one gain for every kind.
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config(), blocks)
    assert cal.kind_gain_s == {}


def test_merge_kind_gains():
    a = P.Calibration({8: 1e-5}, 1e12, kind_gain_s={"attn": 2e-5, "m": 1e-5})
    b = P.Calibration({8: 1e-5}, 1e12, kind_gain_s={"attn": 1e-5})
    c = P.Calibration({8: 1e-5}, 1e12)
    assert P.merge_calibrations([a, b, c]).kind_gain_s == {"attn": 1e-5, "m": 1e-5}


def test_probe_variants_per_kind():
    assert Q.timing_variants(()) == Q.timing_variants(("attn",))
    v = Q.timing_variants(("attn", "mamba"))
    assert v[-2:] == ("rep:attn", "rep:mamba")
    env = Q._variant_env("rep:mamba", 8)
    assert env["VLLM_KNAPSACK_PLAN"] == "mamba:0-7"
    assert Q._variant_env("rep", 8)["VLLM_KNAPSACK_PLAN"] == "*:0-7"
    assert Q._variant_env("tpdet", 8)["VLLM_KNAPSACK_PLAN"] == "none"


def test_layer_overrides_cut_pattern_strings(tmp_path):
    cfg = dict(
        num_hidden_layers=6, hybrid_override_pattern="M-M*-M", model_type="abcdef"
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    o = Q.layer_overrides([str(tmp_path)], 4)
    assert o["num_hidden_layers"] == 4 and len(o) == 2
    # Applied as vLLM applies hf_overrides (config.update), the pattern reads back.
    from transformers import NemotronHConfig

    c = NemotronHConfig(hybrid_override_pattern="M-M*-M")
    c.update(o)
    assert c.hybrid_override_pattern == "M-M*"


def test_kv_group_padding_matches_vllm():
    # GDN 36 vs attention 60: groups of 36, attention padded to 72 (~17%).
    assert P.kv_group_padding_layers({"gdn": 36, "attn": 60}) == {"gdn": 0, "attn": 12}
    # max < 1.5 x min: groups of the max, the smaller bucket padded.
    assert P.kv_group_padding_layers({"gdn": 36, "attn": 48}) == {"gdn": 12, "attn": 0}
    assert P.kv_group_padding_layers({"attn": 61}) == {"attn": 0}
    g = P.KVGrouping({"gdn": 36, "attn": 36}, kv_bytes_per_token={"attn": 1024})
    cal = P.Calibration(kv_hold_tokens=1000)
    assert P.kv_group_padding_bytes(g, cal, {"attn": 24}) == 12 * 1024 * 1000


def test_solve_avoids_padded_kv_groups():
    # GDN 36 + attention 36; each replicated attention layer splits into 2 (+1).
    grouping = P.KVGrouping(
        {"gdn": 36, "attn": 36}, kv_bytes_per_token={"attn": GiB // 2}
    )
    cal = _cal()
    cal.layer_gain_s, cal.kv_hold_tokens = 10e-6, 1
    blocks = [
        P.Block("attn", i, GiB, 14336, kv_bucket="attn", kv_layers_added=1)
        for i in range(36)
    ]
    budget = int(24.5 * GiB)
    # Blind to grouping: 24 layers -> attention 60, padded by 12 x 0.5 GiB.
    assert len(P.solve(blocks, cal, budget)[0]) == 24
    # 18..24 replicated pad attention past the budget; at 17 (53 < 1.5 x 36)
    # groups take 53 layers and only the empty GDN bucket pads.
    chosen, saved, used = P.solve(blocks, cal, budget, grouping=grouping)
    assert len(chosen) == 17 and used == 17 * GiB
    assert saved == pytest.approx(17 * 10e-6)


def test_solve_when_the_padding_exceeds_the_capacity():
    # Nemotron-H-like: few attention layers set the group size, so each one
    # replicated pads the large Mamba2 bucket; padding past the whole capacity
    # must leave the plan to the neighbours, not fail the re-solve.
    grouping = P.KVGrouping({"attn": 8, "mamba": 40}, state_bytes={"mamba": GiB})
    cal = _cal()
    cal.layer_gain_s, cal.state_seqs = 10e-6, 1
    blocks = [
        P.Block("attn", i, 1 << 20, 14336, kv_bucket="attn", kv_layers_added=1)
        for i in range(8)
    ]
    # r = 2 (groups of 10) pads nothing; r = 8 would pad 8 GiB of Mamba2.
    chosen, _, used = P.solve(blocks, cal, 2 * GiB, grouping=grouping)
    assert len(chosen) == 2 and used == 2 << 20


def test_head_group_split_shapes():
    from vllm.model_executor.layers.tp_replication import HeadGroupSplit

    for q, kv, tp, (g, qg, kvg, mult) in [
        (64, 8, 4, (4, 16, 2, 4.0)),
        (48, 4, 8, (4, 12, 1, 4.0)),
        (32, 2, 4, (2, 16, 1, 2.0)),
        (32, 8, 8, (8, 4, 1, 8.0)),
    ]:
        s = HeadGroupSplit(q, kv, tp)
        assert (s.groups, s.q_heads, s.kv_heads, s.kv_mult) == (g, qg, kvg, mult)
        if tp <= kv:  # a group is exactly a TP rank's heads
            assert (s.q_heads, s.kv_heads) == (q // tp, kv // tp)
        hd, vd = 128, 64
        width = q * hd + kv * hd + kv * vd
        seen = torch.zeros(width, dtype=torch.long)
        for i in range(g):
            for sl in s.qkv_slices(i, hd, vd):
                seen[sl] += 1
            qs, ks, _ = s.qkv_slices(i, hd, vd)
            assert qs.stop - qs.start == qg * hd and ks.stop - ks.start == kvg * hd
        assert bool((seen == 1).all())  # every column in exactly one group
    with pytest.raises(ValueError):
        HeadGroupSplit(48, 6, 4)  # 6 kv heads do not split into 4 groups


def test_group_prefixes_keep_the_layer_index():
    from vllm.model_executor.layers.tp_replication import group_prefixes
    from vllm.model_executor.models.utils import extract_layer_index

    names = group_prefixes("model.layers.7.self_attn.attn", 3)
    assert names[2] == "model.layers.7.self_attn.attn.g2"
    assert all(extract_layer_index(n) == 7 for n in names)


def test_shard_major_permutation_roundtrip():
    from vllm.model_executor.layers.tp_replication import (
        inverse_permutation,
        shard_major_permutation,
    )

    sections = [8, 8, 4, 4, 2]  # Mamba2 in_proj: z, x, B, C, dt
    perm = shard_major_permutation(sections, 2)
    w = torch.arange(26)
    assert w[perm][:13].tolist() == [
        0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 20, 21, 24,
    ]  # fmt: skip
    assert torch.equal(w[perm][inverse_permutation(perm)], w)
    weight = torch.randn(26, 5)
    assert torch.equal(weight[perm][inverse_permutation(perm)], weight)
    with pytest.raises(ValueError):
        shard_major_permutation([8, 3], 2)


def test_probe_gains_per_replicated_block_3_to_1(monkeypatch):
    # GLM-5.x-Next pattern KDA, KDA, KDA, MLA: 8 probe layers, 6 KDA + 2 MLA.
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result(layers=8, replicated={"kda": 6, "mla": 2})
    r["step_s"]["rep"] = [0.90e-3] * 3  # 200 us over 8 blocks
    r["step_s"]["rep:mla"] = [1.00e-3] * 3  # 100 us over the 2 MLA blocks
    r["step_s"]["rep:kda"] = [0.99e-3] * 3  # 110 us over the 6 KDA blocks
    # Only the MLA blocks are offered to this plan_blocks call.
    blocks = [P.Block("mla", i, 1, 14336) for i in range(3, 80, 4)]
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config(), blocks)
    assert cal.layer_gain_s == pytest.approx(200e-6 / 8)
    assert cal.kind_gain_s == pytest.approx({"mla": 50e-6, "kda": 110e-6 / 6})
    # Old results without counts: per probe layer (rep) and per offered block.
    del r["replicated"]
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config(), blocks)
    assert cal.layer_gain_s == pytest.approx(200e-6 / 8)
    assert cal.kind_gain_s["mla"] == pytest.approx(50e-6)


def test_should_replicate_counts_built_blocks(plan_env, monkeypatch):
    monkeypatch.setattr(P, "_replicated", set())
    plan_env("*:0-7")
    for _ in range(2):  # asked twice, counted once
        for i in range(8):
            P.should_replicate("mla" if i % 4 == 3 else "kda", i, legacy=False)
    P.should_replicate("mla", 9, legacy=True)  # past the probe layers
    assert P.replicated_counts() == {"kda": 6, "mla": 2}
    ranks = [{"replicated": {"kda": 6, "mla": 2}}, {"replicated": {"kda": 5}}, {}]
    assert Q.replicated_per_kind(ranks) == {"kda": 6, "mla": 2}


def test_sparse_kv_read_is_capped_by_the_topk_window(monkeypatch):
    # MiniMax-like sparse layer: decode reads at most the top-k window of KV.
    cal = _load(monkeypatch, 200_000, 256)
    capped = P.Block("attn", 0, 0, 14336, kv_bytes_per_token=KV_EXTRA,
                     kv_read_tokens_cap=2048)  # fmt: skip
    full = P.Block("attn", 1, 0, 14336, kv_bytes_per_token=KV_EXTRA)
    assert P.extra_read_bytes(capped, cal, False) == 2048 * KV_EXTRA
    assert P.extra_read_bytes(full, cal, False) == (200_000 + 128) * KV_EXTRA
    # The cap holds the memory term: the whole context stays resident.
    assert P.block_bytes(capped, cal) == P.block_bytes(full, cal)
    # Measured gains already paid the probe's (capped) reads.
    cal.probe_kv_tokens, cal.probe_seqs = 4096, 1
    assert P.extra_read_bytes(capped, cal, True) == 0.0
    cal = _load(monkeypatch, 1024, 0)
    cal.probe_kv_tokens, cal.probe_seqs = 512, 1
    assert P.extra_read_bytes(capped, cal, True) == 512 * KV_EXTRA


def test_uncapped_read_bytes_grow_with_context(monkeypatch):
    # Index keys read once per head group: read every step, never held.
    cal = _load(monkeypatch, 8192, 0, bs=2)
    b = P.Block("attn", 0, 0, 14336, kv_bytes_per_token=KV_EXTRA,
                kv_read_tokens_cap=2048, read_bytes_per_token=400)  # fmt: skip
    assert P.extra_read_bytes(b, cal, False) == 2 * (2048 * KV_EXTRA + 8192 * 400)
    assert P.block_bytes(b, cal) == cal.kv_hold_tokens * KV_EXTRA


def test_probe_prefill_chunks_scale_with_isl(monkeypatch):
    # ISL 1024 with 4096-token chunks: a quarter of a chunk's gain, not a whole.
    monkeypatch.setenv("VLLM_KNAPSACK_ISL", "1024")
    monkeypatch.setenv("VLLM_KNAPSACK_OSL", "10")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config())
    assert cal.layer_gain_s == pytest.approx(0.25 * 0.03 + 10 * 50e-6)
    assert cal.fixed_cost_s == pytest.approx(0.25 * 0.02 + 10 * 100e-6)


def test_layer_overrides_cut_the_text_config(tmp_path):
    # MiniMax-M3 VL: the decoder sits in text_config, with nested per-layer lists.
    cfg = dict(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        text_config=dict(
            num_hidden_layers=6,
            moe_layer_freq=[0, 0, 1, 1, 1, 1],
            sparse_attention_config=dict(
                sparse_topk_blocks=16, sparse_attention_freq=[1] * 6
            ),
        ),
        vision_config=dict(num_hidden_layers=32),
        quantization_config=dict(ignored_layers=["a"] * 6),
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert Q.layer_overrides([str(tmp_path)], 4) == {
        "text_config": {
            "num_hidden_layers": 4,
            "moe_layer_freq": [0, 0, 1, 1],
            "sparse_attention_config": {"sparse_attention_freq": [1] * 4},
        }
    }
    assert Q.probe_kinds([str(tmp_path)]) == ("minimax_attn",)


def test_layer_overrides_cut_an_llm_config_without_layer_count(tmp_path):
    # Nemotron 3.5 Super VL: llm_config has layers_block_type, no num_hidden_layers.
    types = ["mamba", "moe", "mamba", "attention", "moe", "mamba"]
    cfg = dict(
        architectures=["NemotronH_Omni_Reasoning_V3"],
        llm_config=dict(
            architectures=["NemotronHForCausalLM"], layers_block_type=types
        ),
        vision_config=dict(num_hidden_layers=32),
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    o = Q.layer_overrides([str(tmp_path)], 4)
    assert list(o) == ["llm_config"] and o["llm_config"]["num_hidden_layers"] == 4
    # Applied as vLLM applies a nested override: the pattern reads back.
    from transformers import NemotronHConfig, PreTrainedConfig
    from vllm.config.model import ModelConfig

    outer = PreTrainedConfig()
    outer.llm_config = NemotronHConfig(layers_block_type=types)
    ModelConfig._apply_dict_overrides(outer, o)
    assert outer.llm_config.num_hidden_layers == 4
    assert outer.llm_config.hybrid_override_pattern == "MEM*"
    assert Q.probe_kinds([str(tmp_path)]) == ("nemotronh_attn", "nemotronh_mamba")
    # A text-only Nemotron-H is found through its own architecture.
    text_only = {"architectures": ["NemotronHForCausalLM"], "num_hidden_layers": 2}
    (tmp_path / "config.json").write_text(json.dumps(text_only))
    assert Q.probe_kinds([str(tmp_path)]) == ("nemotronh_attn", "nemotronh_mamba")


def test_decoder_layers_skip_the_vision_tower():
    vision = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(32))
    decoder = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(4))
    model = torch.nn.Module()
    model.vision_tower = torch.nn.Module()
    model.vision_tower.layers = vision
    model.language_model = torch.nn.Module()
    model.language_model.layers = decoder
    mc = SimpleNamespace(
        hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace(num_hidden_layers=4)
    )
    assert Q.decoder_layers(model, SimpleNamespace(model_config=mc)) is decoder


def test_shard_major_index_repeats_whole_parts():
    from vllm.model_executor.layers.tp_replication import (
        shard_major_index,
        shard_major_permutation,
    )

    assert torch.equal(shard_major_index([4, 2], 2), shard_major_permutation([4, 2], 2))
    # Parts 1 and 2 whole in every group, as TP ranks repeat B/C (n_groups < tp).
    idx = shard_major_index([4, 2, 2], 2, whole=(1, 2))
    assert idx.tolist() == [0, 1, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        shard_major_index([4, 3], 2)


def test_whole_in_tp_names():
    """Tensors plain TP keeps whole: replicated MLA a-projections, routers, latent
    projections, indexer keys, norms and Mamba scalars; not the sharded ones."""
    whole = [
        "model.layers.3.self_attn.q_a_proj.weight",
        "model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.3.self_attn.indexer.wk.weight",
        "model.layers.3.mlp.gate.weight",
        "backbone.layers.1.mixer.gate.weight",
        "backbone.layers.1.mixer.fc1_latent_proj.weight",
        "model.layers.3.input_layernorm.weight",
        "backbone.layers.0.mixer.A_log",
        "layers.2.attn.wq_a.weight",
    ]
    sharded = [
        "model.layers.3.mlp.gate_proj.weight",
        "model.layers.3.self_attn.q_b_proj.weight",
        "model.layers.3.self_attn.o_proj.weight",
        "model.layers.3.mlp.experts.7.down_proj.weight",
        "lm_head.weight",
    ]
    assert all(P.WHOLE_IN_TP.search(n) for n in whole)
    assert not any(P.WHOLE_IN_TP.search(n) for n in sharded)


def test_tp_checkpoint_bytes_counts_whole_tensors_in_full(monkeypatch):
    monkeypatch.setattr(
        P,
        "checkpoint_bytes",
        lambda mc, keep_name=None: 4 * GiB if keep_name else 100 * GiB,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4, pipeline_parallel_size=1
        )
    )
    # 96 GiB sharded over 4 ranks, 4 GiB whole on each.
    assert P.tp_checkpoint_bytes(vllm_config) == 28 * GiB


def _built(weight_gib: float):
    """A built model whose parameters take `weight_gib` GiB (on the meta device)."""
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(
        torch.empty(int(weight_gib * GiB), dtype=torch.uint8, device="meta"),
        requires_grad=False,
    )
    return m


def _created_config(tp: int = 8):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=0.85),
    )


@pytest.fixture
def h100(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(total_memory=80 * GiB),
    )


def test_explicit_plan_that_cannot_fit_stops_before_loading(
    plan_env, monkeypatch, h100
):
    """GLM-5.3 TP8 with every DSA layer replicated: 73.6 GiB per rank on 80 GB."""
    plan_env("dsa_attn:0-77")
    monkeypatch.setattr(P, "_replicated", {("dsa_attn", i) for i in range(78)})
    with pytest.raises(ValueError, match="VLLM_KNAPSACK_ALLOW_OVERSIZED_PLAN"):
        P.check_after_create(_built(73.6), _created_config())
    monkeypatch.setenv("VLLM_KNAPSACK_ALLOW_OVERSIZED_PLAN", "1")
    P.check_after_create(_built(73.6), _created_config())


def test_explicit_plan_that_fits_and_other_modes_pass(plan_env, monkeypatch, h100):
    monkeypatch.setattr(P, "_replicated", {("dsa_attn", i) for i in range(10)})
    plan_env("dsa_attn:0-9")
    P.check_after_create(_built(57.1), _created_config())
    # "auto" sizes itself from the budget, and no plan replicates nothing.
    plan_env("auto")
    P.check_after_create(_built(73.6), _created_config())
    plan_env("")
    P.check_after_create(_built(73.6), _created_config())


def test_host_offloaded_tables_do_not_count_against_the_gpu(
    plan_env, monkeypatch, h100
):
    """DSV4.1-1214 with engram cpu_offload: the host tables take no HBM."""
    plan_env("dsv41_mixer:0-60")
    monkeypatch.setattr(P, "_replicated", {("dsv41_mixer", i) for i in range(40)})
    m = _built(57.1)
    # 1-byte CPU tensor standing in for a table far larger than the GPU.
    m.engram = torch.nn.Parameter(
        torch.empty(1, dtype=torch.uint8).expand(int(500 * GiB)), requires_grad=False
    )
    P.check_after_create(m, _created_config())


def test_layer_overrides_cut_a_flattened_text_config(tmp_path):
    # DeepSeek-V4.1: config.json nests the decoder in text_config, but vLLM's
    # DeepseekV41Config flattens it, so a nested override would replace it.
    cfg = dict(
        architectures=["DeepseekV41ForCausalLM"],
        model_type="deepseek_v41",
        text_config=dict(
            num_hidden_layers=6,
            num_attention_heads=4,
            hidden_size=64,
            compress_ratios=[0, 4, 128, 4, 128, 4],
        ),
        vision_config=dict(num_hidden_layers=2),
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    o = Q.layer_overrides([str(tmp_path), "--trust-remote-code"], 4)
    assert o == {"num_hidden_layers": 4, "compress_ratios": [0, 4, 128, 4]}
    # Applied as vLLM applies flat hf_overrides, the text config stays whole.
    from vllm.transformers_utils.config import get_config, get_hf_text_config

    hf = get_config(str(tmp_path), trust_remote_code=True, hf_overrides_kw=o)
    text = get_hf_text_config(hf)
    assert text.num_hidden_layers == 4 and text.num_attention_heads == 4


def test_named_probe_result_must_exist(tmp_path, monkeypatch):
    # An explicitly named result that is missing stops the start instead of
    # silently planning from the cost model.
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE_RESULT", str(tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="cannot be read"):
        Q.load_result(SimpleNamespace())
    (tmp_path / "bad.json").write_text("{not json")
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE_RESULT", str(tmp_path / "bad.json"))
    with pytest.raises(RuntimeError, match="cannot be read"):
        Q.load_result(SimpleNamespace())
    monkeypatch.delenv("VLLM_KNAPSACK_PROBE_RESULT")
    assert Q.load_result(SimpleNamespace()) is None


def test_apply_probe_scales_unprobed_layers_by_checkpoint_size(tmp_path, monkeypatch):
    # DeepSeek-V4.1: Engram layers 1 and 4 hold an 8x table; the probe sees
    # layers 0-1 only, so layer 4 must not take layer 1's... nor layer 0's size.
    from safetensors.torch import save_file

    def t(n):
        return torch.zeros(n, dtype=torch.bfloat16)

    save_file(
        {
            **{f"model.layers.{i}.mlp.w": t(100) for i in range(6)},
            "model.layers.1.engram.table": t(700),
            "model.layers.4.engram.table": t(700),
            "model.layers.6.mtp.w": t(5000),  # past num_hidden_layers: ignored
        },
        str(tmp_path / "model.safetensors"),
    )
    mc = SimpleNamespace(
        model=str(tmp_path), hf_config=SimpleNamespace(num_hidden_layers=6)
    )
    vc = _vllm_config(model_config=mc)
    path = tmp_path / "probe.json"
    path.write_text(
        json.dumps(
            dict(
                fields=Q.config_fields(vc),
                layers=2,
                decode_bs=8,
                ctx=4096,
                reserve_bytes={"tp": GiB},
                layer_bytes=[1 * GiB, 8 * GiB],
                other_weight_bytes=0,
                step_s={},
            )
        )
    )
    monkeypatch.setenv("VLLM_KNAPSACK_PROBE_RESULT", str(path))
    cal = _cal()
    P.apply_probe(cal, vc)
    # Measured 1 + 8; layers 2, 3, 5 = 8 x (100/800); layer 4 = 8 x (800/800).
    assert cal.tp_weight_bytes == pytest.approx((1 + 8 + 1 + 1 + 8 + 1) * GiB)


def test_checkpoint_layers_without_model_prefix(tmp_path):
    # DeepSeek-V4.1's checkpoint names tensors "layers.N...." (no "model."):
    # per-layer sizes and the MTP cut must still see the layer index.
    from safetensors.torch import save_file

    save_file(
        {
            "layers.0.w": torch.zeros(4, dtype=torch.bfloat16),
            "layers.1.engram.embed.weight": torch.zeros(40, dtype=torch.bfloat16),
            "layers.2.w": torch.zeros(100, dtype=torch.bfloat16),  # MTP
            "embed.weight": torch.zeros(16, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    mc = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=SimpleNamespace(num_hidden_layers=2),
    )
    vc = _vllm_config(model_config=mc)
    vc.speculative_config = None
    assert P.tp_checkpoint_layer_bytes(vc, 2) == [2 * 4 / 2, 2 * 40 / 2]
    assert P.checkpoint_bytes(vc) == 2 * (4 + 40 + 16)


def test_memory_budget_charges_non_torch_memory(monkeypatch):
    # Without the probe, the CUDA context and NCCL buffers already in use come off
    # the budget (GLM-5.3 on 2x GB300: ~3 GiB left no KV cache).
    monkeypatch.setenv("VLLM_KNAPSACK_SESSIONS", "1")
    monkeypatch.setenv("VLLM_KNAPSACK_SESSION_TOKENS", "1")
    monkeypatch.setattr(
        P, "checkpoint_bytes", lambda mc, keep_name=None: 0 if keep_name else 80 * GiB
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(total_memory=100 * GiB),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (40 * GiB, 100 * GiB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 57 * GiB)
    vc = SimpleNamespace(
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=1.0),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=1 << 20),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
    )
    # 60 GiB in use, 57 of them torch's: 3 GiB non-torch.
    with_nt = P.memory_budget(vc, kv_bytes_per_token=0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 60 * GiB)
    assert P.memory_budget(vc, kv_bytes_per_token=0) - with_nt == 3 * GiB
    # The probe's reserve already includes it.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 57 * GiB)
    a = P.memory_budget(vc, 0, act_bytes=GiB, weight_bytes=40 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 60 * GiB)
    assert P.memory_budget(vc, 0, act_bytes=GiB, weight_bytes=40 * GiB) == a


def test_extensible_kv_margin_mirrors_vllm():
    on = SimpleNamespace(enable_extensible_kv_cache=True, kv_cache_memory_bytes=None)
    off = SimpleNamespace(enable_extensible_kv_cache=False, kv_cache_memory_bytes=None)
    fixed = SimpleNamespace(enable_extensible_kv_cache=True, kv_cache_memory_bytes=GiB)
    try:
        from vllm.v1.worker import extensible_kv_cache as ext
    except ImportError:
        pytest.skip("no extensible KV cache in this vLLM")
    # GLM-5.3 on 2x GB300: a 7.72 GiB transient peak keeps 0.75 x 7.72 free too.
    m = P.extensible_kv_margin(on, 7.72 * GiB)
    assert m == int(
        max(ext.KV_CACHE_MARGIN_FLOOR_BYTES, 0.75 * 7.72 * GiB)
        + ext.KV_CACHE_NON_TORCH_RESERVE_BYTES
    )
    assert P.extensible_kv_margin(off, 7.72 * GiB) == 0
    assert P.extensible_kv_margin(fixed, 7.72 * GiB) == 0


def test_check_after_warmup_warns_when_kv_is_short(caplog):
    P._assumed.clear()
    P._assumed.update(kv_bytes=4 * GiB, sessions=8, tokens=2304)
    logging.getLogger("vllm").propagate = True
    with caplog.at_level(logging.WARNING):
        P.check_after_warmup(1 * GiB)
    assert (
        "after warmup" in caplog.text and "Lower VLLM_KNAPSACK_SESSIONS" in caplog.text
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        P.check_after_warmup(5 * GiB)
    assert "Lower" not in caplog.text
    P._assumed.clear()


def test_warmup_hook_reports_the_kv_bytes(monkeypatch):
    from vllm_knapsack_weight_replication.models import planner as M

    seen = []
    monkeypatch.setattr(P, "check_after_warmup", seen.append)
    wrapped = M._check_warmup(lambda kv, *a, **k: 3)
    assert wrapped(SimpleNamespace(bytes_per_block=1000), "cfg", "dev") == 3
    assert seen == [3000]


def test_agree_budget_takes_the_smallest(monkeypatch):
    """Ranks measure their own non-torch memory: 1-64 on one and 1-63 on the other
    deadlocked GLM-5.3 TP2 at util 0.99. Every rank must plan with the same budget."""
    import vllm.distributed as dist

    monkeypatch.setattr(
        dist, "get_tp_group", lambda: SimpleNamespace(world_size=2, cpu_group=None)
    )

    def gather(out, obj, group=None):
        out[0], out[1] = int(8.98 * GiB), int(8.85 * GiB)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert P.agree_budget(int(8.98 * GiB)) == int(8.85 * GiB)
    chosen_a, _, _ = P.solve(_blocks(80, 140 * MiB), _cal(), P.agree_budget(9 * GiB))
    chosen_b, _, _ = P.solve(_blocks(80, 140 * MiB), _cal(), P.agree_budget(1 * GiB))
    assert chosen_a == chosen_b


def test_agree_budget_single_rank(monkeypatch):
    import vllm.distributed as dist

    monkeypatch.setattr(
        dist, "get_tp_group", lambda: SimpleNamespace(world_size=1, cpu_group=None)
    )
    assert P.agree_budget(5 * GiB) == 5 * GiB


def test_plan_names_a_cost_class(plan_env):
    # "<kind>@<cls>" replicates that class alone; the bare kind still covers all.
    plan_env("dsa_attn@idx:0-7")
    assert P.should_replicate("dsa_attn", 2, legacy=False, cls="idx")
    assert not P.should_replicate("dsa_attn", 3, legacy=False, cls="shared")
    assert not P.should_replicate("dsa_attn", 4, legacy=False)
    assert P.replicated_class_counts().get("dsa_attn@idx", 0) >= 1


def test_plan_kind_covers_every_class(plan_env, monkeypatch):
    monkeypatch.setattr(P, "_replicated_cls", set())
    plan_env("dsa_attn:1-56")
    assert P.should_replicate("dsa_attn", 2, legacy=False, cls="idx")
    assert P.should_replicate("dsa_attn", 3, legacy=False, cls="shared")
    assert P.replicated_class_counts() == {"dsa_attn@idx": 1, "dsa_attn@shared": 1}


def test_probe_gains_per_cost_class(monkeypatch):
    """GLM-5.3: layers with their own indexer cost more replicated (top-k sort)
    than layers that reuse one; each class gets its own measured gain."""
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result(
        replicated={"dsa_attn": 4},
        replicated_classes={"dsa_attn@idx": 2, "dsa_attn@shared": 2},
    )
    r["step_s"]["rep:dsa_attn@idx"] = [1.06e-3] * 3  # 20 us per idx layer
    r["step_s"]["rep:dsa_attn@shared"] = [1.00e-3] * 3  # 50 us per shared layer
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    assert cal.kind_gain_s == pytest.approx(
        {"dsa_attn@idx": 20e-6, "dsa_attn@shared": 50e-6}
    )
    idx = P.Block("dsa_attn", 2, 1, 14336, cls="idx")
    shared = P.Block("dsa_attn", 3, 1, 14336, cls="shared")
    assert P.block_gain_s(idx, cal) == pytest.approx(20e-6)
    assert P.block_gain_s(shared, cal) == pytest.approx(50e-6)
    # A block without a class keeps the per-layer gain of "rep".
    assert P.block_gain_s(P.Block("dsa_attn", 4, 1, 14336), cal) == pytest.approx(50e-6)


def test_probe_class_absent_from_the_cut_model(monkeypatch):
    # DSV4.1 cut to few layers may hold no index source: no gain, not a bogus one.
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result(replicated_classes={"dsv41_mixer@shared": 4})
    r["step_s"]["rep:dsv41_mixer@idx"] = [1.10e-3] * 3
    r["step_s"]["rep:dsv41_mixer@shared"] = [0.90e-3] * 3
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    assert set(cal.kind_gain_s) == {"dsv41_mixer@shared"}
    b = P.Block("dsv41_mixer", 2, 1, 14336, cls="idx")
    assert P.block_gain_s(b, cal) == pytest.approx(cal.layer_gain_s)


@pytest.mark.parametrize(
    "arch, kinds",
    [
        ("GlmMoeDsaForCausalLM", ("dsa_attn@idx", "dsa_attn@shared")),
        ("DeepseekV41ForCausalLM", ("dsv41_mixer@idx", "dsv41_mixer@shared")),
    ],
)
def test_probe_times_each_cost_class(tmp_path, arch, kinds):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [arch]}))
    assert Q.probe_kinds([str(tmp_path)]) == kinds
    v = Q.timing_variants(kinds)
    assert v[-2:] == tuple(f"rep:{k}" for k in kinds)
    assert Q._variant_env(v[-2], 8)["VLLM_KNAPSACK_PLAN"] == f"{kinds[0]}:0-7"
    ranks = [
        {"replicated_classes": {kinds[0]: 1, kinds[1]: 3}},
        {"replicated_classes": {kinds[0]: 1, kinds[1]: 3}},
    ]
    assert Q.replicated_per_kind(ranks, "replicated_classes") == {
        kinds[0]: 1,
        kinds[1]: 3,
    }


def test_probe_class_within_noise_takes_every_layer_gain(monkeypatch):
    """GLM-5.3 on a GB300 pair, 0.5.13: an 8-layer probe replicates 4 layers per
    class; their decode differences sat within the noise, were zeroed, and the
    plan came out empty (all 77 layers replicated was +5.8%). A class the probe
    cannot resolve keeps the gain of every layer replicated."""
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    base = [1.10e-3, 1.12e-3, 1.08e-3, 1.11e-3, 1.09e-3]
    r = _probe_result(
        replicated={"dsa_attn": 4},
        replicated_classes={"dsa_attn@idx": 2, "dsa_attn@shared": 2},
        step_s={
            "tp": [1.00e-3] * 5,
            "tpdet": base,
            "rep": [0.90e-3] * 5,  # 200 us over 4 layers: 50 us each
            "rep:dsa_attn@idx": [x - 0.01e-3 for x in base],  # 10 us: noise
            "rep:dsa_attn@shared": [1.00e-3] * 5,  # 100 us over 2 layers
        },
        prefill_s=None,
    )
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    assert set(cal.kind_gain_s) == {"dsa_attn@shared"}
    assert cal.kind_gain_s["dsa_attn@shared"] == pytest.approx(50e-6)
    idx = P.Block("dsa_attn", 2, 1, 14336, cls="idx")
    assert P.block_gain_s(idx, cal) == pytest.approx(cal.layer_gain_s)
    assert cal.layer_gain_s == pytest.approx(50e-6)


def test_probe_kind_within_noise_still_zeroed(monkeypatch):
    # Kinds without a class keep the old rule: a gain within the noise is 0.
    for k in ("VLLM_KNAPSACK_ISL", "VLLM_KNAPSACK_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    base = [1.10e-3, 1.12e-3, 1.08e-3, 1.11e-3, 1.09e-3]
    r = _probe_result(
        step_s={
            "tp": [1.00e-3] * 5,
            "tpdet": base,
            "rep": [0.90e-3] * 5,
            "rep:attn": [x - 0.01e-3 for x in base],
        },
        prefill_s=None,
    )
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    assert cal.kind_gain_s == {"attn": 0.0}


def test_rebuild_first_layer_when_planned(plan_env, monkeypatch):
    """The first layer of a stage is built plain TP to size the others; when the
    plan replicates it, it is built again under the same names (DeepSeek-V4.1
    auto left layer 0 sharded: 1,062 vs 1,090 tok/s for the explicit 0-39)."""
    plan_env("auto")
    monkeypatch.setattr(P, "_plan", {"dsv41_mixer": {0, 1, 2}})
    cc = SimpleNamespace(
        static_forward_context={
            "model.layers.0.attn": 1,
            "model.layers.0.attn.indexer.k_cache": 2,
            "model.layers.00.attn": 3,
            "model.layers.1.attn": 4,
        },
        static_all_moe_layers=[
            "model.layers.0.ffn.experts",
            "model.layers.1.ffn.experts",
        ],
    )
    cfg = SimpleNamespace(compilation_config=cc)
    old = SimpleNamespace(layer_idx=0)
    new = P.rebuild_first_if_planned(
        cfg, old, "dsv41_mixer", "model.layers.0", lambda: "rebuilt"
    )
    assert new == "rebuilt"
    assert set(cc.static_forward_context) == {
        "model.layers.00.attn",
        "model.layers.1.attn",
    }
    assert cc.static_all_moe_layers == ["model.layers.1.ffn.experts"]


def test_first_layer_kept_when_not_planned(plan_env, monkeypatch):
    plan_env("auto")
    monkeypatch.setattr(P, "_plan", {"dsv41_mixer": {1, 2}})
    cc = SimpleNamespace(
        static_forward_context={"model.layers.0.attn": 1}, static_all_moe_layers=[]
    )
    layer = SimpleNamespace(layer_idx=0)
    cfg = SimpleNamespace(compilation_config=cc)
    assert (
        P.rebuild_first_if_planned(cfg, layer, "dsv41_mixer", "model.layers.0", None)
        is layer
    )
    plan_env("dsv41_mixer:0-3")  # explicit plans decide at construction
    monkeypatch.setattr(P, "_plan", {"dsv41_mixer": {0}})
    assert (
        P.rebuild_first_if_planned(cfg, layer, "dsv41_mixer", "model.layers.0", None)
        is layer
    )
    assert cc.static_forward_context == {"model.layers.0.attn": 1}


def test_probe_result_matches_the_checkpoint_not_the_path(tmp_path):
    """GLM-5.3 on a GB300 pair: probed at /models/glm53-nvfp4, served at /model,
    same checkpoint; the result was ignored and the plan modeled."""
    cfg = '{"architectures": ["GlmMoeDsaForCausalLM"], "num_hidden_layers": 78}'
    probe_dir, serve_dir, other = (tmp_path / d for d in ("probe", "serve", "other"))
    for d in (probe_dir, serve_dir, other):
        d.mkdir()
    (probe_dir / "config.json").write_text(cfg)
    (serve_dir / "config.json").write_text(cfg)
    (other / "config.json").write_text(cfg.replace("78", "79"))

    def fields(path):
        mc = SimpleNamespace(model=str(path), hf_config=None)
        return Q.config_fields(_vllm_config(model_config=mc))

    taken = fields(probe_dir)
    assert taken["model"] != fields(serve_dir)["model"]
    assert Q.fields_match(taken, fields(serve_dir))
    assert not Q.fields_match(taken, fields(other))
    changed = dict(fields(serve_dir), max_num_seqs=1)
    assert not Q.fields_match(taken, changed)
    # A result written before the checkpoint field matches on the path only.
    old = {k: v for k, v in taken.items() if k != "checkpoint"}
    assert Q.fields_match(old, fields(probe_dir))
    assert not Q.fields_match(old, fields(serve_dir))


def test_checks_skip_a_plan_without_sessions(monkeypatch):
    """A fixed budget (no VLLM_KNAPSACK_SESSIONS) assumes no activations or KV:
    the profile and warmup checks have nothing to compare (0.5.18 KeyError)."""
    monkeypatch.setattr(P, "_assumed", {"replicated_weight_bytes": 0})
    P.check_after_profile(2**30, 2**34)
    P.check_after_warmup(2**34)
