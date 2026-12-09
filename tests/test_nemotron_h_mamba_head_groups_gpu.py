# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A Mamba2 mixer split into TP-rank head groups against the TP ranks, on one GPU.

Random weights, loaded through each mixer's own loaders: the split mixer
(whole in_proj/out_proj, shard-major rows, two state sub-layers) and the two
TP=2 ranks' mixers, run one after the other with the all-reduce replaced by a
sum. After a prefill of two sequences and a decode step each group's conv and
SSM state must equal its rank's bit for bit (also at n_groups = 1, where every
rank repeats the B/C group), and the outputs must match (n_groups = 2; at 1 the
ranks' norm needs a real all-reduce). Negative control: the split mixer loaded
in plain checkpoint order (no shard-major rows).
"""

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.mamba import mamba_mixer2, mamba_mixer2_groups
from vllm.model_executor.model_loader import weight_utils
from vllm.v1.kv_cache_interface import MambaSpec

# vLLM's own test helpers: in a source checkout, not in wheels or official images.
_utils = pytest.importorskip(
    "tests.v1.attention.utils", reason="needs vLLM's tests package (source checkout)"
)
BatchSpec = _utils.BatchSpec
create_common_attn_metadata = _utils.create_common_attn_metadata
create_vllm_config = _utils.create_vllm_config


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"
)

TP = 2
HIDDEN, HEADS, HEAD_DIM, STATE, CONV = 256, 8, 64, 64, 4
INTER = HEADS * HEAD_DIM
CHUNK, BLOCK = 128, 256
PREFILL = [37, 150]


def _tiny_model(path, n_groups: int) -> str:
    from transformers import NemotronHConfig

    NemotronHConfig(
        architectures=["NemotronHForCausalLM"], vocab_size=512, hidden_size=HIDDEN,
        layers_block_type=["mamba", "mlp"], num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, mamba_num_heads=HEADS,
        mamba_head_dim=HEAD_DIM, n_groups=n_groups, ssm_state_size=STATE,
        conv_kernel=CONV, chunk_size=CHUNK, intermediate_size=512,
        max_position_embeddings=1024, num_nextn_predict_layers=0,
        torch_dtype="bfloat16",
    ).save_pretrained(path)  # fmt: skip
    return str(path)


def _checkpoint(n_groups: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    conv_dim = INTER + 2 * n_groups * STATE

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    return {
        "in_proj.weight": randn(INTER + conv_dim + HEADS, HIDDEN, scale=HIDDEN**-0.5),
        "conv1d.weight": randn(conv_dim, 1, CONV, scale=0.5),
        "conv1d.bias": randn(conv_dim, scale=0.1),
        # A_log, as the checkpoint stores it (the loader takes -exp).
        "A": torch.log(torch.rand(HEADS, generator=g) * 7 + 1),
        "D": torch.rand(HEADS, generator=g) + 0.5,
        "dt_bias": torch.rand(HEADS, generator=g) - 2,
        "norm.weight": randn(INTER, scale=0.2) + 1,
        "out_proj.weight": randn(HIDDEN, INTER, scale=INTER**-0.5),
    }


def _fake_tp(monkeypatch, rank: int) -> None:
    for module in (linear, parameter, mamba_mixer2, weight_utils):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: TP)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)


def _mixer(vllm_config, n_groups: int, prefix: str, **kwargs):
    return mamba_mixer2.MambaMixer2(
        hidden_size=HIDDEN, ssm_state_size=STATE, conv_kernel_size=CONV,
        intermediate_size=INTER, use_conv_bias=True, use_bias=False,
        n_groups=n_groups, num_heads=HEADS, head_dim=HEAD_DIM,
        model_config=vllm_config.model_config,
        cache_config=vllm_config.cache_config, prefix=prefix, **kwargs,
    )  # fmt: skip


def _load(mixer, ckpt) -> None:
    params = dict(mixer.named_parameters())
    for name, w in ckpt.items():
        p = params[name]
        getattr(p, "weight_loader", weight_utils.default_weight_loader)(p, w)


def _alloc_state(layer, blocks: int) -> None:
    layer.kv_cache = tuple(
        torch.zeros(blocks, *shape, dtype=dtype, device="cuda")
        for shape, dtype in zip(layer.get_state_shape(), layer.get_state_dtype())
    )


def _metadata(vllm_config, builder, seq_lens, query_lens, prefill: bool):
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        BLOCK,
        torch.device("cuda"),
        arange_block_indices=True,
    )
    # Block 0 is the null block: state slots start at 1.
    common = common.replace(
        is_prefilling=torch.full((len(seq_lens),), prefill, dtype=torch.bool),
        block_table_tensor=common.block_table_tensor + 1,
    )
    return builder.build(common_prefix_len=0, common_attn_metadata=common)


def _run(tmp_path, monkeypatch, n_groups: int, plain_order: bool = False):
    # The ranks run one after the other: the all-reduce is the caller's sum.
    monkeypatch.setattr(linear, "tensor_model_parallel_all_reduce", lambda x: x)
    monkeypatch.setattr(mamba_mixer2, "tensor_model_parallel_all_reduce", lambda x: x)
    vllm_config = create_vllm_config(
        model_name=_tiny_model(tmp_path / "nemotron_h_mamba", n_groups),
        dtype=torch.bfloat16,
        block_size=BLOCK,
    )
    vllm_config.cache_config.mamba_block_size = BLOCK
    vllm_config.cache_config.enable_prefix_caching = False
    from vllm.model_executor.layers.mamba.ops import ssu_dispatch

    # The decode step's selective-state-update backend, as the runner sets it.
    monkeypatch.setattr(
        ssu_dispatch,
        "_mamba_ssu_backend",
        ssu_dispatch.TritonSSUBackend(vllm_config.mamba_config),
    )
    ckpt = _checkpoint(n_groups)
    if plain_order:
        # Negative control: rows left in checkpoint order.
        monkeypatch.setattr(
            mamba_mixer2_groups,
            "mamba2_group_rows",
            lambda *a, conv=False, **k: torch.arange(
                INTER + 2 * n_groups * STATE + (0 if conv else INTER + HEADS)
            ),
        )
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vllm_config), torch.device("cuda"):
            _fake_tp(monkeypatch, 0)
            split = _mixer(vllm_config, n_groups, "split.mixer", head_groups=TP)
            _load(split, ckpt)
            ranks = []
            for r in range(TP):
                _fake_tp(monkeypatch, r)
                ranks.append(_mixer(vllm_config, n_groups, f"tp{r}.mixer"))
                _load(ranks[-1], ckpt)
    finally:
        torch.set_default_dtype(torch.float32)

    layers = [*split.groups, *ranks]
    blocks = len(PREFILL) + 1
    for layer in layers:
        _alloc_state(layer, blocks)
    shapes, dtypes = layers[0].get_state_shape(), layers[0].get_state_dtype()
    spec = MambaSpec(block_size=BLOCK, shapes=tuple(shapes), dtypes=tuple(dtypes))
    names = [layer.prefix for layer in layers]
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadataBuilder

    builder = Mamba2AttentionMetadataBuilder(
        spec, names, vllm_config, torch.device("cuda")
    )
    g = torch.Generator(device="cuda").manual_seed(1)
    outs = []
    steps = [(PREFILL, PREFILL, True), ([n + 1 for n in PREFILL], [1, 1], False)]
    for seq_lens, query_lens, prefill in steps:
        meta = _metadata(vllm_config, builder, seq_lens, query_lens, prefill)
        x = torch.randn(sum(query_lens), HIDDEN, device="cuda", generator=g)
        x = x.to(torch.bfloat16)
        with set_forward_context({n: meta for n in names}, vllm_config):
            got = split(x)
            want = sum(m(x) for m in ranks)
        outs.append((got.float(), want.float()))
    states = [(grp.kv_cache, rank.kv_cache) for grp, rank in zip(split.groups, ranks)]
    return outs, states


@pytest.mark.parametrize("n_groups", [2, 1])
@torch.inference_mode()
def test_split_mixer_equals_tp_ranks(tmp_path, monkeypatch, n_groups):
    outs, states = _run(tmp_path, monkeypatch, n_groups)
    for group_state, rank_state in states:
        for a, b in zip(group_state, rank_state):
            assert a.abs().max() > 0
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    if n_groups % TP:
        return
    for got, want in outs:
        # One bf16 ulp: whole out_proj vs the sum of the ranks' halves.
        torch.testing.assert_close(got, want, atol=1e-2 * want.abs().max(), rtol=0)


@torch.inference_mode()
def test_split_mixer_negative_control(tmp_path, monkeypatch):
    outs, _ = _run(tmp_path, monkeypatch, 2, plain_order=True)
    for got, want in outs:
        err = (got - want).abs().max() / want.abs().max()
        assert err > 0.2, err
