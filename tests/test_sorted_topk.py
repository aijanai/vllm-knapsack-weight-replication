import sys
import types

import pytest
import torch

from vllm_knapsack_weight_replication import sorted_topk


def _reference(view: torch.Tensor) -> torch.Tensor:
    top = torch.iinfo(view.dtype).max
    ordered = torch.where(view < 0, top, view).sort(dim=-1).values
    return torch.where(ordered == top, -1, ordered)


def test_install_replaces_the_transplanted_sort():
    mod = types.ModuleType("kwr_fake_attention")

    class Attn:
        def _sort_topk_indices(self, num_tokens):
            raise AssertionError("the PR's sort should be replaced")

    mod.Attn = Attn
    sys.modules[mod.__name__] = mod
    try:
        sorted_topk.install(mod.__name__, "Attn")
        a = Attn()
        a.topk_indices_buffer = torch.tensor([[5, -1, 2], [7, 7, 0]], dtype=torch.int64)
        a._sort_topk_indices(1)  # CPU int64: the torch fallback
        assert a.topk_indices_buffer.tolist() == [[2, 5, -1], [7, 7, 0]]
    finally:
        del sys.modules[mod.__name__]


@pytest.mark.parametrize("tokens,k", [(1, 512), (3, 512), (64, 2048), (5, 600), (2, 1)])
def test_one_launch_sort_matches_the_pr(tokens, k):
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    g = torch.Generator(device="cpu").manual_seed(tokens * 7919 + k)
    buf = torch.randint(0, 4 * k, (tokens + 2, k), generator=g, dtype=torch.int32)
    buf[torch.rand(buf.shape, generator=g) < 0.2] = -1  # invalid slots
    buf[0, : k // 2] = buf[0, 0]  # ties
    buf = buf.cuda()
    expected = _reference(buf[:tokens].clone())
    untouched = buf[tokens:].clone()
    sorted_topk.sort_rows_(buf[:tokens])
    assert torch.equal(buf[:tokens], expected)
    assert torch.equal(buf[tokens:], untouched)


def test_one_launch_sort_in_a_cuda_graph():
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    buf = torch.randint(-1, 9000, (4, 512), dtype=torch.int32, device="cuda")
    sorted_topk.sort_rows_(buf.clone())  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sorted_topk.sort_rows_(buf)
    fresh = torch.randint(-1, 9000, (4, 512), dtype=torch.int32, device="cuda")
    buf.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf, _reference(fresh))
