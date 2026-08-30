"""Packed QSA decode: flash_attn_v100 WMMA vs sm70 packed-varlen Triton.

Shapes match one attn-TP rank of Qwen3.8-Flash-Next (24 Q / 2 KV / TP8,
head_dim 256). Radix page_size stays 64; only the packed window is paged at 16.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="Packed QSA FA-V100 cosine check requires an NVIDIA V100",
)

_V100_FA_PAGE_SIZE = 16
_COSINE_FLOOR = 1.0 - 1e-3


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    left = a.float().reshape(-1)
    right = b.float().reshape(-1)
    return float(F.cosine_similarity(left[None, :], right[None, :], dim=1).item())


def test_packed_qsa_fa_v100_matches_triton_varlen():
    flash_attn_v100 = pytest.importorskip("flash_attn_v100")
    wmma = flash_attn_v100.flash_attn_decode_paged_wmma

    from sglang.srt.layers.attention.qsa.varlen_v100 import (
        packed_varlen_attention_triton,
    )

    torch.manual_seed(7)
    device = "cuda:0"
    batch, q_heads, kv_heads, head_dim = 2, 3, 1, 256
    valid_counts = torch.tensor([40, 33], dtype=torch.int32, device=device)
    page = _V100_FA_PAGE_SIZE
    pages_per_row = (int(valid_counts.max().item()) + page - 1) // page
    stride = pages_per_row * page
    scale = head_dim**-0.5

    q = torch.randn(batch, q_heads, head_dim, device=device, dtype=torch.float16)
    compact_k = torch.randn(
        int(valid_counts.sum().item()),
        kv_heads,
        head_dim,
        device=device,
        dtype=torch.float16,
    )
    compact_v = torch.randn_like(compact_k)
    cu_k = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    cu_k[1:] = torch.cumsum(valid_counts, dim=0)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device)

    ref = packed_varlen_attention_triton(
        q=q,
        packed_k=compact_k,
        packed_v=compact_v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        softmax_scale=scale,
        causal=True,
    )

    k_cache = torch.zeros(
        batch * pages_per_row,
        page,
        kv_heads,
        head_dim,
        device=device,
        dtype=torch.float16,
    )
    v_cache = torch.zeros_like(k_cache)
    for row in range(batch):
        start = int(cu_k[row].item())
        n = int(valid_counts[row].item())
        packed = compact_k[start : start + n]
        packed_v = compact_v[start : start + n]
        k_view = k_cache[row * pages_per_row : (row + 1) * pages_per_row].reshape(
            stride, kv_heads, head_dim
        )
        v_view = v_cache[row * pages_per_row : (row + 1) * pages_per_row].reshape(
            stride, kv_heads, head_dim
        )
        k_view[:n].copy_(packed)
        v_view[:n].copy_(packed_v)

    block_tables = (
        torch.arange(batch, dtype=torch.int32, device=device)[:, None] * pages_per_row
        + torch.arange(pages_per_row, dtype=torch.int32, device=device)[None, :]
    ).contiguous()

    got = wmma(
        q.contiguous(),
        k_cache.contiguous(),
        v_cache.contiguous(),
        block_tables,
        valid_counts,
        softmax_scale=scale,
    )
    if isinstance(got, (tuple, list)):
        got = got[0]
    got = got.reshape_as(ref)

    assert torch.isfinite(got).all(), "FA-V100 WMMA produced non-finite values"
    cosine = _cosine(got, ref)
    assert cosine >= _COSINE_FLOOR, f"cosine={cosine:.6f} < {_COSINE_FLOOR}"
