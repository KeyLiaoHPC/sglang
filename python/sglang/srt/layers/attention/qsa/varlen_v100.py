"""sm70 packed varlen attention for QSA sparse decode.

Upstream's `_forward_paged_attention` falls through to FA2/FA4 varlen on
any architecture that is not SM100 or exact SM120. Neither FA2 Ampere nor
FA4 cute is validated on sm70; a wrongly selected fallback produced
token-ID-0 loops on SM120 (sglang#36537 / #36806). This kernel is the
explicit sm70 path: one program per query row, FP32 accumulator, online
softmax, and `-inf` masking of packed padding.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _packed_varlen_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    cu_seqlens_k_ptr,
    scale,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_om,
    stride_oh,
    stride_od,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // (NUM_Q_HEADS // NUM_KV_HEADS)

    k_start = tl.load(cu_seqlens_k_ptr + row)
    k_end = tl.load(cu_seqlens_k_ptr + row + 1)
    valid = k_end - k_start

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    q = tl.load(
        q_ptr + row * stride_qm + head * stride_qh + offs_d * stride_qd,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for n0 in range(0, valid, BLOCK_N):
        n = n0 + offs_n
        n_mask = n < valid
        k = tl.load(
            k_ptr
            + (k_start + n)[:, None] * stride_kn
            + kv_head * stride_kh
            + offs_d[None, :] * stride_kd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(n_mask, scores, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        p = tl.where(n_mask, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha
        v = tl.load(
            v_ptr
            + (k_start + n)[:, None] * stride_vn
            + kv_head * stride_vh
            + offs_d[None, :] * stride_vd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = acc / tl.maximum(l_i, 1e-6)
    tl.store(
        out_ptr + row * stride_om + head * stride_oh + offs_d * stride_od,
        out,
        mask=d_mask,
    )


def _assert_launch_geometry(batch: int, num_q_heads: int) -> None:
    # CUDA gridDim.x/y ceiling is 2147483647 / 65535. Record the check so
    # sm70 launch-config failures (llama.cpp#27901 / #27911) fail at call
    # time rather than mid-decode.
    if batch > 2147483647:
        raise RuntimeError(f"sm70 QSA decode grid.x={batch} exceeds CUDA limit")
    if num_q_heads > 65535:
        raise RuntimeError(f"sm70 QSA decode grid.y={num_q_heads} exceeds CUDA limit")


def packed_varlen_attention_triton(
    q: torch.Tensor,
    packed_k: torch.Tensor,
    packed_v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float,
    causal: bool = True,
) -> torch.Tensor:
    """Packed varlen decode: q is [batch, q_heads, head_dim], one row per request.

    ``causal`` with max_seqlen_q=1 is a no-op on the selected tokens (the
    indexer already applied block-causal masking). Kept in the signature to
    match the upstream FA2 call exactly.
    """
    del causal, cu_seqlens_q
    if q.ndim != 3:
        raise ValueError(f"expected q [batch, heads, dim], got {tuple(q.shape)}")
    batch, num_q_heads, head_dim = q.shape
    num_kv_heads = packed_k.shape[1]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"q heads {num_q_heads} not divisible by kv heads {num_kv_heads}"
        )
    _assert_launch_geometry(batch, num_q_heads)

    out = torch.empty_like(q)
    block_n = 64
    block_d = triton.next_power_of_2(head_dim)
    _packed_varlen_decode_kernel[(batch, num_q_heads)](
        q,
        packed_k,
        packed_v,
        out,
        cu_seqlens_k,
        float(softmax_scale),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        packed_k.stride(0),
        packed_k.stride(1),
        packed_k.stride(2),
        packed_v.stride(0),
        packed_v.stride(1),
        packed_v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    return out
