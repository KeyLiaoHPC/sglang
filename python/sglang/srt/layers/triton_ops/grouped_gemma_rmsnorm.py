"""sm70 Triton grouped Gemma RMSNorm. Default off via env."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    o_ptr,
    hidden,
    group,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    n_groups = hidden // group
    for g in range(n_groups):
        acc = 0.0
        for start in range(0, group, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < group
            x = tl.load(
                x_ptr + row * hidden + g * group + offs, mask=mask, other=0.0
            ).to(tl.float32)
            acc += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(acc / group + eps)
        for start in range(0, group, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < group
            x = tl.load(
                x_ptr + row * hidden + g * group + offs, mask=mask, other=0.0
            ).to(tl.float32)
            w = tl.load(w_ptr + g * group + offs, mask=mask, other=0.0).to(tl.float32)
            y = x * rstd * (1.0 + w)
            tl.store(
                o_ptr + row * hidden + g * group + offs,
                y.to(x_ptr.dtype.element_ty),
                mask=mask,
            )


def grouped_gemma_rmsnorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    hidden = x.shape[-1]
    if hidden % group_size != 0:
        raise ValueError(f"hidden {hidden} not divisible by group_size {group_size}")
    rows = x.numel() // hidden
    x2 = x.reshape(rows, hidden).contiguous()
    out = torch.empty_like(x2)
    block = 256
    _grouped_gemma_rmsnorm_kernel[(rows,)](
        x2,
        weight.contiguous(),
        out,
        hidden,
        group_size,
        eps,
        BLOCK=block,
        num_warps=4,
    )
    return out.reshape(x.shape)
