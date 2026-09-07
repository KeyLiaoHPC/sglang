"""Eager FP16/BF16 MHC helpers used by GLM-5.3-Flash on this fork.

Upstream's TileLang kernels live in sglang.kernels.ops.layernorm.mhc and
assert bfloat16. V100 has no BF16 tensor cores, so this module implements
the public hc_pre / hc_post / hc_contract / hc_expand API in torch.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def hc_expand(x: torch.Tensor, n: int) -> torch.Tensor:
    return x.repeat(1, n)


def hc_contract(x: torch.Tensor, n: int) -> torch.Tensor:
    return x.unflatten(-1, (n, -1)).mean(dim=-2)


def _mhc_pre_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s, n, _h = residual.shape
    dtype = residual.dtype

    x_flat = residual.view(s, -1).float()
    rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + rms_eps)
    mixes = F.linear(x_flat, fn.float()) * rsqrt

    pre_raw = mixes[:, :n]
    post_raw = mixes[:, n : 2 * n]
    comb_raw = mixes[:, 2 * n :].view(s, n, n)
    hc_scale = hc_scale.float()
    hc_base = hc_base.float()
    pre_base = hc_base[:n]
    post_base = hc_base[n : 2 * n]
    comb_base = hc_base[2 * n :].view(n, n)
    pre = torch.sigmoid(pre_raw * hc_scale[0] + pre_base) + hc_pre_eps
    post = hc_post_mult_value * torch.sigmoid(post_raw * hc_scale[1] + post_base)
    comb = comb_raw * hc_scale[2] + comb_base

    comb = comb.softmax(-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(max(sinkhorn_repeat, 1) - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)

    layer_input = (pre.unsqueeze(-1) * residual.float()).sum(dim=1).to(dtype)
    return post.unsqueeze(-1), comb, layer_input


def _mhc_post_torch(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    # Avoid the (s, n, n, h) broadcast. For n=4, T=2048 that tensor is 512 MiB
    # and OOMs the V100 after the KV pool. bmm keeps it (s, n, h).
    x_f = x.float()
    residual_f = residual.float()
    post_f = post_layer_mix.float()
    comb_f = comb_res_mix.float()
    out = post_f * x_f.unsqueeze(1) + torch.bmm(comb_f, residual_f)
    return out.type_as(x)


def hc_pre(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_mult_value: float = 2.0,
    hc_norm_weight: torch.Tensor | None = None,
    out_norm_weight: torch.Tensor | None = None,
    out_norm_eps: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    del out_norm_weight, out_norm_eps
    s, total = x.shape
    hidden_size = total // hc_mult
    if x.numel() == 0:
        empty_layer_input = x.new_zeros((s, hidden_size))
        empty_h_res = torch.zeros(
            (s, hc_mult * hc_mult), device=x.device, dtype=torch.float32
        )
        empty_h_post = torch.zeros((s, hc_mult), device=x.device, dtype=torch.float32)
        return empty_layer_input, empty_h_res, empty_h_post, False

    fn = hc_fn if hc_norm_weight is None else hc_fn * hc_norm_weight
    residual_3d = x.view(s, hc_mult, hidden_size)
    post_mix, comb_mix, layer_input = _mhc_pre_torch(
        residual=residual_3d,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        rms_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_sinkhorn_eps=hc_eps,
        hc_post_mult_value=post_mult_value,
        sinkhorn_repeat=sinkhorn_iters,
    )
    return (
        layer_input,
        comb_mix.reshape(s, hc_mult * hc_mult),
        post_mix.reshape(s, hc_mult),
        False,
    )


def hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    hc_mult: int,
) -> torch.Tensor:
    s, hidden_size = x.shape
    if s == 0:
        return x.new_zeros((s, hc_mult * hidden_size))
    residual = residual.view(s, hc_mult, hidden_size)
    h_post = h_post.view(s, hc_mult, 1)
    h_res = h_res.view(s, hc_mult, hc_mult)
    out = _mhc_post_torch(x, residual, h_post, h_res)
    return out.view(s, -1)
