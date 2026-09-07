#!/usr/bin/env python3
"""Sinkhorn MHC FP16 vs FP32 cosine check (hc_mult=4, 20 iters)."""

from __future__ import annotations

import argparse

import torch

from sglang.kernels.ops.layernorm.mhc import hc_post, hc_pre


def _make_inputs(device: torch.device, seed: int = 0):
    torch.manual_seed(seed)
    s, n, h = 8, 4, 128
    x = torch.randn(s, n * h, device=device, dtype=torch.float32)
    fn = torch.randn(n * n + 2 * n, n * h, device=device, dtype=torch.float32) * 0.05
    scale = torch.tensor([1.0, 1.0, 1.0], device=device, dtype=torch.float32)
    base = torch.zeros(n * n + 2 * n, device=device, dtype=torch.float32)
    y = torch.randn(s, h, device=device, dtype=torch.float32)
    return x, fn, scale, base, y, n


def _run(dtype: torch.dtype, x, fn, scale, base, y, n):
    x = x.to(dtype)
    fn = fn.to(dtype)
    scale = scale.to(dtype)
    base = base.to(dtype)
    y = y.to(dtype)
    layer_in, h_res, h_post, _ = hc_pre(
        x,
        fn,
        scale,
        base,
        hc_mult=n,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        post_mult_value=2.0,
    )
    out = hc_post(y, x, h_post, h_res, hc_mult=n)
    return layer_in, h_res, h_post, out


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    x, fn, scale, base, y, n = _make_inputs(device)
    ref = _run(torch.float32, x, fn, scale, base, y, n)
    half = _run(torch.float16, x, fn, scale, base, y, n)
    names = ("layer_input", "h_res", "h_post", "hc_post")
    ok = True
    for name, a, b in zip(names, ref, half):
        c = cosine(a, b)
        print(f"{name:12s} cosine={c:.8f}")
        if c < 1.0 - 1e-3:
            ok = False
    if not ok:
        raise SystemExit("MHC FP16 cosine below 1-1e-3")
    print("PASS MHC FP16 vs FP32")


if __name__ == "__main__":
    main()
