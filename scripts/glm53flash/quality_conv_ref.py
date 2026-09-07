#!/usr/bin/env python3
"""causal_conv1d_fn vs torch conv1d (kernel=4, SiLU), GLM KDA layout."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import COS_BAR, cosine

from sglang.srt.layers.attention.mamba.causal_conv1d_triton import causal_conv1d_fn


def torch_causal_conv1d(x, weight, bias=None, activation="silu"):
    dim, tlen = x.shape
    width = weight.shape[-1]
    x_pad = F.pad(x.unsqueeze(0).float(), (width - 1, 0))
    w = weight.float().unsqueeze(1)
    y = F.conv1d(x_pad, w, bias.float() if bias is not None else None, groups=dim)
    y = y.squeeze(0)
    if activation == "silu":
        y = F.silu(y)
    return y


def run(t: int, dim: int, width: int, device) -> bool:
    torch.manual_seed(4)
    x = torch.randn(dim, t, device=device, dtype=torch.float16)
    weight = torch.randn(dim, width, device=device, dtype=torch.float32)
    conv_states = torch.zeros(1, dim, width - 1, device=device, dtype=torch.float16)
    query_start_loc = torch.tensor([0, t], device=device, dtype=torch.int32)
    has_initial_state = torch.zeros(1, device=device, dtype=torch.bool)
    cache_indices = torch.zeros(1, device=device, dtype=torch.int32)
    x_in = x.clone()
    out = causal_conv1d_fn(
        x_in,
        weight,
        None,
        conv_states,
        query_start_loc,
        [t],
        cache_indices,
        has_initial_state,
        "silu",
    )
    ref = torch_causal_conv1d(x, weight)
    cos = cosine(out, ref)
    ok = torch.isfinite(out.float()).all().item() and cos >= COS_BAR
    print(
        f"  {'PASS' if ok else 'FAIL'} T={t} dim={dim}: cos={cos:.6f} "
        f"got_l2={float(out.float().norm()):.6g} ref_l2={float(ref.norm()):.6g}"
    )
    return bool(ok)


def main() -> int:
    device = torch.device("cuda:0")
    print("device", torch.cuda.get_device_name(0))
    dim = 4 * 128
    width = 4
    ok = True
    for t in (1, 8, 64):
        ok = run(t, dim, width, device) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
