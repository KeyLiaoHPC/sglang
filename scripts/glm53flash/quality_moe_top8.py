#!/usr/bin/env python3
"""Isolate top-8 Triton MoE IMA on SM70."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import cosine, dequant_fp16, load_tensors, swiglu_eager

import sglang.srt.server_args as server_args

server_args._global_server_args = SimpleNamespace(
    enable_fused_moe_sum_all_reduce=False,
    enable_deterministic_inference=False,
    enable_deepep_waterfill=False,
    speculative_algorithm=None,
)


def load_eight(device):
    names = []
    for e in range(8):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight")
            names.append(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight_scale_inv")
    t = load_tensors(names, device=str(device))
    w13, w13s, w2, w2s, r13, r2 = [], [], [], [], [], []
    for e in range(8):
        g = t[f"model.language_model.layers.3.mlp.experts.{e}.gate_proj.weight"]
        gs = t[f"model.language_model.layers.3.mlp.experts.{e}.gate_proj.weight_scale_inv"]
        u = t[f"model.language_model.layers.3.mlp.experts.{e}.up_proj.weight"]
        us = t[f"model.language_model.layers.3.mlp.experts.{e}.up_proj.weight_scale_inv"]
        d = t[f"model.language_model.layers.3.mlp.experts.{e}.down_proj.weight"]
        ds = t[f"model.language_model.layers.3.mlp.experts.{e}.down_proj.weight_scale_inv"]
        w13.append(torch.cat([g, u], 0).contiguous())
        w13s.append(torch.cat([gs, us], 0).contiguous())
        w2.append(d.contiguous())
        w2s.append(ds.contiguous())
        r13.append(torch.cat([dequant_fp16(g, gs), dequant_fp16(u, us)], 0))
        r2.append(dequant_fp16(d, ds))
    return (
        torch.stack(w13),
        torch.stack(w13s),
        torch.stack(w2),
        torch.stack(w2s),
        r13,
        r2,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=1)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--filter", action="store_true")
    p.add_argument("--scale", type=float, default=2.5)
    args = p.parse_args()
    device = torch.device("cuda:0")
    w13, w13s, w2, w2s, r13, r2 = load_eight(device)
    torch.manual_seed(1)
    x = torch.randn(args.tokens, 4096, device=device, dtype=torch.float16) * 0.02
    ids = torch.arange(8, device=device, dtype=torch.int32).view(1, -1).expand(args.tokens, -1)
    tw = torch.full((args.tokens, 8), 1.0 / 8, device=device, dtype=torch.float32)
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl

    if args.fp16:
        w1 = torch.stack([w.contiguous() for w in r13])
        w2u = torch.stack([w.contiguous() for w in r2])
        out = fused_experts_impl(
            x, w1, w2u, tw, ids, None, None, False, "silu", True, False,
            False, False, False, False, False, None, None, None, None, None, None,
            None, False, args.scale, None, None, args.filter, swiglu_limit=10.0, use_fp8_w8a16=False,
        )
    else:
        out = fused_experts_impl(
            x, w13, w2, tw, ids, None, None, False, "silu", True, False,
            False, False, False, False, False, w13s, w2s, None, None, None, None,
            [128, 128], False, args.scale, None, None, args.filter, swiglu_limit=10.0, use_fp8_w8a16=True,
        )
    torch.cuda.synchronize()
    refs = []
    for ti in range(args.tokens):
        acc = torch.zeros(4096, device=device, dtype=torch.float32)
        for j in range(8):
            y = F.linear(x[ti : ti + 1].float(), r13[j].float())
            h = swiglu_eager(y, 10.0)
            acc = acc + float(tw[ti, j]) * F.linear(h, r2[j].float()).float().squeeze(0)
        refs.append(acc * args.scale)
    ref = torch.stack(refs)
    print("ok", float(cosine(out, ref)), "finite", bool(torch.isfinite(out.float()).all()), "norm", float(out.float().norm()))


if __name__ == "__main__":
    main()
