#!/usr/bin/env python3
"""Isolate whether GLM MoE mismatch is W8A16 GEMM, activation, or combine."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import CKPT, cosine, dequant_fp16, load_tensors, swiglu_eager

import sglang.srt.server_args as server_args

server_args._global_server_args = SimpleNamespace(
    enable_fused_moe_sum_all_reduce=False,
    enable_deterministic_inference=False,
    enable_deepep_waterfill=False,
    speculative_algorithm=None,
)


def main():
    device = torch.device("cuda:0")
    names = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        names.append(f"model.language_model.layers.3.mlp.experts.0.{proj}.weight")
        names.append(f"model.language_model.layers.3.mlp.experts.0.{proj}.weight_scale_inv")
    t = load_tensors(names, device=str(device))
    g = t["model.language_model.layers.3.mlp.experts.0.gate_proj.weight"]
    gs = t["model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv"]
    u = t["model.language_model.layers.3.mlp.experts.0.up_proj.weight"]
    us = t["model.language_model.layers.3.mlp.experts.0.up_proj.weight_scale_inv"]
    d = t["model.language_model.layers.3.mlp.experts.0.down_proj.weight"]
    ds = t["model.language_model.layers.3.mlp.experts.0.down_proj.weight_scale_inv"]
    print("gate", tuple(g.shape), g.dtype, "scale", tuple(gs.shape), gs.dtype)
    print("up", tuple(u.shape), "down", tuple(d.shape), "dscale", tuple(ds.shape))

    w13 = torch.cat([g, u], 0).unsqueeze(0).contiguous()
    w13s = torch.cat([gs, us], 0).unsqueeze(0).contiguous()
    w2 = d.unsqueeze(0).contiguous()
    w2s = ds.unsqueeze(0).contiguous()
    w13_16 = torch.cat([dequant_fp16(g, gs), dequant_fp16(u, us)], 0)
    w2_16 = dequant_fp16(d, ds)
    print("w13", tuple(w13.shape), "w13s", tuple(w13s.shape), "w2", tuple(w2.shape), "w2s", tuple(w2s.shape))

    torch.manual_seed(1)
    x = torch.randn(1, 4096, device=device, dtype=torch.float16) * 0.02
    y_ref = F.linear(x.float(), w13_16.float())
    h_ref = swiglu_eager(y_ref, 10.0)
    o_ref = F.linear(h_ref, w2_16.float())
    print("ref y", float(y_ref.norm()), "h", float(h_ref.norm()), "o", float(o_ref.norm()), "y[:4]", y_ref[0, :4].tolist())

    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl

    topk_ids = torch.zeros(1, 1, device=device, dtype=torch.int32)
    topk_w = torch.ones(1, 1, device=device, dtype=torch.float32)

    def run(w1, w2_, w1s, w2s, fp8, scale, slimit):
        return fused_experts_impl(
            x.clone(),
            w1,
            w2_,
            topk_w,
            topk_ids,
            None,
            None,
            False,
            "silu",
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            w1s,
            w2s,
            None,
            None,
            None,
            None,
            [128, 128] if fp8 else None,
            False,
            scale,
            None,
            None,
            False,
            swiglu_limit=slimit,
            use_fp8_w8a16=fp8,
        )

    out_fp8 = run(w13, w2, w13s, w2s, True, None, 10.0)
    out_fp16 = run(w13_16.unsqueeze(0).contiguous(), w2_16.unsqueeze(0).contiguous(), None, None, False, None, 10.0)
    print("fp8 out", float(out_fp8.float().norm()), "finite", bool(torch.isfinite(out_fp8.float()).all()), out_fp8[0, :4].float().tolist())
    print("fp16 out", float(out_fp16.float().norm()), out_fp16[0, :4].float().tolist())
    print("ref o[:4]", o_ref[0, :4].tolist())
    print("cos fp8", cosine(out_fp8, o_ref), "cos fp16", cosine(out_fp16, o_ref), "cos fp8-fp16", cosine(out_fp8, out_fp16))

    # top-8, 4 tokens, all expert ids in 0..7
    names8 = []
    for e in range(8):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            names8.append(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight")
            names8.append(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight_scale_inv")
    t8 = load_tensors(names8, device=str(device))
    w13s, w13ss, w2s, w2ss, refs13, refs2 = [], [], [], [], [], []
    for e in range(8):
        ge = t8[f"model.language_model.layers.3.mlp.experts.{e}.gate_proj.weight"]
        ges = t8[f"model.language_model.layers.3.mlp.experts.{e}.gate_proj.weight_scale_inv"]
        ue = t8[f"model.language_model.layers.3.mlp.experts.{e}.up_proj.weight"]
        ues = t8[f"model.language_model.layers.3.mlp.experts.{e}.up_proj.weight_scale_inv"]
        de = t8[f"model.language_model.layers.3.mlp.experts.{e}.down_proj.weight"]
        des = t8[f"model.language_model.layers.3.mlp.experts.{e}.down_proj.weight_scale_inv"]
        w13s.append(torch.cat([ge, ue], 0).contiguous())
        w13ss.append(torch.cat([ges, ues], 0).contiguous())
        w2s.append(de.contiguous())
        w2ss.append(des.contiguous())
        refs13.append(torch.cat([dequant_fp16(ge, ges), dequant_fp16(ue, ues)], 0))
        refs2.append(dequant_fp16(de, des))
    w13_8 = torch.stack(w13s)
    w13s_8 = torch.stack(w13ss)
    w2_8 = torch.stack(w2s)
    w2s_8 = torch.stack(w2ss)
    x8 = torch.randn(4, 4096, device=device, dtype=torch.float16) * 0.02
    ids8 = torch.arange(8, device=device, dtype=torch.int32).view(1, -1).expand(4, -1)
    tw8 = torch.full((4, 8), 1.0 / 8, device=device, dtype=torch.float32)
    for filt in (False, True):
        torch.cuda.synchronize()
        try:
            out8 = fused_experts_impl(
                x8,
                w13_8,
                w2_8,
                tw8,
                ids8,
                None,
                None,
                False,
                "silu",
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                w13s_8,
                w2s_8,
                None,
                None,
                None,
                None,
                [128, 128],
                False,
                2.5,
                None,
                None,
                filt,
                swiglu_limit=10.0,
                use_fp8_w8a16=True,
            )
            torch.cuda.synchronize()
            refs = []
            for ti in range(4):
                acc = torch.zeros(4096, device=device, dtype=torch.float32)
                for j in range(8):
                    y = F.linear(x8[ti : ti + 1].float(), refs13[j].float())
                    h = swiglu_eager(y, 10.0)
                    acc = acc + float(tw8[ti, j]) * F.linear(h, refs2[j].float()).float().squeeze(0)
                refs.append(acc * 2.5)
            ref8 = torch.stack(refs)
            print("top8 filter", filt, "cos", cosine(out8, ref8), "finite", bool(torch.isfinite(out8.float()).all()))
        except Exception as exc:
            print("top8 filter", filt, "EXC", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
