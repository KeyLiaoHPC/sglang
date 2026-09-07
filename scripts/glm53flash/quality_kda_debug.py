#!/usr/bin/env python3
"""Compare chunk_kda vs fused_recurrent_kda with shared pre-activated gates."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import cosine, load_tensors

from sglang.srt.layers.attention.fla.kda import chunk_kda, fused_recurrent_kda


def activate(raw_g, a_log, dt_bias, lower):
    h = raw_g.shape[-2]
    k = raw_g.shape[-1]
    a = a_log.float().view(1, 1, h, 1)
    bias = dt_bias.float().view(1, 1, h, k)
    return (lower * torch.sigmoid(torch.exp(a) * (raw_g.float() + bias))).to(raw_g.dtype)


def run(t=4, use_alog=False):
    device = torch.device("cuda:0")
    tensors = load_tensors(
        [
            "model.language_model.layers.0.self_attn.A_log",
            "model.language_model.layers.0.self_attn.dt_bias",
        ],
        device=str(device),
    )
    h, kdim = 4, 128
    a_log = tensors["model.language_model.layers.0.self_attn.A_log"].reshape(-1)[:h].contiguous()
    dt_bias = tensors["model.language_model.layers.0.self_attn.dt_bias"].reshape(-1)[: h * kdim].contiguous()
    torch.manual_seed(3)
    q = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    k = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    v = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    raw_g = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    beta = torch.sigmoid(torch.randn(1, t, h, device=device, dtype=torch.float16))
    g_act = activate(raw_g, a_log, dt_bias, -5.0)
    idx = torch.zeros(1, device=device, dtype=torch.int32)
    state0 = torch.zeros(1, h, kdim, kdim, device=device, dtype=torch.float32)
    if use_alog:
        out_c = chunk_kda(
            q=q, k=k, v=v, g=raw_g, beta=beta, initial_state=state0.clone(),
            initial_state_indices=idx, use_qk_l2norm_in_kernel=True,
            A_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
        )
    else:
        out_c = chunk_kda(
            q=q, k=k, v=v, g=g_act, beta=beta, initial_state=state0.clone(),
            initial_state_indices=idx, use_qk_l2norm_in_kernel=True,
        )
    rec = []
    st = torch.zeros(1, h, kdim, kdim, device=device, dtype=torch.float32)
    for ti in range(t):
        o, st = fused_recurrent_kda(
            q=q[:, ti : ti + 1],
            k=k[:, ti : ti + 1],
            v=v[:, ti : ti + 1],
            g=g_act[:, ti : ti + 1],
            beta=beta[:, ti : ti + 1],
            initial_state=st,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        rec.append(o)
    out_r = torch.cat(rec, 1)
    print(
        "T", t, "alog", use_alog,
        "cos", cosine(out_c, out_r),
        "chunk_norm", float(out_c.float().norm()),
        "rec_norm", float(out_r.float().norm()),
        "finite", bool(torch.isfinite(out_c.float()).all() and torch.isfinite(out_r.float()).all()),
        "max_abs", float((out_c.float() - out_r.float()).abs().max()),
    )


if __name__ == "__main__":
    for t in (1, 4, 16):
        run(t, use_alog=False)
        run(t, use_alog=True)
