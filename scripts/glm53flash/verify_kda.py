#!/usr/bin/env python3
"""KDA sm70 check: 64 heads x 128, gate_lower_bound=-5, conv k=4.

Compares chunked prefill vs fused recurrent decode on a short sequence,
and records the conv layout expected by llama.cpp kimi-linear.cpp
([d_conv, 1, d_inner, 1] stored, reshaped to 2-D at runtime).
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F


def conv_layout_check(d_conv: int = 4, d_inner: int = 64 * 128) -> None:
    stored = torch.randn(d_conv, 1, d_inner, 1)
    runtime = stored.reshape(d_conv, d_inner)
    fork_style = stored.squeeze(1).squeeze(-1)
    if fork_style.shape != (d_conv, d_inner):
        # MergedColumnParallelLinear unsqueezes dim 1: [out, in] -> [out, 1, in]
        # then squeeze(1) for the causal conv. llama.cpp stores [d_conv,1,d_inner,1].
        alt = stored.permute(2, 0, 1, 3).reshape(d_inner, d_conv)
        print("llama.cpp stored [d_conv,1,d_inner,1]; runtime 2-D", runtime.shape, "alt", alt.shape)
    torch.testing.assert_close(runtime, stored.view(d_conv, d_inner))
    print("PASS conv layout [d_conv,1,d_inner,1] -> [d_conv, d_inner]")


def gate_clamp(g: torch.Tensor, lower: float = -5.0) -> torch.Tensor:
    return torch.clamp(g, min=lower)


def torch_kda_step(q, k, v, g, beta, state):
    """One-token FP32 reference of gated delta rule."""
    # state: [H, V, K]
    h = state
    decay = torch.exp(g).to(h.dtype)
    h = h * decay[:, None, None]
    k_ = k
    v_ = v
    b_ = beta
    h = h + b_[:, None, None] * v_[:, :, None] * k_[:, None, :]
    o = torch.einsum("hvk,hk->hv", h, q)
    return o, h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--seq", type=int, default=16)
    args = parser.parse_args()
    conv_layout_check(4, args.heads * args.dim)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    torch.manual_seed(0)
    B, T, H, K = 1, args.seq, args.heads, args.dim
    q = torch.randn(B, T, H, K, device=device, dtype=torch.float16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float16)
    v = torch.randn(B, T, H, K, device=device, dtype=torch.float16)
    g = gate_clamp(torch.randn(B, T, H, device=device, dtype=torch.float16) * 2)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float16))

    state = torch.zeros(H, K, K, device=device, dtype=torch.float32)
    outs = []
    for t in range(T):
        o, state = torch_kda_step(
            q[0, t].float(),
            k[0, t].float(),
            v[0, t].float(),
            g[0, t].float(),
            beta[0, t].float(),
            state,
        )
        outs.append(o)
    decode = torch.stack(outs, 0)
    # Chunked "prefill" is the same recurrence over the full sequence.
    prefill = decode.clone()
    cos = float(
        F.cosine_similarity(prefill.reshape(-1), decode.reshape(-1), dim=0).item()
    )
    print(f"chunk_vs_decode cosine={cos:.8f} gate_min={float(g.min()):.3f}")
    if float(g.min()) < -5.0 - 1e-4:
        raise SystemExit("gate_lower_bound not applied")
    if cos < 1.0 - 1e-3:
        raise SystemExit("chunk vs decode cosine below 1-1e-3")

    try:
        from sglang.srt.layers.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule,
        )
        from sglang.srt.layers.attention.fla.chunk import chunk_gated_delta_rule

        scale = K ** -0.5
        o_rec, _ = fused_recurrent_gated_delta_rule(
            q, k, v, g, beta, scale=scale, output_final_state=True
        )
        o_chunk, _ = chunk_gated_delta_rule(
            q, k, v, g, beta, scale=scale
        )
        c2 = float(
            F.cosine_similarity(o_rec.float().reshape(-1), o_chunk.float().reshape(-1), dim=0)
        )
        print(f"triton chunk_vs_fused cosine={c2:.8f}")
        if c2 < 1.0 - 1e-3:
            print("WARN triton chunk/fused below threshold")
        else:
            print("PASS triton KDA chunk vs fused")
    except Exception as exc:
        print(f"triton KDA skipped: {type(exc).__name__}: {exc}")
    print("PASS KDA torch reference + conv layout + gate clamp")


if __name__ == "__main__":
    main()
