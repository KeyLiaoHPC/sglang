#!/usr/bin/env python3
"""Dense NoPE MLA at seq_len <= 2048: top-2048 is identity."""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.dsa.kpool_compress import topk_gather


def dense_mla(q, latent_kv, scale):
    # q: [T, H, D], latent_kv: [S, R] broadcast as MQA
    scores = torch.einsum("thd,sd->ths", q.float(), latent_kv.float()) * scale
    attn = torch.softmax(scores, dim=-1)
    return torch.einsum("ths,sd->thd", attn, latent_kv.float())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--latent", type=int, default=512)
    args = parser.parse_args()
    if args.seq > 2048:
        raise SystemExit("this check is the dense identity, seq must be <= 2048")
    device = torch.device(args.device)
    torch.manual_seed(0)
    t, h, r = args.seq, args.heads, args.latent
    q = torch.randn(t, h, r, device=device, dtype=torch.float16)
    kv = torch.randn(t, r, device=device, dtype=torch.float16)
    scores = kv.float().norm(dim=-1)
    gathered, idx = topk_gather(kv, scores, topk=2048)
    if gathered.shape[0] != t:
        raise SystemExit(f"topk gather dropped slots: {gathered.shape[0]} != {t}")
    scale = r ** -0.5
    out_dense = dense_mla(q, kv, scale)
    out_gathered = dense_mla(q, gathered, scale)
    cos = float(
        F.cosine_similarity(out_dense.reshape(-1), out_gathered.reshape(-1), dim=0)
    )
    print(f"seq={t} latent={r} cosine_dense_vs_gathered={cos:.8f}")
    print("skip_rope=True qk_rope_head_dim=0 latent_bytes_per_token", r * 2)
    if cos < 1.0 - 1e-5:
        raise SystemExit("dense MLA vs gathered topk is not identity")
    print("PASS dense NoPE MLA identity at seq<=2048")


if __name__ == "__main__":
    main()
