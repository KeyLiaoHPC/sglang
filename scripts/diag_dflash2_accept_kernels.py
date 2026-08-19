#!/usr/bin/env python3
"""Isolated DFlash2 attention-mask probes for XQA vs TileLang.

Run on an idle V100 (not GPUs 8-11). Distinguishes causal seq_len clipping
from a missing right window in flash_attn_decode_paged.
"""

from __future__ import annotations

import json
import math
import os
import sys

import torch


PAGE = 16
HEAD_DIM = 128
N_Q = 8
N_KV = 2
Q_LEN = 8
W = 2047


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _build_look_ahead_cache(device: torch.device):
    """K/V page where only token 7 is informative; Q0 matches K7."""
    k_cache = torch.zeros(1, PAGE, N_KV, HEAD_DIM, dtype=torch.float16, device=device)
    v_cache = torch.zeros_like(k_cache)
    k7 = torch.zeros(HEAD_DIM, dtype=torch.float16, device=device)
    k7[0] = 8.0
    v7 = torch.arange(HEAD_DIM, dtype=torch.float16, device=device) / HEAD_DIM
    for h in range(N_KV):
        k_cache[0, 7, h] = k7
        v_cache[0, 7, h] = v7
    q = torch.zeros(Q_LEN, N_Q, HEAD_DIM, dtype=torch.float16, device=device)
    q[0, :, 0] = 8.0
    block_table = torch.zeros(Q_LEN, 1, dtype=torch.int32, device=device)
    return q, k_cache, v_cache, block_table, v7


def probe_xqa(device: torch.device) -> dict:
    from flash_attn_v100 import flash_attn_decode_paged

    q, k_cache, v_cache, block_table, v7 = _build_look_ahead_cache(device)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    causal_seq = torch.arange(1, Q_LEN + 1, dtype=torch.int32, device=device)
    full_seq = torch.full((Q_LEN,), Q_LEN, dtype=torch.int32, device=device)
    results = {}
    for name, seq_lens, window in (
        ("causal_seq_W0", causal_seq, (W, 0)),
        ("causal_seq_WW", causal_seq, (W, W)),
        ("causal_seq_full", causal_seq, (-1, -1)),
        ("full_seq_W0", full_seq, (W, 0)),
        ("full_seq_WW", full_seq, (W, W)),
        ("full_seq_full", full_seq, (-1, -1)),
    ):
        out = torch.empty_like(q)
        flash_attn_decode_paged(
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            softmax_scale=scale,
            out=out,
            window_size=window,
            max_seq_len_hint=Q_LEN,
            workspace_seq_capacity_hint=4096,
        )
        q0 = out[0, 0]
        results[name] = {
            "q0_cos_v7": round(_cosine(q0, v7), 6),
            "q0_max": round(float(q0.float().abs().max().item()), 6),
            "q0_mean": round(float(q0.float().mean().item()), 6),
            "sees_token7": bool(_cosine(q0, v7) > 0.95),
        }
    return results


def probe_tilelang(device: torch.device) -> dict:
    from sglang.srt.layers.attention.tilelang_fa_v100 import paged_forward

    q, k_cache, v_cache, _, v7 = _build_look_ahead_cache(device)
    # TileLang is sequence-batched, not per-query-row.
    q_seq = q  # [8, n_q, d]
    block_table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([Q_LEN], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, Q_LEN], dtype=torch.int32, device=device)
    prefix_kv_lens = torch.tensor([0], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    results = {}
    for name, causal, sw in (
        ("causal_W", True, W),
        ("bidir_W", False, W),
        ("bidir_full", False, -1),
        ("causal_full", True, -1),
    ):
        out = paged_forward(
            q_seq,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            query_start_loc,
            prefix_kv_lens,
            block_size=PAGE,
            num_kv_heads=N_KV,
            softmax_scale=scale,
            causal=causal,
            sliding_window_size=sw,
        )
        q0 = out[0, 0]
        results[name] = {
            "q0_cos_v7": round(_cosine(q0, v7), 6),
            "q0_max": round(float(q0.float().abs().max().item()), 6),
            "sees_token7": bool(_cosine(q0, v7) > 0.95),
        }
    return results


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA required", file=sys.stderr)
        return 2
    device = torch.device("cuda:0")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
            indent=2,
        )
    )
    xqa = probe_xqa(device)
    print("XQA", json.dumps(xqa, indent=2))
    tile = probe_tilelang(device)
    print("TILELANG", json.dumps(tile, indent=2))
    # Interpretation for the live smallq path: causal_seq + (W,W).
    live = xqa["causal_seq_WW"]["sees_token7"]
    tile_ok = tile["bidir_W"]["sees_token7"]
    print(
        json.dumps(
            {
                "live_xqa_causal_seq_WW_sees_q7": live,
                "tilelang_bidir_W_sees_q7": tile_ok,
                "xqa_full_seq_WW_sees_q7": xqa["full_seq_WW"]["sees_token7"],
                "xqa_full_seq_W0_sees_q7": xqa["full_seq_W0"]["sees_token7"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
