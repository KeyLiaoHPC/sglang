#!/usr/bin/env python3
"""Isolate where DFlash2 draft hidden becomes NaN on one idle V100.

Does not start a server and must not be bound to GPUs 8-11.
"""

from __future__ import annotations

import json
import math
import os
import sys

import torch
import torch.nn.functional as F


CKPT = "/mnt/nvme/13-AIModel/Qwen3.8-27B-DFlash2_z-lab/model.safetensors"
HIDDEN = 5120
HEAD_DIM = 128
N_Q = 8  # TP4 local
N_KV = 2
PREFIX = 122
BLOCK = 8
W = 2047
EPS = 1e-6


def _nan(t: torch.Tensor) -> int:
    return int(torch.isnan(t.float()).sum().item())


def _finite_stats(t: torch.Tensor) -> dict:
    x = t.float()
    return {
        "nan": int(torch.isnan(x).sum().item()),
        "inf": int(torch.isinf(x).sum().item()),
        "mean": None if not torch.isfinite(x).all() else round(float(x.mean().item()), 6),
        "std": None if not torch.isfinite(x).all() else round(float(x.std().item()), 6),
        "absmax": None
        if not torch.isfinite(x).all()
        else round(float(x.abs().max().item()), 6),
    }


def probe_triton_extend(device: torch.device) -> dict:
    sys.path.insert(0, "/mnt/nvme/hpckey/01-App/sglang-v100/sglang-V100/python")
    from sglang.srt.layers.attention.triton_ops.extend_attention import (
        extend_attention_fwd,
    )

    torch.manual_seed(0)
    q = torch.randn(BLOCK, N_Q, HEAD_DIM, dtype=torch.float16, device=device)
    k_ext = torch.randn(BLOCK, N_KV, HEAD_DIM, dtype=torch.float16, device=device)
    v_ext = torch.randn(BLOCK, N_KV, HEAD_DIM, dtype=torch.float16, device=device)
    k_buf = torch.randn(PREFIX + 64, N_KV, HEAD_DIM, dtype=torch.float16, device=device)
    v_buf = torch.randn_like(k_buf)
    o = torch.empty_like(q)
    qo_indptr = torch.tensor([0, BLOCK], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, PREFIX], dtype=torch.int32, device=device)
    kv_indices = torch.arange(PREFIX, dtype=torch.int64, device=device)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    reports = {}
    for name, causal, swa in (
        ("causal_full", True, -1),
        ("bidir_full", False, -1),
        ("causal_swa", True, W),
        ("bidir_swa", False, W),
        ("bidir_swa_empty_prefix", False, W),
    ):
        o.zero_()
        prefix = 0 if name.endswith("empty_prefix") else PREFIX
        kv_indptr_i = torch.tensor([0, prefix], dtype=torch.int32, device=device)
        kv_indices_i = torch.arange(max(prefix, 1), dtype=torch.int64, device=device)[
            :prefix
        ]
        extend_attention_fwd(
            q,
            k_ext,
            v_ext,
            o,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr_i,
            kv_indices_i,
            None,
            causal,
            None,
            BLOCK,
            1.0,
            1.0,
            sm_scale=scale,
            sliding_window_size=swa,
        )
        reports[name] = _finite_stats(o)
    # All-masked synthetic: prefix=0, causal=True, BLOCK_M padding still writes mask
    o.zero_()
    q_zero = torch.zeros_like(q)
    k_zero = torch.zeros_like(k_ext)
    v_zero = torch.zeros_like(v_ext)
    extend_attention_fwd(
        q_zero,
        k_zero,
        v_zero,
        o,
        k_buf,
        v_buf,
        qo_indptr,
        torch.tensor([0, 0], dtype=torch.int32, device=device),
        torch.empty((0,), dtype=torch.int64, device=device),
        None,
        False,
        None,
        BLOCK,
        1.0,
        1.0,
        sm_scale=scale,
        sliding_window_size=W,
    )
    reports["bidir_zero_qkv_empty_prefix"] = _finite_stats(o)
    return reports


def probe_conv_and_layer(device: torch.device) -> dict:
    from safetensors.torch import load_file

    sys.path.insert(0, "/mnt/nvme/hpckey/01-App/sglang-v100/sglang-V100/python")
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.models.dflash import DFlashGroupedConv, _grouped_conv_impl
    from sglang.srt.models.utils import apply_qk_norm
    from sglang.srt.server_args import set_global_server_args_for_scheduler
    from types import SimpleNamespace
    from sglang.srt.layers.attention.triton_ops.extend_attention import (
        extend_attention_fwd,
    )

    set_global_server_args_for_scheduler(
        SimpleNamespace(
            rl_on_policy_target=None,
            piecewise_cuda_graph_compiler="eager",
        )
    )
    sd = load_file(CKPT, device="cpu")
    conv = DFlashGroupedConv(HIDDEN, BLOCK, taps=2, group_size=16).to(
        device=device, dtype=torch.float16
    )
    with torch.no_grad():
        conv.base_kernel.copy_(
            sd["layers.0.attention_conv.base_kernel"].to(device, dtype=torch.float16)
        )
        conv.kernel_projection.weight.copy_(
            sd["layers.0.attention_conv.kernel_projection.weight"].to(
                device, dtype=torch.float16
            )
        )

    torch.manual_seed(1)
    # Near-zero MASK-like block plus one bonus token.
    hidden = torch.randn(BLOCK, HIDDEN, dtype=torch.float16, device=device) * 0.01
    hidden[1:] *= 0.05
    reports = {}
    prepared, coeff = conv.prepare(hidden)
    reports["conv_prepare"] = _finite_stats(prepared)
    eager = _grouped_conv_impl(
        hidden,
        conv.kernel_projection(hidden).reshape(BLOCK, 2, 2, conv.num_groups)[..., 0, :, :],
        conv.base_kernel[0],
        BLOCK,
        conv.num_groups,
        conv.group_size,
        conv.taps,
    )
    reports["conv_eager"] = _finite_stats(eager)

    ln = RMSNorm(HIDDEN, eps=EPS).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        ln.weight.copy_(sd["layers.0.input_layernorm.weight"].to(device, dtype=torch.float16))
    normed = ln(hidden)
    reports["input_ln"] = _finite_stats(normed)
    prepared_ln, _ = conv.prepare(normed)
    reports["conv_after_ln"] = _finite_stats(prepared_ln)

    # Local TP4 slices of QKV.
    q_w = sd["layers.0.self_attn.q_proj.weight"].to(device, dtype=torch.float16)
    k_w = sd["layers.0.self_attn.k_proj.weight"].to(device, dtype=torch.float16)
    v_w = sd["layers.0.self_attn.v_proj.weight"].to(device, dtype=torch.float16)
    # Column-parallel: first TP rank takes the first shard.
    q_w = q_w[: N_Q * HEAD_DIM]
    k_w = k_w[: N_KV * HEAD_DIM]
    v_w = v_w[: N_KV * HEAD_DIM]
    x = prepared_ln
    q = F.linear(x, q_w)
    k = F.linear(x, k_w)
    v = F.linear(x, v_w)
    reports["q_raw"] = _finite_stats(q)
    reports["k_raw"] = _finite_stats(k)
    q_norm = RMSNorm(HEAD_DIM, eps=EPS).to(device=device, dtype=torch.float16)
    k_norm = RMSNorm(HEAD_DIM, eps=EPS).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        q_norm.weight.copy_(
            sd["layers.0.self_attn.q_norm.weight"].to(device, dtype=torch.float16)
        )
        k_norm.weight.copy_(
            sd["layers.0.self_attn.k_norm.weight"].to(device, dtype=torch.float16)
        )
    qn, kn = apply_qk_norm(
        q, k, q_norm, k_norm, HEAD_DIM, allow_inplace=False
    )
    reports["q_normed"] = _finite_stats(qn)
    reports["k_normed"] = _finite_stats(kn)
    rope = get_rope(
        HEAD_DIM,
        rotary_dim=HEAD_DIM,
        max_position=8192,
        base=10000000.0,
        is_neox_style=True,
    ).to(device)
    positions = torch.arange(PREFIX, PREFIX + BLOCK, dtype=torch.int64, device=device)
    qn, kn = rope(positions, qn, kn)
    reports["q_rope"] = _finite_stats(qn)
    reports["k_rope"] = _finite_stats(kn)

    q3 = qn.view(BLOCK, N_Q, HEAD_DIM).contiguous()
    k3 = kn.view(BLOCK, N_KV, HEAD_DIM).contiguous()
    v3 = v.view(BLOCK, N_KV, HEAD_DIM).contiguous()
    k_buf = torch.randn(PREFIX + 16, N_KV, HEAD_DIM, dtype=torch.float16, device=device)
    v_buf = torch.randn_like(k_buf)
    o = torch.empty_like(q3)
    extend_attention_fwd(
        q3,
        k3,
        v3,
        o,
        k_buf,
        v_buf,
        torch.tensor([0, BLOCK], dtype=torch.int32, device=device),
        torch.tensor([0, PREFIX], dtype=torch.int32, device=device),
        torch.arange(PREFIX, dtype=torch.int64, device=device),
        None,
        False,
        None,
        BLOCK,
        1.0,
        1.0,
        sm_scale=HEAD_DIM**-0.5,
        sliding_window_size=W,
    )
    reports["attn_bidir_swa"] = _finite_stats(o)
    o2 = torch.empty_like(q3)
    extend_attention_fwd(
        q3,
        k3,
        v3,
        o2,
        k_buf,
        v_buf,
        torch.tensor([0, BLOCK], dtype=torch.int32, device=device),
        torch.tensor([0, PREFIX], dtype=torch.int32, device=device),
        torch.arange(PREFIX, dtype=torch.int64, device=device),
        None,
        False,
        None,
        BLOCK,
        1.0,
        1.0,
        sm_scale=HEAD_DIM**-0.5,
        sliding_window_size=-1,
    )
    reports["attn_bidir_full"] = _finite_stats(o2)
    o_w = sd["layers.0.self_attn.o_proj.weight"].to(device, dtype=torch.float16)
    o_w0 = o_w[:, : N_Q * HEAD_DIM]
    attn_hidden = F.linear(o.reshape(BLOCK, N_Q * HEAD_DIM), o_w0)
    reports["o_proj_local"] = _finite_stats(attn_hidden)
    try:
        finished = conv.finish(attn_hidden, coeff)
        reports["conv_finish"] = _finite_stats(finished)
    except Exception as e:
        reports["conv_finish"] = {"error": f"{type(e).__name__}: {e}"}
    return reports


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
                "capability": torch.cuda.get_device_capability(0),
            }
        )
    )
    print("TRITON", json.dumps(probe_triton_extend(device), indent=2))
    print("LAYER0", json.dumps(probe_conv_and_layer(device), indent=2))
    print("MEM_MB", round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
