#!/usr/bin/env python3
"""Isolated fused-KV vs sequential vs attention_conv.prepare probe.

Uses the DFlash2 checkpoint on one idle GPU. Does not start a server.
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


CKPT = "/mnt/nvme/13-AIModel/Qwen3.8-27B-DFlash2_z-lab/model.safetensors"
HIDDEN = 5120
HEAD_DIM = 128
N_KV = 8
N_Q = 32
BLOCK = 8
CTX = 32
EPS = 1e-6


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float()
    b = b.float()
    denom = a.norm().clamp_min(1e-8)
    return float((a - b).norm().item() / denom.item())


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())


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
            }
        )
    )
    sd = load_file(CKPT, device="cpu")

    sys.path.insert(0, "/mnt/nvme/hpckey/01-App/sglang-v100/sglang-V100/python")
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.models.dflash import DFlashGroupedConv
    from sglang.srt.server_args import set_global_server_args_for_scheduler
    from sglang.srt.speculative.triton_ops.fused_kv_materialize import (
        FusedKVMaterializeHelper,
    )

    set_global_server_args_for_scheduler(SimpleNamespace(rl_on_policy_target=None))

    torch.manual_seed(0)
    ctx = torch.randn(CTX, HIDDEN, dtype=torch.float16, device=device)
    positions = torch.arange(CTX, dtype=torch.int64, device=device)

    conv = DFlashGroupedConv(HIDDEN, BLOCK, taps=2, group_size=16).to(
        device=device, dtype=torch.float16
    )
    with torch.no_grad():
        conv.base_kernel.copy_(
            sd["layers.0.attention_conv.base_kernel"].to(device=device, dtype=torch.float16)
        )
        conv.kernel_projection.weight.copy_(
            sd["layers.0.attention_conv.kernel_projection.weight"].to(
                device=device, dtype=torch.float16
            )
        )
    prepared, _ = conv.prepare(ctx)
    block8 = ctx[:8]
    prepared8, _ = conv.prepare(block8)

    conv_report = {
        "ctx32_rel_l2_vs_identity": round(_rel_l2(prepared, ctx), 6),
        "ctx32_cos_vs_identity": round(_cosine(prepared, ctx), 6),
        "block8_rel_l2_vs_identity": round(_rel_l2(prepared8, block8), 6),
        "block8_cos_vs_identity": round(_cosine(prepared8, block8), 6),
        "base_kernel_input_tap0_mean": round(
            float(conv.base_kernel[0, 0].float().mean().item()), 6
        ),
        "base_kernel_input_tap1_mean": round(
            float(conv.base_kernel[0, 1].float().mean().item()), 6
        ),
    }
    print("CONV", json.dumps(conv_report, indent=2))

    fake_layers = []
    seq_ks = []
    seq_vs = []
    rope = get_rope(
        HEAD_DIM,
        rotary_dim=HEAD_DIM,
        max_position=8192,
        base=1000000.0,
        is_neox_style=True,
    ).to(device)
    for layer_id in range(5):
        q_w = sd[f"layers.{layer_id}.self_attn.q_proj.weight"].to(
            device=device, dtype=torch.float16
        )
        k_w = sd[f"layers.{layer_id}.self_attn.k_proj.weight"].to(
            device=device, dtype=torch.float16
        )
        v_w = sd[f"layers.{layer_id}.self_attn.v_proj.weight"].to(
            device=device, dtype=torch.float16
        )
        qkv_w = torch.cat([q_w, k_w, v_w], dim=0)
        k_norm_w = sd[f"layers.{layer_id}.self_attn.k_norm.weight"].to(
            device=device, dtype=torch.float16
        )
        k_norm = RMSNorm(HEAD_DIM, eps=EPS).to(device=device, dtype=torch.float16)
        with torch.no_grad():
            k_norm.weight.copy_(k_norm_w)
        attn = SimpleNamespace(
            qkv_proj=SimpleNamespace(weight=qkv_w),
            q_size=N_Q * HEAD_DIM,
            kv_size=N_KV * HEAD_DIM,
            num_kv_heads=N_KV,
            head_dim=HEAD_DIM,
            k_norm=k_norm,
            rotary_emb=rope,
        )
        fake_layers.append(SimpleNamespace(self_attn=attn))
        seq_k = F.linear(ctx, k_w)
        seq_v = F.linear(ctx, v_w)
        seq_k = k_norm(seq_k.reshape(-1, HEAD_DIM)).view_as(seq_k)
        dummy_q = seq_k.new_empty(seq_k.shape)
        _, seq_k = rope(positions, dummy_q, seq_k)
        seq_ks.append(seq_k.view(CTX, N_KV, HEAD_DIM))
        seq_vs.append(seq_v.view(CTX, N_KV, HEAD_DIM))

        conv_k = F.linear(prepared, k_w)
        if layer_id == 0:
            conv_k_rel = _rel_l2(conv_k, F.linear(ctx, k_w))
            conv_report["layer0_k_rel_l2_prepare_vs_raw"] = round(conv_k_rel, 6)
            conv_report["layer0_k_cos_prepare_vs_raw"] = round(
                _cosine(conv_k, F.linear(ctx, k_w)), 6
            )

    helper = FusedKVMaterializeHelper(
        layers=fake_layers,
        rotary_emb=rope,
        num_kv_heads=N_KV,
        head_dim=HEAD_DIM,
        device=device,
        max_position_hint=CTX + 8,
    )
    fused_k = [None] * 5
    fused_v = [None] * 5

    def write_layer_kv(layer_idx, k, v):
        fused_k[layer_idx] = k.detach()
        fused_v[layer_idx] = v.detach()

    helper.materialize(ctx, positions, write_layer_kv)

    fused_report = {}
    for i in range(5):
        fused_report[f"layer{i}_k_cos"] = round(_cosine(fused_k[i], seq_ks[i]), 6)
        fused_report[f"layer{i}_v_cos"] = round(_cosine(fused_v[i], seq_vs[i]), 6)
        fused_report[f"layer{i}_k_rel_l2"] = round(_rel_l2(fused_k[i], seq_ks[i]), 6)
        fused_report[f"layer{i}_v_rel_l2"] = round(_rel_l2(fused_v[i], seq_vs[i]), 6)
        fused_report[f"layer{i}_k_nonzero"] = bool(fused_k[i].float().abs().max() > 0)
        fused_report[f"layer{i}_k_mean"] = round(float(fused_k[i].float().mean().item()), 6)
    print("FUSED_VS_SEQ", json.dumps(fused_report, indent=2))
    print("CONV_K", json.dumps({k: conv_report[k] for k in conv_report if "layer0" in k or k.startswith("block") or k.startswith("ctx")}, indent=2))

    fc = sd["fc.weight"].to(device=device, dtype=torch.float16)
    hn = RMSNorm(HIDDEN, eps=EPS).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        hn.weight.copy_(sd["hidden_norm.weight"].to(device=device, dtype=torch.float16))
    aux = torch.randn(CTX, 5 * HIDDEN, dtype=torch.float16, device=device)
    projected = hn(F.linear(aux, fc))
    kv_probe = {
        "fc_in": int(fc.shape[1]),
        "fc_out": int(fc.shape[0]),
        "projected_nonzero": bool(projected.float().abs().max() > 0),
        "projected_std": round(float(projected.float().std().item()), 6),
        "aux_expected_layers": [5, 19, 33, 47, 61],
    }
    print("PROJECT", json.dumps(kv_probe, indent=2))
    mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print("MEM_MB", round(mem_mb, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
