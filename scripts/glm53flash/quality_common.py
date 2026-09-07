#!/usr/bin/env python3
"""Shared helpers for GLM-5.3-Flash quality checks on Machine A."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch

CKPT = Path("/mnt/nvme/13-AIModel/GLM-5.3-Flash")
COS_BAR = 1.0 - 1e-3
BLOCK = 128


def load_text_config(ckpt: Path = CKPT) -> dict:
    cfg = json.loads((ckpt / "config.json").read_text())
    text = dict(cfg.get("text_config") or {})
    text.setdefault("vocab_size", 154880)
    text.setdefault("hidden_size", 4096)
    text.setdefault("intermediate_size", 12288)
    text.setdefault("moe_intermediate_size", 2048)
    text.setdefault("n_routed_experts", 288)
    text.setdefault("num_experts_per_tok", 8)
    text.setdefault("n_shared_experts", 1)
    text.setdefault("routed_scaling_factor", 2.5)
    text.setdefault("first_k_dense_replace", 3)
    text.setdefault("swiglu_limit", 10.0)
    text.setdefault("hc_mult", 4)
    text.setdefault("hc_sinkhorn_iters", 20)
    text.setdefault("hc_eps", 1e-6)
    text.setdefault("linear_num_heads", 64)
    text.setdefault("linear_head_dim", 128)
    text.setdefault("kv_lora_rank", 512)
    text.setdefault("num_attention_heads", 64)
    return text


def load_weight_map(ckpt: Path = CKPT) -> dict[str, str]:
    idx = json.loads((ckpt / "model.safetensors.index.json").read_text())
    return idx["weight_map"]


def resolve_key(weight_map: dict[str, str], *candidates: str) -> str:
    for key in candidates:
        if key in weight_map:
            return key
    raise KeyError(f"none of {candidates} in checkpoint")


def load_tensors(names: Iterable[str], ckpt: Path = CKPT, device="cpu"):
    from safetensors import safe_open

    weight_map = load_weight_map(ckpt)
    resolved = {}
    shards: dict[str, list[str]] = {}
    for name in names:
        key = resolve_key(weight_map, name, name.replace("model.", "model.language_model."))
        resolved[name] = key
        shards.setdefault(weight_map[key], []).append(name)
    out = {}
    for shard, keys in shards.items():
        path = ckpt / shard
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for name in keys:
                out[name] = f.get_tensor(resolved[name])
    if str(device) != "cpu":
        out = {k: v.to(device) for k, v in out.items()}
    return out


def dequant_fp16(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    bn = bk = BLOCK
    n_pad = (n + bn - 1) // bn * bn
    k_pad = (k + bk - 1) // bk * bk
    padded = torch.zeros(n_pad, k_pad, device=q.device, dtype=torch.float32)
    padded[:n, :k] = q.float()
    blocks = padded.view(n_pad // bn, bn, k_pad // bk, bk)
    if scale.ndim != 2:
        raise ValueError(f"expected 2-D block scale, got {tuple(scale.shape)}")
    deq = blocks * scale.to(torch.float32)[:, None, :, None]
    deq = deq.reshape(n_pad // bn, bn, k_pad).reshape(n_pad, k_pad)
    return deq[:n, :k].to(torch.float16)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    denom = a.norm() * b.norm()
    if float(denom) == 0:
        return 1.0 if float(a.norm() + b.norm()) == 0 else 0.0
    return float((a * b).sum() / denom)


def finite_ok(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t.float()).all().item())


def swiglu_eager(y: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = torch.chunk(y, 2, dim=-1)
    gate = torch.clamp(gate, max=limit)
    up = torch.clamp(up, min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up
