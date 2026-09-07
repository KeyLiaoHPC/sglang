#!/usr/bin/env python3
"""Replay layer-3 dense MLA (no RoPE) against quality dumps.

GLM-5.3-Flash text_config has qk_rope_head_dim=0, so serving skip_rope=True
is the matching path. CPU only; does not touch the server.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import (
    COS_BAR,
    cosine,
    dequant_fp16,
    finite_ok,
    load_tensors,
    load_text_config,
)

DUMP_DIR = Path("/tmp/glm53_quality_layers")
TP = 16
PREFIX = "model.language_model.layers.3.self_attn"


def _score(name: str, a: torch.Tensor, b: torch.Tensor) -> dict:
    if a.shape != b.shape:
        return {
            "name": name,
            "ok": False,
            "cosine": float("nan"),
            "finite": finite_ok(a) and finite_ok(b),
            "max_abs_diff": float("nan"),
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
        }
    cos = cosine(a, b)
    return {
        "name": name,
        "ok": finite_ok(a) and finite_ok(b) and cos >= COS_BAR,
        "cosine": cos,
        "finite": finite_ok(a) and finite_ok(b),
        "max_abs_diff": float((a.float() - b.float()).abs().max().item()),
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "l2_a": float(a.float().norm()),
        "l2_b": float(b.float().norm()),
    }


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * weight.float()


def causal_mha(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """q/k/v: [T, H, D]. Causal SDPA in FP32."""
    tlen = q.shape[0]
    scores = torch.einsum("thd,shd->hts", q.float(), k.float()) * scale
    causal = torch.ones(tlen, tlen, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(causal, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    return torch.einsum("hts,shd->thd", attn, v.float())


def load_layer3(dump_dir: Path) -> dict[int, dict]:
    out = {}
    for path in sorted(dump_dir.glob("rank*_layer3.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        out[int(obj["meta"]["rank"])] = obj
    return out


def load_mla_weights() -> dict[str, torch.Tensor]:
    names = [
        f"{PREFIX}.q_a_proj.weight",
        f"{PREFIX}.q_a_proj.weight_scale_inv",
        f"{PREFIX}.q_a_layernorm.weight",
        f"{PREFIX}.q_b_proj.weight",
        f"{PREFIX}.q_b_proj.weight_scale_inv",
        f"{PREFIX}.kv_a_proj_with_mqa.weight",
        f"{PREFIX}.kv_a_proj_with_mqa.weight_scale_inv",
        f"{PREFIX}.kv_a_layernorm.weight",
        f"{PREFIX}.kv_b_proj.weight",
        f"{PREFIX}.o_proj.weight",
        f"{PREFIX}.o_proj.weight_scale_inv",
    ]
    return load_tensors(names, device="cpu")


def replay_mla(dumps: dict[int, dict], cfg: dict) -> dict:
    n_heads = int(cfg.get("num_attention_heads", 64))
    q_lora = int(cfg.get("q_lora_rank", 1536))
    kv_lora = int(cfg.get("kv_lora_rank", 512))
    qk_nope = int(cfg.get("qk_nope_head_dim", 256))
    qk_rope = int(cfg.get("qk_rope_head_dim", 0))
    v_dim = int(cfg.get("v_head_dim", 256))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    qk_dim = qk_nope + qk_rope
    local_heads = n_heads // TP
    scale = qk_dim**-0.5
    w = load_mla_weights()
    info = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in w.items()}

    w_qa = dequant_fp16(
        w[f"{PREFIX}.q_a_proj.weight"], w[f"{PREFIX}.q_a_proj.weight_scale_inv"]
    ).float()
    w_kva = dequant_fp16(
        w[f"{PREFIX}.kv_a_proj_with_mqa.weight"],
        w[f"{PREFIX}.kv_a_proj_with_mqa.weight_scale_inv"],
    ).float()
    w_qb = dequant_fp16(
        w[f"{PREFIX}.q_b_proj.weight"], w[f"{PREFIX}.q_b_proj.weight_scale_inv"]
    ).float()
    w_kvb = w[f"{PREFIX}.kv_b_proj.weight"].float()
    w_o = dequant_fp16(
        w[f"{PREFIX}.o_proj.weight"], w[f"{PREFIX}.o_proj.weight_scale_inv"]
    ).float()
    ln_q = w[f"{PREFIX}.q_a_layernorm.weight"]
    ln_kv = w[f"{PREFIX}.kv_a_layernorm.weight"]

    x0 = dumps[0]["tensors"]["attn_in"].float()
    q_lora_h = rmsnorm(F.linear(x0, w_qa), ln_q, eps)
    kv_a = rmsnorm(F.linear(x0, w_kva), ln_kv, eps)
    if kv_a.shape[-1] != kv_lora + qk_rope:
        return {
            "ok": False,
            "error": f"kv_a last dim {kv_a.shape[-1]} != {kv_lora + qk_rope}",
            "weight_info": info,
        }
    kv_c = kv_a[..., :kv_lora]
    k_pe = kv_a[..., kv_lora:]
    q_full = F.linear(q_lora_h, w_qb).view(-1, n_heads, qk_dim)
    kv_full = F.linear(kv_c, w_kvb).view(-1, n_heads, qk_nope + v_dim)
    k_nope = kv_full[..., :qk_nope]
    v_full = kv_full[..., qk_nope:]
    if qk_rope == 0:
        k_full = k_nope
    else:
        k_full = torch.cat(
            [k_nope, k_pe.unsqueeze(1).expand(-1, n_heads, -1)], dim=-1
        )

    per_rank = []
    all_ok = True
    for rank in sorted(dumps):
        t = dumps[rank]["tensors"]
        if "attn_in" not in t or "attn_out_pre_allreduce" not in t:
            per_rank.append({"rank": rank, "ok": False, "error": "missing attn tensors"})
            all_ok = False
            continue
        sl_q = slice(rank * local_heads, (rank + 1) * local_heads)
        q = q_full[:, sl_q]
        k = k_full[:, sl_q]
        v = v_full[:, sl_q]
        ctx = causal_mha(q, k, v, scale)
        flat = ctx.reshape(ctx.shape[0], local_heads * v_dim)
        o_sl = slice(rank * local_heads * v_dim, (rank + 1) * local_heads * v_dim)
        ref = F.linear(flat, w_o[:, o_sl])
        dump = t["attn_out_pre_allreduce"].float()
        sc = _score(f"r{rank}_attn_out", ref, dump)
        align_in = _score(f"r{rank}_attn_in", t["attn_in"].float(), x0)
        row = {
            "rank": rank,
            "ok": sc["ok"],
            "score": sc,
            "attn_in_vs_r0": align_in,
            "q_l2": float(q.float().norm()),
            "k_l2": float(k.float().norm()),
            "v_l2": float(v.float().norm()),
        }
        per_rank.append(row)
        all_ok = all_ok and sc["ok"]
        print(
            f"  {'PASS' if sc['ok'] else 'FAIL'} rank{rank} "
            f"cos={sc['cosine']} max_abs={sc['max_abs_diff']} "
            f"ref_l2={sc['l2_a']} dump_l2={sc['l2_b']}"
        )

    return {
        "ok": all_ok,
        "qk_rope_head_dim": qk_rope,
        "qk_nope_head_dim": qk_nope,
        "v_head_dim": v_dim,
        "scale": scale,
        "rope_applied": False,
        "weight_info": info,
        "q_lora_l2": float(q_lora_h.norm()),
        "kv_a_l2": float(kv_a.norm()),
        "per_rank": per_rank,
        "worst_cosine": min(
            (r["score"]["cosine"] for r in per_rank if r.get("score")),
            default=None,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=str(DUMP_DIR))
    parser.add_argument("--json-out", default="/tmp/glm53_quality_mla_real.json")
    args = parser.parse_args()
    dumps = load_layer3(Path(args.dump_dir))
    if len(dumps) != TP:
        print("expected", TP, "layer3 dumps, got", len(dumps))
        Path(args.json_out).write_text(json.dumps({"ok": False, "error": "dump count"}, indent=2))
        return 2
    cfg = load_text_config()
    print("qk_rope_head_dim", cfg.get("qk_rope_head_dim"), "q_lora", cfg.get("q_lora_rank"))
    print("dump keys", sorted(dumps[0]["tensors"]))
    out = replay_mla(dumps, cfg)
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.json_out, "ok", out.get("ok"))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
