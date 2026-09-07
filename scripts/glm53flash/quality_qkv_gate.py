#!/usr/bin/env python3
"""Replay unfused KDA QKV/gate and embed against 16-GPU quality dumps.

Reads /tmp/glm53_quality_layers/rank{R}_layer0.pt and checkpoint BF16
q/k/v/b/f/g plus embed_tokens. No serving kernels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import COS_BAR, CKPT, cosine, finite_ok, load_tensors

DUMP_DIR = Path("/tmp/glm53_quality_layers")
TP = 16
HEAD_DIM = 128
N_HEADS = 64
LOCAL_HEADS = N_HEADS // TP  # 4
QKV_LOCAL = LOCAL_HEADS * HEAD_DIM  # 512


def load_layer0_dumps(dump_dir: Path) -> dict[int, dict]:
    out = {}
    for path in sorted(dump_dir.glob("rank*_layer0.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        out[int(obj["meta"]["rank"])] = obj
    return out


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x.float(), weight.float())


def _score(name: str, a: torch.Tensor, b: torch.Tensor) -> dict:
    cos = cosine(a, b)
    ok = finite_ok(a) and finite_ok(b) and cos >= COS_BAR
    return {
        "name": name,
        "ok": ok,
        "cosine": cos,
        "finite": finite_ok(a) and finite_ok(b),
        "max_abs_diff": float((a.float() - b.float()).abs().max().item()),
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
    }


def replay_qkv_gate(dumps: dict[int, dict]) -> dict:
    prefix = "model.language_model.layers.0.self_attn"
    weights = load_tensors(
        [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
            f"{prefix}.b_proj.weight",
            f"{prefix}.f_a_proj.weight",
            f"{prefix}.f_b_proj.weight",
            f"{prefix}.g_a_proj.weight",
            f"{prefix}.g_b_proj.weight",
        ],
        device="cpu",
    )
    wq = weights[f"{prefix}.q_proj.weight"]
    wk = weights[f"{prefix}.k_proj.weight"]
    wv = weights[f"{prefix}.v_proj.weight"]
    wb = weights[f"{prefix}.b_proj.weight"]
    wfa = weights[f"{prefix}.f_a_proj.weight"]
    wfb = weights[f"{prefix}.f_b_proj.weight"]
    wga = weights[f"{prefix}.g_a_proj.weight"]
    wgb = weights[f"{prefix}.g_b_proj.weight"]

    x0 = dumps[0]["tensors"]["attn_in"]
    q_full = _linear(x0, wq)
    k_full = _linear(x0, wk)
    v_full = _linear(x0, wv)
    b_full = _linear(x0, wb)
    f_full = _linear(_linear(x0, wfa), wfb)
    g_full = _linear(_linear(x0, wga), wgb)

    per_rank = []
    qs, ks, vs, betas, fgs, ggs = [], [], [], [], [], []
    all_ok = True
    for rank in range(TP):
        if rank not in dumps:
            all_ok = False
            per_rank.append({"rank": rank, "missing": True})
            continue
        x = dumps[rank]["tensors"]["attn_in"]
        mixed = dumps[rank]["tensors"]["mixed_qkv"]
        beta = dumps[rank]["tensors"]["beta"]
        fg = dumps[rank]["tensors"]["forget_gate"]
        gg = dumps[rank]["tensors"]["g_proj_states"]
        sl = slice(rank * QKV_LOCAL, (rank + 1) * QKV_LOCAL)
        sl_b = slice(rank * LOCAL_HEADS, (rank + 1) * LOCAL_HEADS)
        q = _linear(x, wq[sl])
        k = _linear(x, wk[sl])
        v = _linear(x, wv[sl])
        ref_mixed = torch.cat([q, k, v], dim=-1)
        ref_beta = _linear(x, wb[sl_b])
        ref_fg = _linear(_linear(x, wfa), wfb[sl])
        ref_gg = _linear(_linear(x, wga), wgb[sl])
        rows = [
            _score(f"r{rank}_mixed_qkv", ref_mixed, mixed),
            _score(f"r{rank}_beta", ref_beta, beta),
            _score(f"r{rank}_forget_gate", ref_fg, fg),
            _score(f"r{rank}_g_proj", ref_gg, gg),
        ]
        ok = all(r["ok"] for r in rows)
        all_ok = all_ok and ok
        per_rank.append({"rank": rank, "ok": ok, "rows": rows})
        qs.append(mixed[:, :QKV_LOCAL])
        ks.append(mixed[:, QKV_LOCAL : 2 * QKV_LOCAL])
        vs.append(mixed[:, 2 * QKV_LOCAL :])
        betas.append(beta)
        fgs.append(fg)
        ggs.append(gg)

    cat_q = torch.cat(qs, dim=-1)
    cat_k = torch.cat(ks, dim=-1)
    cat_v = torch.cat(vs, dim=-1)
    packed = [
        _score("cat_q_vs_full", cat_q, q_full),
        _score("cat_k_vs_full", cat_k, k_full),
        _score("cat_v_vs_full", cat_v, v_full),
        _score("cat_beta_vs_full", torch.cat(betas, dim=-1), b_full),
        _score("cat_fg_vs_full", torch.cat(fgs, dim=-1), f_full),
        _score("cat_g_vs_full", torch.cat(ggs, dim=-1), g_full),
        _score("attn_in_rank1_vs_0", dumps[1]["tensors"]["attn_in"], x0),
    ]
    packed_ok = all(r["ok"] for r in packed)
    return {
        "weight_dtype": str(wq.dtype),
        "weight_shapes": {k: list(v.shape) for k, v in weights.items()},
        "per_rank_ok": all_ok,
        "packed_ok": packed_ok,
        "ok": all_ok and packed_ok,
        "packed": packed,
        "per_rank_head": per_rank[:2] + per_rank[-1:],
    }


def replay_embed(dumps: dict[int, dict]) -> dict:
    tensors = load_tensors(["model.language_model.embed_tokens.weight"], device="cpu")
    embed = tensors["model.language_model.embed_tokens.weight"]
    ids = dumps[0]["meta"].get("input_ids_head")
    if not ids:
        return {"ok": False, "error": "no input_ids_head"}
    ids_t = torch.tensor(ids, dtype=torch.long)
    ref = embed.index_select(0, ids_t).float()
    rows = []
    worst = 0.0
    for rank, obj in sorted(dumps.items()):
        layer_in = obj["tensors"]["layer_in"]
        sc = _score(f"r{rank}_layer_in", ref, layer_in)
        rows.append(sc)
        worst = max(worst, sc["max_abs_diff"])
    r0 = dumps[0]["tensors"]["layer_in"]
    align = []
    for rank, obj in sorted(dumps.items()):
        align.append(
            _score(f"r{rank}_vs_r0", obj["tensors"]["layer_in"], r0)
        )
    ok = all(r["ok"] for r in rows) and all(a["ok"] for a in align)
    return {
        "ok": ok,
        "ids": ids,
        "embed_dtype": str(embed.dtype),
        "embed_shape": list(embed.shape),
        "worst_vs_table": worst,
        "vs_table_rank0": rows[0],
        "rank_align_worst": max(a["max_abs_diff"] for a in align),
        "n_ranks": len(dumps),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=str(DUMP_DIR))
    parser.add_argument("--json-out", default="/tmp/glm53_quality_qkv_gate.json")
    args = parser.parse_args()
    dumps = load_layer0_dumps(Path(args.dump_dir))
    if len(dumps) != TP:
        raise SystemExit(f"expected {TP} layer0 dumps, got {len(dumps)}")
    qkv = replay_qkv_gate(dumps)
    emb = replay_embed(dumps)
    out = {
        "qkv_gate": qkv,
        "embed": emb,
        "stop_before_mlp": not (qkv["ok"] and emb["ok"]),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.json_out)
    if not qkv["ok"]:
        raise SystemExit("QKV/gate replay failed")
    if not emb["ok"]:
        raise SystemExit("embed replay failed")


if __name__ == "__main__":
    main()
