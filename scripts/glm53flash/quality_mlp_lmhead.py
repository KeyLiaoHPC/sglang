#!/usr/bin/env python3
"""Replay layer-0 dense MLP and lm_head against quality dumps."""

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
    swiglu_eager,
)

DUMP_DIR = Path("/tmp/glm53_quality_layers")
TP = 16
LIMIT = 10.0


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


def load_layer0(dump_dir: Path) -> dict[int, dict]:
    out = {}
    for path in sorted(dump_dir.glob("rank*_layer0.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        out[int(obj["meta"]["rank"])] = obj
    return out


def load_final(dump_dir: Path) -> dict[int, dict]:
    out = {}
    for path in sorted(dump_dir.glob("rank*_final.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        out[int(obj["meta"]["rank"])] = obj
    return out


def replay_mlp(dumps: dict[int, dict]) -> dict:
    if "mlp_out" not in dumps[0]["tensors"]:
        return {"ok": False, "error": "mlp_out missing; need dump hook restart"}
    prefix = "model.language_model.layers.0.mlp"
    w = load_tensors(
        [
            f"{prefix}.gate_proj.weight",
            f"{prefix}.gate_proj.weight_scale_inv",
            f"{prefix}.up_proj.weight",
            f"{prefix}.up_proj.weight_scale_inv",
            f"{prefix}.down_proj.weight",
            f"{prefix}.down_proj.weight_scale_inv",
        ],
        device="cpu",
    )
    gate = dequant_fp16(
        w[f"{prefix}.gate_proj.weight"], w[f"{prefix}.gate_proj.weight_scale_inv"]
    ).float()
    up = dequant_fp16(
        w[f"{prefix}.up_proj.weight"], w[f"{prefix}.up_proj.weight_scale_inv"]
    ).float()
    down = dequant_fp16(
        w[f"{prefix}.down_proj.weight"], w[f"{prefix}.down_proj.weight_scale_inv"]
    ).float()
    x = dumps[0]["tensors"]["mlp_in"].float()
    gate_up = torch.cat([F.linear(x, gate), F.linear(x, up)], dim=-1)
    h = swiglu_eager(gate_up, LIMIT)
    ref = F.linear(h, down)
    rows = []
    for rank, obj in sorted(dumps.items()):
        if "mlp_out" not in obj["tensors"]:
            rows.append({"rank": rank, "missing": True, "ok": False})
            continue
        sc = _score(f"r{rank}_mlp_out", ref, obj["tensors"]["mlp_out"])
        sc["rank"] = rank
        rows.append(sc)
    ok = all(r.get("ok") for r in rows)
    return {
        "ok": ok,
        "gate_shape": list(gate.shape),
        "down_shape": list(down.shape),
        "rank0": rows[0],
        "worst_cosine": min(r["cosine"] for r in rows if "cosine" in r),
        "n_ranks": len(rows),
    }


def replay_lm_head(finals: dict[int, dict]) -> dict:
    if not finals:
        return {"ok": False, "error": "no rank*_final.pt"}
    w = load_tensors(["lm_head.weight"], device="cpu")
    head = w["lm_head.weight"].float()
    last = finals[0]["tensors"].get("last_hidden")
    logits = finals[0]["tensors"].get("logits")
    if last is None or logits is None:
        return {
            "ok": False,
            "error": "missing last_hidden or logits",
            "keys": sorted(finals[0]["tensors"].keys()),
            "meta": finals[0]["meta"],
        }
    ref = F.linear(last.float(), head)
    # Serving may return only last-token logits.
    if ref.shape != logits.shape:
        if ref.dim() == 2 and logits.dim() == 2 and ref.shape[-1] == logits.shape[-1]:
            ref_cmp = ref[-logits.shape[0] :]
        else:
            return {
                "ok": False,
                "error": "shape mismatch",
                "ref": list(ref.shape),
                "dump": list(logits.shape),
            }
    else:
        ref_cmp = ref
    sc = _score("logits", ref_cmp, logits)
    argmax_ref = int(ref_cmp[-1].argmax().item()) if ref_cmp.numel() else -1
    argmax_dump = int(logits[-1].argmax().item()) if logits.numel() else -1
    align = []
    for rank, obj in sorted(finals.items()):
        lg = obj["tensors"].get("logits")
        if lg is None:
            continue
        align.append(_score(f"r{rank}_logits_vs_r0", lg, logits))
    last_align = []
    for rank, obj in sorted(finals.items()):
        h = obj["tensors"].get("last_hidden")
        if h is None:
            continue
        last_align.append(_score(f"r{rank}_hidden_vs_r0", h, last))
    return {
        "ok": sc["ok"] and all(a["ok"] for a in align) and all(a["ok"] for a in last_align),
        "logits": sc,
        "argmax_ref": argmax_ref,
        "argmax_dump": argmax_dump,
        "argmax_match": argmax_ref == argmax_dump,
        "head_dtype": str(w["lm_head.weight"].dtype),
        "last_hidden_shape": list(last.shape),
        "logits_shape": list(logits.shape),
        "n_final": len(finals),
        "logits_rank_align_worst": max((a["max_abs_diff"] for a in align), default=None),
        "hidden_rank_align_worst": max(
            (a["max_abs_diff"] for a in last_align), default=None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=str(DUMP_DIR))
    parser.add_argument("--json-out", default="/tmp/glm53_quality_mlp_lmhead.json")
    args = parser.parse_args()
    dump_dir = Path(args.dump_dir)
    layer0 = load_layer0(dump_dir)
    finals = load_final(dump_dir)
    mlp = replay_mlp(layer0) if layer0 else {"ok": False, "error": "no layer0 dumps"}
    head = replay_lm_head(finals)
    out = {"mlp": mlp, "lm_head": head, "ok": bool(mlp.get("ok") and head.get("ok"))}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.json_out)
    if not out["ok"]:
        raise SystemExit("mlp/lm_head replay failed")


if __name__ == "__main__":
    main()
