#!/usr/bin/env python3
"""RMS / L2 table for existing GLM-5.3-Flash quality dumps (no server restart)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

DUMP_DIR = Path("/tmp/glm53_quality_layers")
KEYS = [
    "layer_in",
    "attn_in",
    "attn_out_pre_allreduce",
    "hidden_post_allreduce",
    "mlp_in",
    "mlp_out",
    "layer_out",
]


def rms(t: torch.Tensor) -> float:
    n = t.numel()
    if n == 0:
        return 0.0
    return float(t.float().norm() / (n**0.5))


def summarize(path: Path) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    meta = obj["meta"]
    tensors = obj["tensors"]
    rows = {}
    for k in KEYS:
        if k not in tensors:
            continue
        t = tensors[k].float()
        rows[k] = {
            "shape": list(t.shape),
            "l2": float(t.norm()),
            "rms": rms(t),
            "absmax": float(t.abs().max()) if t.numel() else 0.0,
            "finite": bool(torch.isfinite(t).all().item()),
        }
    return {
        "rank": int(meta.get("rank", -1)),
        "layer_id": int(meta.get("layer_id", -1)),
        "is_linear_attn": meta.get("is_linear_attn"),
        "is_moe": meta.get("is_moe"),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=str(DUMP_DIR))
    parser.add_argument("--json-out", default="/tmp/glm53_quality_layer_rms.json")
    args = parser.parse_args()
    dump_dir = Path(args.dump_dir)
    summaries = []
    for path in sorted(dump_dir.glob("rank0_layer*.pt")):
        summaries.append(summarize(path))
    # rank align of layer_out
    align = {}
    for layer in sorted({s["layer_id"] for s in summaries}):
        r0 = torch.load(dump_dir / f"rank0_layer{layer}.pt", map_location="cpu", weights_only=False)
        worst = 0.0
        n = 0
        for p in dump_dir.glob(f"rank*_layer{layer}.pt"):
            obj = torch.load(p, map_location="cpu", weights_only=False)
            if "layer_out" not in obj["tensors"] or "layer_out" not in r0["tensors"]:
                continue
            d = (obj["tensors"]["layer_out"].float() - r0["tensors"]["layer_out"].float()).abs().max()
            worst = max(worst, float(d.item()))
            n += 1
        align[str(layer)] = {"worst_layer_out_max_abs": worst, "n": n}
    out = {
        "rank0": summaries,
        "layer_out_rank_align": align,
        "note": "layers 1-2 not dumped; item4 already explains junk (16x shared expert on EP=16)",
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
