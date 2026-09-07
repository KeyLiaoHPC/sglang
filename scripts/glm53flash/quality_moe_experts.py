#!/usr/bin/env python3
"""Replay layer-3 MoE expert GEMM (eager FP32) against quality dumps.

Does not call Triton fused MoE. Uses dump topk ids; also recomputes
DeepSeek noaux_tc grouped top-8 from the gate for a router check.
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
    swiglu_eager,
)

DUMP_DIR = Path("/tmp/glm53_quality_layers")
TP = 16
LAYER = 3
PREFIX = f"model.language_model.layers.{LAYER}.mlp"
N_ROUTED = 288
SHARED_ID = 288
TOPK = 8
SCALE = 2.5
LIMIT = 10.0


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
        "l2_a": float(a.float().norm()),
        "l2_b": float(b.float().norm()),
    }


def load_layer3(dump_dir: Path) -> dict[int, dict]:
    out = {}
    for path in sorted(dump_dir.glob("rank*_layer3.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        out[int(obj["meta"]["rank"])] = obj
    return out


def grouped_topk_sigmoid(
    hidden: torch.Tensor,
    gate_w: torch.Tensor,
    bias: torch.Tensor,
    n_group: int,
    topk_group: int,
    top_k: int,
    norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek noaux_tc: sigmoid(xW) then +bias for ranking; weights from sigmoid."""
    logits = F.linear(hidden.float(), gate_w.float())
    scores = torch.sigmoid(logits)
    choice = scores + bias.float().reshape(1, -1)
    tlen, n_exp = scores.shape
    if n_group <= 1:
        _, idx = choice.topk(top_k, dim=-1)
    else:
        group = n_exp // n_group
        grouped = choice.view(tlen, n_group, group)
        group_score = grouped.amax(dim=-1)
        _, group_idx = group_score.topk(topk_group, dim=-1)
        mask = torch.zeros(tlen, n_group, dtype=torch.bool)
        mask.scatter_(1, group_idx, True)
        masked = grouped.masked_fill(~mask.unsqueeze(-1), torch.finfo(choice.dtype).min)
        _, idx = masked.view(tlen, n_exp).topk(top_k, dim=-1)
    w = torch.gather(scores, 1, idx)
    if norm:
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return idx.to(torch.int64), w


def expert_names(eid: int) -> list[str]:
    if eid == SHARED_ID:
        base = f"{PREFIX}.shared_experts"
    else:
        base = f"{PREFIX}.experts.{eid}"
    names = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        names.append(f"{base}.{proj}.weight")
        names.append(f"{base}.{proj}.weight_scale_inv")
    return names


def load_expert(eid: int, cache: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if eid in cache:
        return cache[eid]
    t = load_tensors(expert_names(eid), device="cpu")
    if eid == SHARED_ID:
        base = f"{PREFIX}.shared_experts"
    else:
        base = f"{PREFIX}.experts.{eid}"
    gate = dequant_fp16(t[f"{base}.gate_proj.weight"], t[f"{base}.gate_proj.weight_scale_inv"]).float()
    up = dequant_fp16(t[f"{base}.up_proj.weight"], t[f"{base}.up_proj.weight_scale_inv"]).float()
    down = dequant_fp16(t[f"{base}.down_proj.weight"], t[f"{base}.down_proj.weight_scale_inv"]).float()
    cache[eid] = (gate, up, down)
    return cache[eid]


def expert_fwd(x: torch.Tensor, pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    gate, up, down = pack
    y = torch.cat([F.linear(x, gate), F.linear(x, up)], dim=-1)
    return F.linear(swiglu_eager(y, LIMIT), down)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=str(DUMP_DIR))
    parser.add_argument("--json-out", default="/tmp/glm53_quality_moe_experts.json")
    args = parser.parse_args()
    dumps = load_layer3(Path(args.dump_dir))
    if 0 not in dumps:
        print("no rank0 layer3 dump")
        return 2
    cfg = load_text_config()
    x = dumps[0]["tensors"]["mlp_in"].float()
    dump_out = dumps[0]["tensors"]["mlp_out"].float()
    dump_ids = dumps[0]["tensors"]["moe_topk_ids_global"].long()
    print("mlp_in", tuple(x.shape), "mlp_out", tuple(dump_out.shape), "ids", tuple(dump_ids.shape))
    print("dump ids\n", dump_ids.tolist())

    gate = load_tensors(
        [f"{PREFIX}.gate.weight", f"{PREFIX}.gate.e_score_correction_bias"],
        device="cpu",
    )
    gw = gate[f"{PREFIX}.gate.weight"]
    bias = gate[f"{PREFIX}.gate.e_score_correction_bias"]
    print("gate", tuple(gw.shape), gw.dtype, "bias", tuple(bias.shape), bias.dtype)

    rec_ids, rec_w = grouped_topk_sigmoid(
        x,
        gw,
        bias,
        int(cfg.get("n_group", 1)),
        int(cfg.get("topk_group", 1)),
        int(cfg.get("num_experts_per_tok", TOPK)),
        bool(cfg.get("norm_topk_prob", True)),
    )
    dump_routed = dump_ids[:, :TOPK]
    rec_sorted, _ = rec_ids.sort(dim=-1)
    dump_sorted, _ = dump_routed.sort(dim=-1)
    ids_match = bool((rec_sorted == dump_sorted).all().item())
    print("recomputed routed ids match dump (order-insensitive)", ids_match)
    if not ids_match:
        print("rec", rec_ids.tolist())
        print("dump", dump_routed.tolist())

    cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    unique = sorted({int(i) for i in dump_ids.reshape(-1).tolist()})
    print("unique experts", unique)
    for eid in unique:
        load_expert(eid, cache)
    eg, eu, ed = cache[unique[0]]
    print("expert0_in_list", unique[0], "gate", tuple(eg.shape), "up", tuple(eu.shape), "down", tuple(ed.shape))

    routed_scale = float(cfg.get("routed_scaling_factor", SCALE))
    scores_all = torch.sigmoid(F.linear(x, gw.float()))
    routed_only = torch.zeros_like(x)
    shared_only = torch.zeros_like(x)
    acc = torch.zeros_like(x)
    for t in range(x.shape[0]):
        xt = x[t : t + 1]
        ids_t = dump_ids[t].tolist()
        routed = [int(i) for i in ids_t if int(i) < SHARED_ID]
        w_raw = scores_all[t, torch.tensor(routed, dtype=torch.long)]
        w_n = w_raw / w_raw.sum().clamp_min(1e-20)
        row_r = torch.zeros_like(xt)
        for eid, ww in zip(routed, w_n.tolist()):
            row_r = row_r + float(ww) * expert_fwd(xt, cache[eid])
        row_s = expert_fwd(xt, cache[SHARED_ID]) if SHARED_ID in ids_t else torch.zeros_like(xt)
        routed_only[t] = row_r.squeeze(0)
        shared_only[t] = row_s.squeeze(0)
        acc[t] = (row_r * routed_scale + row_s).squeeze(0)

    variants = {
        "routed_x2.5_plus_shared": acc,
        "routed_plus_shared": routed_only + shared_only,
        "routed_x2.5_plus_16shared": routed_only * routed_scale + shared_only * 16,
        "shared_only": shared_only,
        "routed_x2.5": routed_only * routed_scale,
    }
    print("mlp_in_l2", float(x.norm()), "dump_mlp_out_l2", float(dump_out.norm()),
          "dump_mlp_out_absmax", float(dump_out.abs().max()),
          "mlp_in_absmax", float(x.abs().max()))
    for name, ten in variants.items():
        scv = _score(name, ten, dump_out)
        print(f"  variant {name}: cos={scv['cosine']:.6f} l2={scv['l2_a']:.6g} max_abs={scv.get('max_abs_diff')}")

    sc_intended = _score("intended_1x_shared", acc, dump_out)
    sc_16x = _score("counter_16x_shared", variants["routed_x2.5_plus_16shared"], dump_out)
    print(
        f"  {'PASS' if sc_intended['ok'] else 'FAIL'} intended 1*shared+2.5*routed "
        f"cos={sc_intended['cosine']} l2={sc_intended.get('l2_a')} dump_l2={sc_intended.get('l2_b')}"
    )
    print(
        f"  {'PASS' if sc_16x['ok'] else 'FAIL'} counterexample 16*shared+2.5*routed "
        f"cos={sc_16x['cosine']}"
    )

    dump_w = dumps[0]["tensors"].get("moe_topk_weights")
    weights_info = None
    if dump_w is not None:
        dw = dump_w.float()
        weights_info = {
            "shape": list(dw.shape),
            "shared_col_mean": float(dw[:, -1].mean()) if dw.shape[-1] else None,
            "routed_sum_mean": float(dw[:, :-1].sum(dim=-1).mean()) if dw.shape[-1] > 1 else None,
        }
        print("dump topk_weights", weights_info)

    align = []
    for rank, obj in sorted(dumps.items()):
        if "mlp_out" not in obj["tensors"]:
            continue
        align.append(_score(f"r{rank}_mlp_out_vs_r0", obj["tensors"]["mlp_out"], dump_out))
        align.append(
            _score(
                f"r{rank}_ids_vs_r0",
                obj["tensors"]["moe_topk_ids_global"].float(),
                dump_ids.float(),
            )
        )

    out = {
        "ok": bool(sc_intended["ok"]),
        "serving_matches_1x_shared": sc_intended["ok"],
        "counter_16x_shared_ok": sc_16x["ok"],
        "score_intended_1x": sc_intended,
        "score_counter_16x": sc_16x,
        "dump_topk_weights": weights_info,
        "ids_match_recompute": ids_match,
        "routed_scaling_factor": routed_scale,
        "unique_experts": unique,
        "dump_ids": dump_ids.tolist(),
        "rec_ids": rec_ids.tolist(),
        "gate_shape": list(gw.shape),
        "gate_dtype": str(gw.dtype),
        "n_ranks": len(dumps),
        "mlp_out_rank_align_worst": max((a["max_abs_diff"] for a in align if "mlp_out" in a["name"]), default=None),
        "ids_rank_align_worst": max((a["max_abs_diff"] for a in align if "ids" in a["name"]), default=None),
    }
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.json_out, "ok", out["ok"])
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
