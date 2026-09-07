#!/usr/bin/env python3
"""Summarize TP16/EP16 GLM quality dumps and replay MHC on rank0 layer0.

Reads /tmp/glm53_quality_layers/rank{R}_layer{L}.pt written by
SGLANG_GLM53_QUALITY_DUMP=1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

DUMP_DIR = Path("/tmp/glm53_quality_layers")
COS_BAR = 1.0 - 1e-3
N_ROUTED = 288
LOCAL_EXPERTS = 18
HC_MULT = 4
HIDDEN = 4096


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    denom = a.norm() * b.norm()
    if float(denom) == 0:
        return 1.0 if float(a.norm() + b.norm()) == 0 else 0.0
    return float((a * b).sum() / denom)


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def load_dump(path: Path) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj


def collect(dump_dir: Path) -> dict[tuple[int, int], dict]:
    out = {}
    for path in sorted(dump_dir.glob("rank*_layer*.pt")):
        obj = load_dump(path)
        meta = obj["meta"]
        out[(int(meta["rank"]), int(meta["layer_id"]))] = obj
    return out


def rank_agreement(dumps: dict, layer: int, name: str) -> dict:
    keys = sorted(k for k in dumps if k[1] == layer)
    if not keys:
        return {"present": False}
    r0 = dumps[keys[0]]["tensors"].get(name)
    if r0 is None:
        return {"present": False, "name": name}
    diffs = []
    finite = True
    for key in keys:
        t = dumps[key]["tensors"].get(name)
        meta = dumps[key]["meta"]
        finite = finite and bool(meta.get(f"{name}_finite", True))
        if t is None or tuple(t.shape) != tuple(r0.shape):
            diffs.append({"rank": key[0], "error": "missing_or_shape"})
            continue
        diffs.append(
            {
                "rank": key[0],
                "max_abs_diff": max_abs_diff(r0, t),
                "cosine": cosine(r0, t),
            }
        )
    worst = max((d.get("max_abs_diff") or 0.0) for d in diffs)
    return {
        "present": True,
        "name": name,
        "shape": list(r0.shape),
        "finite_all_ranks": finite,
        "worst_rank_max_abs_diff": worst,
        "n_ranks": len(keys),
        "per_rank_head": diffs[:4],
    }


def summarize_layer0(dumps: dict) -> dict:
    keys = sorted(k for k in dumps if k[1] == 0)
    if not keys:
        return {"present": False}
    r0 = dumps[keys[0]]
    meta = r0["meta"]
    residual_shape = meta.get("residual_after_split_shape")
    return {
        "present": True,
        "n_ranks": len(keys),
        "input_ids_head": meta.get("input_ids_head"),
        "do_fuse_qkvbfg": meta.get("do_fuse_qkvbfg"),
        "local_num_heads": meta.get("local_num_heads"),
        "head_dim": meta.get("head_dim"),
        "mixed_qkv_shape": meta.get("mixed_qkv_shape"),
        "beta_shape": meta.get("beta_shape"),
        "forget_gate_shape": meta.get("forget_gate_shape"),
        "residual_after_split_shape": residual_shape,
        "residual_ok": residual_shape == [1, HC_MULT * HIDDEN]
        or (
            isinstance(residual_shape, list)
            and len(residual_shape) == 2
            and residual_shape[-1] == HC_MULT * HIDDEN
        ),
        "layer_out_finite": all(
            dumps[k]["meta"].get("layer_out_finite", False) for k in keys
        ),
        "layer_out_norm_rank0": meta.get("layer_out_norm"),
        "hidden_pre_allreduce": rank_agreement(dumps, 0, "hidden_pre_allreduce"),
        "hidden_post_allreduce": rank_agreement(dumps, 0, "hidden_post_allreduce"),
        "layer_out": rank_agreement(dumps, 0, "layer_out"),
        "attn_out_pre_allreduce": rank_agreement(dumps, 0, "attn_out_pre_allreduce"),
    }


def summarize_layer3_ep(dumps: dict) -> dict:
    keys = sorted(k for k in dumps if k[1] == 3)
    if not keys:
        return {"present": False}
    r0 = dumps[keys[0]]
    ids0 = r0["tensors"].get("moe_topk_ids_global")
    if ids0 is None:
        return {
            "present": True,
            "topk_present": False,
            "meta_keys": sorted(r0["meta"].keys())[-20:],
        }
    ids0 = ids0.round().to(torch.long)
    per_rank = []
    for key in keys:
        meta = dumps[key]["meta"]
        ids = dumps[key]["tensors"].get("moe_topk_ids_global")
        if ids is None:
            per_rank.append({"rank": key[0], "missing": True})
            continue
        ids = ids.round().to(torch.long)
        ep = int(meta.get("ep_rank", key[0]))
        lo, hi = ep * LOCAL_EXPERTS, (ep + 1) * LOCAL_EXPERTS
        routed = ids[(ids >= 0) & (ids < N_ROUTED)]
        in_range = int(((ids >= 0) & (ids < N_ROUTED)).sum().item())
        local_hits = int(((ids >= lo) & (ids < hi)).sum().item())
        mapped_neg = int((ids < 0).sum().item())
        per_rank.append(
            {
                "rank": key[0],
                "ep_rank": ep,
                "local_range": [lo, hi],
                "ids": ids.flatten().tolist(),
                "global_in_0_288": in_range,
                "local_hits": local_hits,
                "negative_ids": mapped_neg,
                "max_abs_diff_vs_rank0": float((ids.float() - ids0.float()).abs().max()),
            }
        )
    worst = max(p.get("max_abs_diff_vs_rank0", 0.0) for p in per_rank)
    any_local = any(p.get("local_hits", 0) > 0 for p in per_rank)
    global_ok = all(
        p.get("global_in_0_288", 0) == ids0.numel()
        or p.get("missing")
        for p in per_rank
        if not p.get("missing")
    )
    # Allow shared-expert ids == N_ROUTED (288) if fused.
    extra = ids0[(ids0 < 0) | (ids0 >= N_ROUTED)]
    return {
        "present": True,
        "topk_present": True,
        "rank0_ids": ids0.flatten().tolist(),
        "ids_outside_routed": extra.flatten().tolist(),
        "topk_identical_across_ranks": worst < 0.5,
        "worst_rank_id_diff": worst,
        "some_rank_owns_routed_expert": any_local,
        "all_global_ids_in_vocab": bool(
            ((ids0 >= 0) & (ids0 < N_ROUTED)).all().item()
            or ((ids0 >= 0) & (ids0 <= N_ROUTED)).all().item()
        ),
        "per_rank": per_rank,
        "layer_out": rank_agreement(dumps, 3, "layer_out"),
    }


def replay_mhc_rank0(dumps: dict) -> dict:
    key = (0, 0)
    if key not in dumps:
        return {"present": False}
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quality_common import COS_BAR as _bar
    from quality_common import cosine as qcos
    from quality_common import load_tensors
    from sglang.kernels.ops.layernorm.mhc import hc_expand, hc_post, hc_pre

    del _bar
    tensors = dumps[key]["tensors"]
    layer_in = tensors.get("layer_in")
    residual = tensors.get("residual_after_split")
    h_res = tensors.get("h_res_attn")
    h_post = tensors.get("h_post_attn")
    layer_input = tensors.get("hc_attn_layer_input")
    y = tensors.get("hidden_post_allreduce")
    hc_post_out = tensors.get("hc_post_out")
    if hc_post_out is None:
        hc_post_out = tensors.get("residual_after_hc_post")
    if any(t is None for t in (layer_in, residual, h_res, h_post, y, hc_post_out)):
        return {
            "present": True,
            "missing": [
                n
                for n, t in [
                    ("layer_in", layer_in),
                    ("residual_after_split", residual),
                    ("h_res_attn", h_res),
                    ("h_post_attn", h_post),
                    ("hidden_post_allreduce", y),
                    ("hc_post_out", hc_post_out),
                ]
                if t is None
            ],
        }

    weights = load_tensors(
        [
            "model.language_model.layers.0.hc_attn_fn",
            "model.language_model.layers.0.hc_attn_scale",
            "model.language_model.layers.0.hc_attn_base",
        ],
        device="cpu",
    )
    fn = weights["model.language_model.layers.0.hc_attn_fn"]
    scale = weights["model.language_model.layers.0.hc_attn_scale"]
    base = weights["model.language_model.layers.0.hc_attn_base"]

    expanded = hc_expand(layer_in, HC_MULT)
    expand_cos = cosine(expanded, residual)
    replay_in, replay_h_res, replay_h_post, _ = hc_pre(
        residual,
        fn,
        scale.to(torch.float32),
        base.to(torch.float32),
        hc_mult=HC_MULT,
        rms_eps=1e-5,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        post_mult_value=2.0,
    )
    out = hc_post(y, residual, h_post, h_res, hc_mult=HC_MULT)
    result = {
        "present": True,
        "expand_vs_residual_cosine": expand_cos,
        "expand_ok": expand_cos >= COS_BAR,
        "hc_pre_layer_input_cosine": (
            cosine(replay_in, layer_input) if layer_input is not None else None
        ),
        "h_res_cosine": cosine(replay_h_res, h_res),
        "h_post_cosine": cosine(replay_h_post, h_post),
        "hc_post_cosine": cosine(out, hc_post_out),
        "hc_post_out_shape": list(hc_post_out.shape),
        "hc_post_shape_ok": list(hc_post_out.shape)[-1] == HC_MULT * HIDDEN,
    }
    result["pre_ok"] = (
        result["h_res_cosine"] >= COS_BAR and result["h_post_cosine"] >= COS_BAR
    )
    result["post_ok"] = result["hc_post_cosine"] >= COS_BAR
    result["wrap_ok"] = bool(
        result["expand_ok"] and result["pre_ok"] and result["post_ok"]
    )
    result["qcos_layer_input"] = (
        qcos(replay_in, layer_input) if layer_input is not None else None
    )
    return result


def verdict(layer0: dict, layer3: dict, mhc: dict) -> dict:
    tok_not_cause = True  # filled by caller
    layer0_out = layer0.get("layer_out") or {}
    post_ar = layer0.get("hidden_post_allreduce") or {}
    post_diff = post_ar.get("worst_rank_max_abs_diff")
    if post_diff is None:
        post_diff = 1.0
    layer0_aligned = bool(
        layer0.get("present")
        and post_ar.get("finite_all_ranks")
        and post_diff < 1e-3
        and layer0.get("residual_ok")
        and layer0.get("layer_out_finite")
    )
    layer0_rank_bad = bool(
        layer0.get("present")
        and post_ar.get("present")
        and (post_ar.get("worst_rank_max_abs_diff") or 0.0) >= 1e-3
    )
    ep_bad = False
    ep_reason = None
    if layer3.get("topk_present"):
        if not layer3.get("topk_identical_across_ranks"):
            ep_bad = True
            ep_reason = "topk_ids differ across ranks"
        elif not layer3.get("all_global_ids_in_vocab"):
            ep_bad = True
            ep_reason = "topk_ids outside [0, 288]"
        elif not layer3.get("some_rank_owns_routed_expert"):
            ep_bad = True
            ep_reason = "no rank owns any routed expert for this token"
    mhc_ok = bool(mhc.get("wrap_ok"))
    return {
        "layer0_rank_aligned_finite": layer0_aligned,
        "layer0_post_allreduce_rank_bad": layer0_rank_bad,
        "ep_bad": ep_bad,
        "ep_reason": ep_reason,
        "mhc_wrap_ok": mhc_ok,
        "skip_ep_because_layer0_bad": bool(layer0.get("present") and not layer0_aligned),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=str(DUMP_DIR))
    parser.add_argument("--replay-mhc", action="store_true")
    parser.add_argument("--json-out", default="/tmp/glm53_quality_tp_ep_mhc.json")
    args = parser.parse_args()
    dump_dir = Path(args.dump_dir)
    dumps = collect(dump_dir)
    layer0 = summarize_layer0(dumps)
    layer3 = summarize_layer3_ep(dumps)
    mhc = replay_mhc_rank0(dumps) if args.replay_mhc else {"skipped": True}
    out = {
        "n_dumps": len(dumps),
        "files": [f"rank{r}_layer{l}" for r, l in sorted(dumps)],
        "layer0": layer0,
        "layer3_ep": layer3,
        "mhc_replay": mhc,
        "verdict": verdict(layer0, layer3, mhc if args.replay_mhc else {}),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("wrote", args.json_out)


if __name__ == "__main__":
    main()
