#!/usr/bin/env python3
"""Replay layer-0 conv → KDA → o_norm → o_proj against quality dumps.

Uses existing /tmp/glm53_quality_layers dumps (warmup T=6 extend). CPU only.
Does not start or kill the server.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import COS_BAR, cosine, finite_ok, load_tensors, load_text_config


def glm_kda_gate(raw_g, A_log, dt_bias, lower_bound=-5.0):
    h, kdim = raw_g.shape[-2], raw_g.shape[-1]
    a = A_log.float().reshape(-1)[:h].view(1, 1, h, 1)
    bias = dt_bias.float().reshape(-1)[: h * kdim].view(1, 1, h, kdim)
    return lower_bound * torch.sigmoid(torch.exp(a) * (raw_g.float() + bias))


def llama_cpp_kda_recurrent(q, k, v, g, beta, eps=1e-6):
    bsz, tlen, n_heads, dim = q.shape
    scale = dim**-0.5
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    if bf.dim() == 4:
        bf = bf.squeeze(-1)
    qf = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + eps)
    kf = kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + eps)
    state = torch.zeros(bsz, n_heads, dim, dim, dtype=torch.float32)
    out = torch.empty(bsz, tlen, n_heads, dim, dtype=torch.float32)
    for n in range(bsz):
        s_h = state[n]
        for ti in range(tlen):
            s_h = s_h * torch.exp(gf[n, ti])[:, None, :]
            kt = kf[n, ti]
            kv = torch.einsum("hvk,hk->hv", s_h, kt)
            delta = (vf[n, ti] - kv) * bf[n, ti][:, None]
            s_h = s_h + delta[:, :, None] * kt[:, None, :]
            out[n, ti] = scale * torch.einsum("hvk,hk->hv", s_h, qf[n, ti])
        state[n] = s_h
    return out, state


def torch_causal_conv1d(x, weight, bias=None, activation="silu"):
    dim, tlen = x.shape
    width = weight.shape[-1]
    x_pad = F.pad(x.unsqueeze(0).float(), (width - 1, 0))
    w = weight.float().unsqueeze(1)
    y = F.conv1d(x_pad, w, bias.float() if bias is not None else None, groups=dim)
    y = y.squeeze(0)
    if activation == "silu":
        y = F.silu(y)
    return y

DUMP_DIR = Path("/tmp/glm53_quality_layers")
TP = 16
HEAD_DIM = 128
N_HEADS = 64
LOCAL_HEADS = N_HEADS // TP
QKV_LOCAL = LOCAL_HEADS * HEAD_DIM  # 512
LOWER_BOUND = -5.0
PREFIX = "model.language_model.layers.0.self_attn"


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
    ok = finite_ok(a) and finite_ok(b) and cos >= COS_BAR
    return {
        "name": name,
        "ok": ok,
        "cosine": cos,
        "finite": finite_ok(a) and finite_ok(b),
        "max_abs_diff": float((a.float() - b.float()).abs().max().item()),
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "l2_a": float(a.float().norm()),
        "l2_b": float(b.float().norm()),
    }


def load_layer0(dump_dir: Path) -> dict[int, dict]:
    out = {}
    for path in sorted(dump_dir.glob("rank*_layer0.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        out[int(obj["meta"]["rank"])] = obj
    return out


def _conv_2d(w: torch.Tensor) -> torch.Tensor:
    """Checkpoint Conv1d is [out, 1, k] or linear-like [out, k]. Serving squeeze(1)."""
    wf = w.float()
    if wf.dim() == 3:
        if wf.shape[1] == 1:
            return wf.squeeze(1)
        raise ValueError(f"unexpected conv weight shape {tuple(wf.shape)}")
    if wf.dim() == 2:
        return wf
    if wf.dim() == 1:
        raise ValueError(f"1-D conv weight {tuple(wf.shape)}")
    raise ValueError(f"unexpected conv weight dim {wf.dim()} shape {tuple(wf.shape)}")


def rms_norm_gated_sigmoid(
    x: torch.Tensor, g: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    gf = g.float()
    if gf.shape != xf.shape:
        gf = gf.reshape(xf.shape)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    y = y * weight.float().reshape(*([1] * (y.dim() - 1)), -1)
    return y * torch.sigmoid(gf)


def load_chain_weights() -> dict[str, torch.Tensor]:
    names = [
        f"{PREFIX}.q_conv1d.weight",
        f"{PREFIX}.k_conv1d.weight",
        f"{PREFIX}.v_conv1d.weight",
        f"{PREFIX}.A_log",
        f"{PREFIX}.dt_bias",
        f"{PREFIX}.o_norm.weight",
        f"{PREFIX}.o_proj.weight",
    ]
    optional = [
        f"{PREFIX}.q_conv1d.bias",
        f"{PREFIX}.k_conv1d.bias",
        f"{PREFIX}.v_conv1d.bias",
        f"{PREFIX}.o_proj.weight_scale_inv",
    ]
    found = load_tensors(names, device="cpu")
    from quality_common import load_weight_map, resolve_key

    wmap = load_weight_map()
    extra = []
    for name in optional:
        try:
            resolve_key(wmap, name, name.replace("model.", "model.language_model."))
            extra.append(name)
        except KeyError:
            continue
    if extra:
        found.update(load_tensors(extra, device="cpu"))
    return found


def replay_rank(
    rank: int,
    tensors: dict[str, torch.Tensor],
    weights: dict[str, torch.Tensor],
    eps: float,
) -> dict:
    mixed = tensors["mixed_qkv"].float()
    beta_raw = tensors["beta"].float()
    fg_raw = tensors["forget_gate"].float()
    g_proj = tensors["g_proj_states"].float()
    dump_out = tensors["attn_out_pre_allreduce"].float()

    tlen, packed = mixed.shape
    if packed != 3 * QKV_LOCAL:
        return {"ok": False, "error": f"mixed_qkv last dim {packed}, expected {3 * QKV_LOCAL}"}
    q_in, k_in, v_in = mixed.split(QKV_LOCAL, dim=-1)

    wq = _conv_2d(weights[f"{PREFIX}.q_conv1d.weight"])
    wk = _conv_2d(weights[f"{PREFIX}.k_conv1d.weight"])
    wv = _conv_2d(weights[f"{PREFIX}.v_conv1d.weight"])
    sl = slice(rank * QKV_LOCAL, (rank + 1) * QKV_LOCAL)
    sl_h = slice(rank * LOCAL_HEADS, (rank + 1) * LOCAL_HEADS)
    q_w = wq[sl]
    k_w = wk[sl]
    v_w = wv[sl]
    q_bias = weights.get(f"{PREFIX}.q_conv1d.bias")
    k_bias = weights.get(f"{PREFIX}.k_conv1d.bias")
    v_bias = weights.get(f"{PREFIX}.v_conv1d.bias")
    if q_bias is not None:
        q_bias = q_bias.float()[sl]
        k_bias = k_bias.float()[sl]
        v_bias = v_bias.float()[sl]

    q_c = torch_causal_conv1d(q_in.transpose(0, 1), q_w, q_bias, "silu").transpose(0, 1)
    k_c = torch_causal_conv1d(k_in.transpose(0, 1), k_w, k_bias, "silu").transpose(0, 1)
    v_c = torch_causal_conv1d(v_in.transpose(0, 1), v_w, v_bias, "silu").transpose(0, 1)

    q = q_c.unflatten(-1, (LOCAL_HEADS, HEAD_DIM)).unsqueeze(0)
    k = k_c.unflatten(-1, (LOCAL_HEADS, HEAD_DIM)).unsqueeze(0)
    v = v_c.unflatten(-1, (LOCAL_HEADS, HEAD_DIM)).unsqueeze(0)

    raw_g = fg_raw.unflatten(-1, (LOCAL_HEADS, HEAD_DIM)).unsqueeze(0)
    beta = torch.sigmoid(beta_raw).unsqueeze(0)
    if beta.dim() == 4:
        beta = beta.squeeze(-1)

    a_log = weights[f"{PREFIX}.A_log"].float().reshape(-1)
    if a_log.numel() == N_HEADS:
        a_log_r = a_log[sl_h]
    elif a_log.numel() == N_HEADS * HEAD_DIM:
        a_log_r = a_log.view(N_HEADS, HEAD_DIM)[sl_h]
    else:
        a_log_r = a_log.reshape(-1)[sl_h] if a_log.numel() >= (rank + 1) * LOCAL_HEADS else a_log

    dt = weights[f"{PREFIX}.dt_bias"].float().reshape(-1)
    if dt.numel() == N_HEADS * HEAD_DIM:
        dt_r = dt.view(N_HEADS, HEAD_DIM)[sl_h]
    elif dt.numel() == N_HEADS:
        dt_r = dt[sl_h]
    else:
        dt_r = dt[sl]

    g_act = glm_kda_gate(raw_g, a_log_r, dt_r, LOWER_BOUND)
    core, _ = llama_cpp_kda_recurrent(q, k, v, g_act, beta)

    gate = g_proj.unflatten(-1, (LOCAL_HEADS, HEAD_DIM)).unsqueeze(0)
    o_norm_w = weights[f"{PREFIX}.o_norm.weight"].float()
    if o_norm_w.numel() != HEAD_DIM:
        return {"ok": False, "error": f"o_norm.weight {tuple(o_norm_w.shape)}"}
    normed = rms_norm_gated_sigmoid(core, gate, o_norm_w, eps)
    flat = normed.squeeze(0).flatten(-2)

    o_w = weights[f"{PREFIX}.o_proj.weight"]
    if f"{PREFIX}.o_proj.weight_scale_inv" in weights:
        from quality_common import dequant_fp16

        o_w = dequant_fp16(o_w, weights[f"{PREFIX}.o_proj.weight_scale_inv"])
    o_w = o_w.float()
    if o_w.shape[-1] == N_HEADS * HEAD_DIM:
        o_w_r = o_w[:, sl]
    elif o_w.shape[0] == N_HEADS * HEAD_DIM:
        o_w_r = o_w[sl]
    else:
        return {"ok": False, "error": f"o_proj.weight {tuple(o_w.shape)}"}
    ref_out = F.linear(flat, o_w_r)

    sc = _score(f"r{rank}_attn_out", ref_out, dump_out)
    return {
        "ok": sc["ok"],
        "score": sc,
        "conv_q_l2": float(q_c.norm()),
        "core_l2": float(core.float().norm()),
        "normed_l2": float(normed.float().norm()),
        "ref_out_l2": float(ref_out.norm()),
        "dump_out_l2": float(dump_out.norm()),
        "a_log_shape": list(weights[f"{PREFIX}.A_log"].shape),
        "dt_bias_shape": list(weights[f"{PREFIX}.dt_bias"].shape),
        "conv_q_shape": list(wq.shape),
        "o_proj_shape": list(o_w.shape),
        "o_proj_rank_shape": list(o_w_r.shape),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=str(DUMP_DIR))
    parser.add_argument("--json-out", default="/tmp/glm53_quality_kda_chain.json")
    parser.add_argument("--ranks", type=int, nargs="*", default=None)
    args = parser.parse_args()
    dump_dir = Path(args.dump_dir)
    dumps = load_layer0(dump_dir)
    if not dumps:
        print("no layer0 dumps under", dump_dir)
        Path(args.json_out).write_text(
            json.dumps({"ok": False, "error": "no dumps"}, indent=2)
        )
        return 2

    cfg = load_text_config()
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    weights = load_chain_weights()
    weight_info = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in weights.items()}
    print("weights", json.dumps(weight_info, indent=2))
    print("dump ranks", sorted(dumps), "keys", sorted(dumps[0]["tensors"]))
    print("dump meta", dumps[0]["meta"])

    ranks = args.ranks if args.ranks is not None else sorted(dumps)
    per_rank = []
    all_ok = True
    for rank in ranks:
        if rank not in dumps:
            per_rank.append({"rank": rank, "ok": False, "error": "missing dump"})
            all_ok = False
            continue
        t = dumps[rank]["tensors"]
        need = ("mixed_qkv", "beta", "forget_gate", "g_proj_states", "attn_out_pre_allreduce")
        missing = [n for n in need if n not in t]
        if missing:
            per_rank.append({"rank": rank, "ok": False, "error": f"missing {missing}"})
            all_ok = False
            continue
        row = replay_rank(rank, t, weights, eps)
        row["rank"] = rank
        per_rank.append(row)
        all_ok = all_ok and bool(row.get("ok"))
        sc = row.get("score") or {}
        print(
            f"  {'PASS' if row.get('ok') else 'FAIL'} rank{rank} "
            f"cos={sc.get('cosine')} max_abs={sc.get('max_abs_diff')} "
            f"ref_l2={row.get('ref_out_l2')} dump_l2={row.get('dump_out_l2')}"
        )

    out = {
        "ok": all_ok,
        "eps": eps,
        "n_ranks": len(per_rank),
        "weight_info": weight_info,
        "dump_keys": sorted(dumps[0]["tensors"]),
        "meta0": dumps[0]["meta"],
        "per_rank": per_rank,
        "worst_cosine": min(
            (r["score"]["cosine"] for r in per_rank if r.get("score") and r["score"]["cosine"] == r["score"]["cosine"]),
            default=None,
        ),
    }
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.json_out, "ok", all_ok)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
