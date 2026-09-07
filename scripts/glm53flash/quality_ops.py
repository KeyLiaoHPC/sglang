#!/usr/bin/env python3
"""Serving kernel vs dequant+torch for GLM-5.3-Flash on one V100.

Pass bar: cosine >= 1-1e-3 and no NaN. Stop at the first failed stage.
Uses real checkpoint shards under /mnt/nvme/13-AIModel/GLM-5.3-Flash.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import (  # noqa: E402
    CKPT,
    COS_BAR,
    cosine,
    dequant_fp16,
    finite_ok,
    load_tensors,
    load_text_config,
    swiglu_eager,
)

REPORT: list[dict] = []


def _row(name: str, ok: bool, **kwargs) -> dict:
    row = {"name": name, "ok": ok, **kwargs}
    REPORT.append(row)
    status = "PASS" if ok else "FAIL"
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items() if k != "note")
    print(f"{status} {name} {extra} {kwargs.get('note', '')}", flush=True)
    return row


def _fail_stop(name: str, err: Exception) -> None:
    _row(name, False, note=f"{type(err).__name__}: {err}")
    traceback.print_exc()
    raise SystemExit(f"stopped at {name}")


def assert_turbomind_ops() -> None:
    from sglang.srt.layers.quantization.sm70_turbomind_fp8 import (
        _load_sm70_turbomind_fp8_ops,
    )

    if not _load_sm70_turbomind_fp8_ops():
        raise RuntimeError("TurboMind fp8 ops failed to load")
    gemm = getattr(torch.ops.sglang_sm70_turbomind, "fp8_gemm", None)
    prep = getattr(torch.ops.sglang_sm70_turbomind, "fp8_prepare", None)
    if gemm is None or prep is None:
        raise RuntimeError("sglang_sm70_turbomind.fp8_gemm/fp8_prepare missing after load")
    print("turbomind_ops", gemm, prep, flush=True)


def _dummy_linear(n, k, q, scale, device, prefix="bench.gate_proj"):
    layer = nn.Module()
    layer.weight = nn.Parameter(q, requires_grad=False)
    layer.weight_scale_inv = nn.Parameter(scale, requires_grad=False)
    layer.output_size_per_partition = n
    layer.input_size_per_partition = k
    layer.weight_block_size = [128, 128]
    layer.orig_dtype = torch.float16
    layer.prefix = prefix
    layer.bias = None
    layer.to(device)
    return layer


def phase_embed_lm_head(device: torch.device) -> None:
    names = [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ]
    tensors = load_tensors(names, device="cpu")
    embed = tensors["model.language_model.embed_tokens.weight"]
    head = tensors["lm_head.weight"]
    print("embed", tuple(embed.shape), embed.dtype, "lm_head", tuple(head.shape), head.dtype)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(CKPT), trust_remote_code=True)
    hello_ids = tok.encode("Hello", add_special_tokens=False)
    captured = [1007, 13699, 85979, 13, 51340, 13, 198, 16644]
    ids = torch.tensor(hello_ids + captured, dtype=torch.long)
    rows = embed.index_select(0, ids)
    norms = rows.float().norm(dim=-1)
    ok_embed = finite_ok(rows) and float(norms.min()) > 0
    _row(
        "embed",
        ok_embed,
        hello_ids=hello_ids,
        norms=[round(float(x), 4) for x in norms],
        shape=list(embed.shape),
    )
    if not ok_embed:
        raise SystemExit("stopped at embed")

    hidden = torch.randn(8, embed.shape[1], dtype=torch.float32)
    # serving uses FP16 activations
    logits = F.linear(hidden.to(torch.float16), head.to(torch.float16)).float()
    ok_head = finite_ok(logits)
    top8 = torch.topk(logits[0], 8)
    decoded = tok.decode(top8.indices.tolist(), skip_special_tokens=False)
    _row(
        "lm_head",
        ok_head,
        top8_ids=top8.indices.tolist(),
        top8_vals=[round(float(x), 4) for x in top8.values],
        top8_decode=decoded,
        max_abs=float(logits.abs().max()),
    )
    if not ok_head:
        raise SystemExit("stopped at lm_head")
    del tensors, embed, head


def phase_turbomind_gemm(device: torch.device) -> None:
    assert_turbomind_ops()
    tensors = load_tensors(
        [
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight_scale_inv",
            "model.language_model.layers.0.mlp.up_proj.weight",
            "model.language_model.layers.0.mlp.up_proj.weight_scale_inv",
            "model.language_model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
            "model.language_model.layers.3.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
        ],
        device=str(device),
    )
    from sglang.srt.layers.quantization.sm70_turbomind_fp8 import (
        apply_sm70_turbomind_fp8_linear,
        can_use_sm70_turbomind_fp8,
        prepare_sm70_turbomind_fp8_linear,
    )

    if not can_use_sm70_turbomind_fp8([128, 128]):
        raise RuntimeError("can_use_sm70_turbomind_fp8 is False after load")

    # TP16 dense gate_up shard: 768+768=1536 x 4096
    gate_q = tensors["model.language_model.layers.0.mlp.gate_proj.weight"][:768]
    gate_s = tensors["model.language_model.layers.0.mlp.gate_proj.weight_scale_inv"][:6]
    up_q = tensors["model.language_model.layers.0.mlp.up_proj.weight"][:768]
    up_s = tensors["model.language_model.layers.0.mlp.up_proj.weight_scale_inv"][:6]
    q = torch.cat([gate_q, up_q], dim=0).contiguous()
    scale = torch.cat([gate_s, up_s], dim=0).contiguous()
    cases = [
        ("dense_gate_up_tp16", q, scale, [1, 8, 64]),
        (
            "mla_kv_a",
            tensors["model.language_model.layers.3.self_attn.kv_a_proj_with_mqa.weight"],
            tensors["model.language_model.layers.3.self_attn.kv_a_proj_with_mqa.weight_scale_inv"],
            [1, 8, 512],
        ),
    ]
    for name, wq, ws, ms in cases:
        n, k = wq.shape
        w16 = dequant_fp16(wq, ws)
        for m in ms:
            torch.manual_seed(0)
            x = torch.randn(m, k, device=device, dtype=torch.float16) * 0.02
            ref = x @ w16.T
            layer = _dummy_linear(n, k, wq.clone(), ws.clone(), device)
            prepare_sm70_turbomind_fp8_linear(layer)
            out = apply_sm70_turbomind_fp8_linear(layer, x, None)
            cos = cosine(out, ref)
            ok = finite_ok(out) and finite_ok(ref) and cos >= COS_BAR
            _row(
                f"turbomind_{name}_M{m}",
                ok,
                cosine=round(cos, 8),
                max_abs=float((out.float() - ref.float()).abs().max()),
                shape=[m, n, k],
            )
            if not ok:
                raise SystemExit(f"stopped at turbomind_{name}_M{m}")
            del layer
            torch.cuda.empty_cache()
    del tensors


def phase_swiglu(device: torch.device) -> None:
    from sglang.srt.models.glm5_next import swiglu_clamped

    torch.manual_seed(0)
    y = torch.randn(32, 1536, device=device, dtype=torch.float16) * 4
    # force some values past the clamp
    y[0, 0] = 20
    y[0, 768] = -20
    compiled = swiglu_clamped(y, 10.0)
    eager = swiglu_eager(y, 10.0)
    cos = cosine(compiled, eager)
    ok = finite_ok(compiled) and cos >= COS_BAR
    _row("swiglu_clamped", ok, cosine=round(cos, 8), max_abs=float((compiled.float() - eager.float()).abs().max()))
    if not ok:
        raise SystemExit("stopped at swiglu_clamped")


def _ensure_moe_server_args():
    import sglang.srt.server_args as server_args

    if server_args._global_server_args is not None:
        return
    server_args._global_server_args = SimpleNamespace(
        enable_fused_moe_sum_all_reduce=False,
        enable_deterministic_inference=False,
        enable_deepep_waterfill=False,
        speculative_algorithm=None,
    )


def phase_moe(device: torch.device) -> None:
    os.environ.setdefault("SGLANG_SM70_FP8_MOE_BACKEND", "triton")
    _ensure_moe_server_args()
    names = []
    for e in range(8):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight")
            names.append(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight_scale_inv")
    tensors = load_tensors(names, device=str(device))

    w13 = []
    w13_s = []
    w2 = []
    w2_s = []
    w13_ref = []
    w2_ref = []
    for e in range(8):
        g = tensors[f"model.language_model.layers.3.mlp.experts.{e}.gate_proj.weight"]
        gs = tensors[f"model.language_model.layers.3.mlp.experts.{e}.gate_proj.weight_scale_inv"]
        u = tensors[f"model.language_model.layers.3.mlp.experts.{e}.up_proj.weight"]
        us = tensors[f"model.language_model.layers.3.mlp.experts.{e}.up_proj.weight_scale_inv"]
        d = tensors[f"model.language_model.layers.3.mlp.experts.{e}.down_proj.weight"]
        ds = tensors[f"model.language_model.layers.3.mlp.experts.{e}.down_proj.weight_scale_inv"]
        w13.append(torch.cat([g, u], dim=0).contiguous())
        w13_s.append(torch.cat([gs, us], dim=0).contiguous())
        w2.append(d.contiguous())
        w2_s.append(ds.contiguous())
        w13_ref.append(torch.cat([dequant_fp16(g, gs), dequant_fp16(u, us)], dim=0))
        w2_ref.append(dequant_fp16(d, ds))
    w13_t = torch.stack(w13, 0)
    w13_st = torch.stack(w13_s, 0)
    w2_t = torch.stack(w2, 0)
    w2_st = torch.stack(w2_s, 0)

    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl

    torch.manual_seed(1)
    for label, n_tok, topk, expert_mode in (
        ("moe_single_expert", 1, 1, "first"),
        ("moe_top8", 1, 8, "all"),
    ):
        x = torch.randn(n_tok, 4096, device=device, dtype=torch.float16) * 0.02
        if expert_mode == "first":
            topk_ids = torch.zeros(n_tok, topk, device=device, dtype=torch.int32)
        else:
            topk_ids = torch.arange(topk, device=device, dtype=torch.int32).view(1, -1).expand(n_tok, -1)
        topk_w = torch.full((n_tok, topk), 1.0 / topk, device=device, dtype=torch.float32)
        # topk=1 + routed_scaling!=1 writes the down GEMM into the output
        # then reduce-reads an unwritten intermediate_cache3. Serving is top-8.
        scale = 1.0 if topk == 1 else 2.5
        out = fused_experts_impl(
            x,
            w13_t,
            w2_t,
            topk_w,
            topk_ids,
            None,
            None,
            False,
            "silu",
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            w13_st,
            w2_st,
            None,
            None,
            None,
            None,
            [128, 128],
            False,
            scale if topk > 1 else None,
            None,
            None,
            True,
            swiglu_limit=10.0,
            use_fp8_w8a16=True,
        )
        refs = []
        for t in range(n_tok):
            acc = torch.zeros(4096, device=device, dtype=torch.float32)
            for j in range(topk):
                eid = int(topk_ids[t, j])
                y = F.linear(x[t : t + 1].float(), w13_ref[eid].float())
                h = swiglu_eager(y, 10.0)
                acc = acc + float(topk_w[t, j]) * F.linear(h, w2_ref[eid].float()).float().squeeze(0)
            refs.append(acc * scale)
        ref = torch.stack(refs, 0)
        cos = cosine(out, ref)
        ok = finite_ok(out) and cos >= COS_BAR
        _row(
            label,
            ok,
            cosine=round(cos, 8),
            max_abs=float((out.float() - ref).abs().max()),
            swiglu_limit=10,
            note="T=1 serving decode shape; T=4 top-8 IMA seen on E=8 default config",
        )
        if not ok:
            raise SystemExit(f"stopped at {label}")
    del tensors
    torch.cuda.empty_cache()


def phase_mhc(device: torch.device) -> None:
    from sglang.kernels.ops.layernorm.mhc import hc_post, hc_pre

    tensors = load_tensors(
        [
            "model.language_model.layers.0.hc_attn_fn",
            "model.language_model.layers.0.hc_attn_scale",
            "model.language_model.layers.0.hc_attn_base",
        ],
        device=str(device),
    )
    fn = tensors["model.language_model.layers.0.hc_attn_fn"]
    scale = tensors["model.language_model.layers.0.hc_attn_scale"]
    base = tensors["model.language_model.layers.0.hc_attn_base"]
    print("mhc fn", tuple(fn.shape), "scale", tuple(scale.shape), "base", tuple(base.shape))
    n = 4
    torch.manual_seed(2)
    residual = torch.randn(8, n * 4096, device=device, dtype=torch.float16) * 0.05
    y = torch.randn(8, 4096, device=device, dtype=torch.float16) * 0.05

    def run(dtype):
        layer_in, h_res, h_post, _ = hc_pre(
            residual.to(dtype),
            fn.to(dtype if fn.dtype == torch.float16 else torch.float32),
            scale.to(torch.float32),
            base.to(torch.float32),
            hc_mult=n,
            rms_eps=1e-5,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            post_mult_value=2.0,
        )
        out = hc_post(y.to(dtype), residual.to(dtype), h_post, h_res, hc_mult=n)
        return layer_in, h_res, h_post, out

    ref = run(torch.float32)
    half = run(torch.float16)
    ok_all = True
    for name, a, b in zip(("layer_input", "h_res", "h_post", "hc_post"), ref, half):
        cos = cosine(a, b)
        ok = finite_ok(a) and finite_ok(b) and cos >= COS_BAR
        ok_all = ok_all and ok
        _row(f"mhc_{name}", ok, cosine=round(cos, 8))
    if not ok_all:
        raise SystemExit("stopped at mhc")
    del tensors


def _activate_kda_gate(raw_g, a_log, dt_bias, lower_bound):
    # Match kda.py: g = -exp(A_log) * softplus(raw + dt_bias)
    # dt_bias is [H] or [H, K] / [H*K]
    h = raw_g.shape[-2]
    k = raw_g.shape[-1]
    a = a_log.float().view(1, 1, h, 1)
    if dt_bias.numel() == h * k:
        bias = dt_bias.float().view(1, 1, h, k)
    else:
        bias = dt_bias.float().view(1, 1, h, 1)
    if lower_bound is not None:
        return lower_bound * torch.sigmoid(torch.exp(a) * (raw_g.float() + bias))
    return -torch.exp(a) * F.softplus(raw_g.float() + bias)


def phase_kda(device: torch.device) -> None:
    from sglang.srt.layers.attention.fla.kda import chunk_kda, fused_recurrent_kda

    tensors = load_tensors(
        [
            "model.language_model.layers.0.self_attn.A_log",
            "model.language_model.layers.0.self_attn.dt_bias",
        ],
        device=str(device),
    )
    a_log = tensors["model.language_model.layers.0.self_attn.A_log"]
    dt_bias = tensors["model.language_model.layers.0.self_attn.dt_bias"]
    print("A_log", tuple(a_log.shape), "dt_bias", tuple(dt_bias.shape))
    # serving TP16: 64 heads / 16 = 4
    h, kdim, t = 4, 128, 16
    a_log = a_log.reshape(-1)[:h].contiguous()
    if dt_bias.numel() >= h * kdim:
        dt_bias = dt_bias.reshape(-1)[: h * kdim].contiguous()
    else:
        dt_bias = dt_bias.reshape(-1)[:h].contiguous()
    torch.manual_seed(3)
    q = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    k = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    v = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    raw_g = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    beta = torch.sigmoid(torch.randn(1, t, h, device=device, dtype=torch.float16))
    lower = -5.0
    state = torch.zeros(1, h, kdim, kdim, device=device, dtype=torch.float32)
    state_idx = torch.zeros(1, device=device, dtype=torch.int32)
    out_chunk = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=beta,
        initial_state=state.clone(),
        initial_state_indices=state_idx,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=lower,
    )
    g_act = _activate_kda_gate(raw_g, a_log, dt_bias, lower).to(torch.float16)
    # recurrent expects already-activated g; step token by token
    rec_outs = []
    rec_state = torch.zeros(1, h, kdim, kdim, device=device, dtype=torch.float32)
    for ti in range(t):
        o, rec_state = fused_recurrent_kda(
            q=q[:, ti : ti + 1],
            k=k[:, ti : ti + 1],
            v=v[:, ti : ti + 1],
            g=g_act[:, ti : ti + 1],
            beta=beta[:, ti : ti + 1],
            initial_state=rec_state,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        rec_outs.append(o)
    out_rec = torch.cat(rec_outs, dim=1)
    cos = cosine(out_chunk, out_rec)
    ok = finite_ok(out_chunk) and finite_ok(out_rec) and cos >= COS_BAR
    _row(
        "kda_chunk_vs_recurrent",
        ok,
        cosine=round(cos, 8),
        max_abs=float((out_chunk.float() - out_rec.float()).abs().max()),
        H=h,
        K=kdim,
        T=t,
    )
    if not ok:
        raise SystemExit("stopped at kda")
    del tensors


def phase_mla(device: torch.device) -> None:
    from sglang.srt.layers.attention.triton_ops.extend_attention import (
        _get_block_sizes_for_extend_attention,
        extend_attention_fwd,
    )

    t, h, d = 512, 4, 512
    bm, bn = _get_block_sizes_for_extend_attention(d, d)[3:5]
    print("mla_tile", "BLOCK_M", bm, "BLOCK_N", bn)
    torch.manual_seed(4)
    q = torch.randn(t, h, d, device=device, dtype=torch.float16) * 0.02
    # absorbed MLA / MQA: one latent kv stream. kv_indptr is PREFIX only.
    k = torch.randn(t, 1, d, device=device, dtype=torch.float16) * 0.02
    v = k.clone()
    o = torch.empty_like(q)
    qo_indptr = torch.tensor([0, t], device=device, dtype=torch.int32)
    kv_indptr = torch.zeros(2, device=device, dtype=torch.int32)
    kv_indices = torch.zeros(0, device=device, dtype=torch.int32)
    sm_scale = d ** -0.5
    extend_attention_fwd(
        q,
        k,
        v,
        o,
        k,
        v,
        qo_indptr,
        kv_indptr,
        kv_indices,
        None,
        True,
        None,
        t,
        1.0,
        1.0,
        sm_scale,
    )
    k_h = k.expand(-1, h, -1)
    v_h = v.expand(-1, h, -1)
    q4 = q.permute(1, 0, 2).unsqueeze(0).float()
    k4 = k_h.permute(1, 0, 2).unsqueeze(0).float()
    v4 = v_h.permute(1, 0, 2).unsqueeze(0).float()
    ref = F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, scale=sm_scale)
    ref = ref.squeeze(0).permute(1, 0, 2).to(torch.float16)
    cos = cosine(o, ref)
    ok = finite_ok(o) and finite_ok(ref) and cos >= COS_BAR and bm == 16 and bn == 16
    _row(
        "mla_extend_512",
        ok,
        cosine=round(cos, 8),
        max_abs=float((o.float() - ref.float()).abs().max()),
        BLOCK_M=bm,
        BLOCK_N=bn,
    )
    if not ok:
        raise SystemExit("stopped at mla")


PHASES = {
    "embed": phase_embed_lm_head,
    "gemm": phase_turbomind_gemm,
    "swiglu": phase_swiglu,
    "moe": phase_moe,
    "mhc": phase_mhc,
    "kda": phase_kda,
    "mla": phase_mla,
}
DENSE = ["embed", "gemm", "swiglu"]
REST = ["moe", "mhc", "kda", "mla"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--phases",
        default="all",
        help="comma list, or all / dense / rest",
    )
    parser.add_argument("--json-out", default="/tmp/glm53_quality_ops.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    print("cap", torch.cuda.get_device_capability(device), flush=True)
    print("text_config", {k: load_text_config()[k] for k in ("hidden_size", "swiglu_limit", "hc_mult")}, flush=True)
    if args.phases == "all":
        names = DENSE + REST
    elif args.phases == "dense":
        names = DENSE
    elif args.phases == "rest":
        names = REST
    else:
        names = [p.strip() for p in args.phases.split(",")]
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        try:
            PHASES[name](device)
        except SystemExit:
            raise
        except Exception as exc:
            _fail_stop(name, exc)
        torch.cuda.empty_cache()
    Path(args.json_out).write_text(json.dumps(REPORT, indent=2))
    print("wrote", args.json_out)
    if not all(r["ok"] for r in REPORT):
        raise SystemExit(1)
    print("ALL_PASS")


if __name__ == "__main__":
    main()
