#!/usr/bin/env python3
"""Score SGLang KDA kernels against the llama.cpp FP32 recurrence.

Does not treat fused_recurrent_kda as a reference. Prints cosine, L2, max-abs
for chunk_kda, fused_recurrent_kda, and fused_sigmoid vs torch_ref.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import COS_BAR, cosine, load_tensors

from sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.srt.layers.attention.fla.kda import chunk_kda, fused_recurrent_kda
from sglang.srt.layers.attention.fla.kda_torch import (
    glm_kda_gate,
    kimi_kda_gate,
    llama_cpp_kda_recurrent,
)
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel


def report(name: str, got: torch.Tensor, ref: torch.Tensor, t: int = 0) -> dict:
    got_f = got.float()
    ref_f = ref.float()
    row = {
        "name": name,
        "t": t,
        "cos": cosine(got_f, ref_f),
        "got_l2": float(got_f.norm()),
        "ref_l2": float(ref_f.norm()),
        "max_abs": float((got_f - ref_f).abs().max()) if got_f.shape == ref_f.shape else float("nan"),
        "finite": bool(torch.isfinite(got_f).all() and torch.isfinite(ref_f).all()),
        "pass": False,
    }
    row["pass"] = (
        row["finite"]
        and got_f.shape == ref_f.shape
        and row["cos"] >= COS_BAR
    )
    flag = "PASS" if row["pass"] else "FAIL"
    print(
        f"  {flag} {name}: cos={row['cos']:.6f} got_l2={row['got_l2']:.6g} "
        f"ref_l2={row['ref_l2']:.6g} max_abs={row['max_abs']:.6g} finite={row['finite']}"
    )
    return row


def make_inputs(device, t, h, kdim, a_log, dt_bias):
    torch.manual_seed(3)
    q = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    k = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    v = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    raw_g = torch.randn(1, t, h, kdim, device=device, dtype=torch.float16)
    b_raw = torch.randn(1, t, h, device=device, dtype=torch.float16)
    beta = torch.sigmoid(b_raw.float()).to(dtype=torch.float16)
    g_glm = glm_kda_gate(raw_g, a_log, dt_bias, -5.0).to(dtype=torch.float16)
    g_kimi = kimi_kda_gate(raw_g, a_log, dt_bias).to(dtype=torch.float16)
    return q, k, v, raw_g, b_raw, beta, g_glm, g_kimi


def run_t(device, t, h, kdim, a_log, dt_bias) -> list[dict]:
    q, k, v, raw_g, b_raw, beta, g_glm, g_kimi = make_inputs(
        device, t, h, kdim, a_log, dt_bias
    )
    idx = torch.zeros(1, device=device, dtype=torch.int32)
    state0 = torch.zeros(1, h, kdim, kdim, device=device, dtype=torch.float32)
    rows = []
    print(f"\n=== T={t} H={h} D={kdim} ===")

    def _r(name, got, ref):
        return report(name, got, ref, t)

    ref_glm, ref_st = llama_cpp_kda_recurrent(
        q, k, v, g_glm, beta, initial_state=state0, use_qk_l2norm_in_kernel=True
    )
    ref_kimi, _ = llama_cpp_kda_recurrent(
        q, k, v, g_kimi, beta, initial_state=state0, use_qk_l2norm_in_kernel=True
    )
    print(
        f"  ref glm_l2={float(ref_glm.float().norm()):.6g} "
        f"kimi_l2={float(ref_kimi.float().norm()):.6g} "
        f"gate_cos={cosine(g_glm.float(), g_kimi.float()):.4f}"
    )
    rows.append(_r("gate glm vs kimi (expect FAIL)", g_glm, g_kimi))

    out_c = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g_glm,
        beta=beta,
        initial_state=state0.clone(),
        initial_state_indices=idx,
        use_qk_l2norm_in_kernel=True,
    )
    rows.append(_r("chunk_kda(pre-activated glm) vs ref_glm", out_c, ref_glm))

    out_c_alog = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=beta,
        initial_state=state0.clone(),
        initial_state_indices=idx,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
    )
    rows.append(_r("chunk_kda(A_log+lower=-5) vs ref_glm", out_c_alog, ref_glm))

    rec_steps = []
    st = state0.clone()
    for ti in range(t):
        o, st = fused_recurrent_kda(
            q=q[:, ti : ti + 1],
            k=k[:, ti : ti + 1],
            v=v[:, ti : ti + 1],
            g=g_glm[:, ti : ti + 1],
            beta=beta[:, ti : ti + 1],
            initial_state=st,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        rec_steps.append(o)
    out_r = torch.cat(rec_steps, 1)
    rows.append(_r("fused_recurrent_kda vs ref_glm", out_r, ref_glm))

    # fused_sigmoid: raw a, raw b; kernel applies Kimi softplus + sigmoid(beta).
    # Serving decode keeps a as [T, H*K] or [1, T, H*K]; 4-D [1,T,H,K] makes
    # stride(-2) the head axis and mis-indexes the gate.
    cache = state0.clone()
    out_sig = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=raw_g.reshape(1, t, h * kdim),
        b=b_raw,
        initial_state_source=cache,
        initial_state_indices=idx,
        cu_seqlens=None,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=True,
    )
    rows.append(_r("fused_sigmoid (Kimi gate) vs ref_kimi", out_sig, ref_kimi))
    rows.append(_r("fused_sigmoid (Kimi gate) vs ref_glm", out_sig, ref_glm))

    cache_glm = state0.clone()
    out_sig_glm = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=raw_g.reshape(1, t, h * kdim),
        b=b_raw,
        initial_state_source=cache_glm,
        initial_state_indices=idx,
        cu_seqlens=None,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=True,
        lower_bound=-5.0,
    )
    rows.append(_r("fused_sigmoid (lower=-5) vs ref_glm", out_sig_glm, ref_glm))

    kern = TritonKDAKernel()
    cu = torch.tensor([0, t], device=device, dtype=torch.int32)
    serve_state = state0.clone()
    out_ext = kern.extend(
        q,
        k,
        v,
        raw_g,
        beta,
        ssm_states=serve_state,
        cache_indices=idx,
        query_start_loc=cu,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
    )
    rows.append(_r("TritonKDAKernel.extend vs ref_glm", out_ext, ref_glm))

    dec_state = state0.clone()
    out_dec = kern.decode(
        q,
        k,
        v,
        raw_g.reshape(1, t, h * kdim),
        b_raw,
        A_log=a_log,
        dt_bias=dt_bias,
        ssm_states=dec_state,
        cache_indices=idx,
        query_start_loc=cu,
        lower_bound=-5.0,
    )
    rows.append(_r("TritonKDAKernel.decode vs ref_glm", out_dec, ref_glm))

    # Prefill via extend, then one decode-shaped token on the written state
    q2 = torch.randn(1, 1, h, kdim, device=device, dtype=torch.float16)
    k2 = torch.randn(1, 1, h, kdim, device=device, dtype=torch.float16)
    v2 = torch.randn(1, 1, h, kdim, device=device, dtype=torch.float16)
    raw2 = torch.randn(1, 1, h, kdim, device=device, dtype=torch.float16)
    b2 = torch.randn(1, 1, h, device=device, dtype=torch.float16)
    beta2 = torch.sigmoid(b2.float()).to(dtype=torch.float16)
    g2 = glm_kda_gate(raw2, a_log, dt_bias, -5.0).to(dtype=torch.float16)
    ref2, _ = llama_cpp_kda_recurrent(
        q2, k2, v2, g2, beta2, initial_state=ref_st, use_qk_l2norm_in_kernel=True
    )
    cu1 = torch.tensor([0, 1], device=device, dtype=torch.int32)
    out_dec2 = kern.decode(
        q2,
        k2,
        v2,
        raw2.reshape(1, 1, h * kdim),
        b2,
        A_log=a_log,
        dt_bias=dt_bias,
        ssm_states=serve_state,
        cache_indices=idx,
        query_start_loc=cu1,
        lower_bound=-5.0,
    )
    rows.append(_r("decode after extend state vs ref", out_dec2, ref2))

    return rows


def main() -> int:
    device = torch.device("cuda:0")
    print("device", torch.cuda.get_device_name(0), "cc", torch.cuda.get_device_capability(0))
    tensors = load_tensors(
        [
            "model.language_model.layers.0.self_attn.A_log",
            "model.language_model.layers.0.self_attn.dt_bias",
        ],
        device=str(device),
    )
    h, kdim = 4, 128
    a_log = tensors["model.language_model.layers.0.self_attn.A_log"].reshape(-1)[:h].contiguous()
    dt_bias = (
        tensors["model.language_model.layers.0.self_attn.dt_bias"]
        .reshape(-1)[: h * kdim]
        .contiguous()
    )
    all_rows = []
    for t in (1, 4, 16):
        all_rows.extend(run_t(device, t, h, kdim, a_log, dt_bias))
    def _is_serving(r):
        if "expect FAIL" in r["name"]:
            return False
        if r["name"].startswith("fused_"):
            return False
        if r["name"].startswith("TritonKDAKernel") or r["name"].startswith("decode after"):
            return True
        if r["name"].startswith("chunk_kda") and r["t"] <= 4:
            return True
        return False

    n_fail = sum(1 for r in all_rows if _is_serving(r) and not r["pass"])
    n_triton_fail = sum(
        1
        for r in all_rows
        if (not r["pass"])
        and (
            r["name"].startswith("fused_recurrent")
            or r["name"].startswith("fused_sigmoid")
        )
    )
    print(
        f"\nsummary serving_fail={n_fail} leftover_triton_fail={n_triton_fail} "
        "(Triton recurrent/sigmoid not used on sm70 serving)"
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
