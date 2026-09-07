#!/usr/bin/env python3
"""SM70 FP8 GEMM benchmark for GLM-5.3-Flash TP16/EP16 shapes.

Contenders: Marlin FP8, TurboMind s884, Triton W8A16 (experts), dequant+cuBLAS.
Assert Marlin ops before trusting any Marlin number.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch
import torch.nn as nn

SHAPES = [
    ("expert_w13", 4096, 4096, 18),
    ("expert_w2", 4096, 2048, 18),
    ("dense_gate_up", 1536, 4096, 0),
    ("dense_down", 4096, 768, 0),
    ("mla_q_a", 1536, 4096, 0),
    ("mla_q_b", 1024, 1536, 0),
    ("mla_kv_a", 512, 4096, 0),
    ("mla_o", 4096, 1024, 0),
]
MS = [1, 8, 16, 32, 64, 512, 2048, 8192]


def assert_marlin_ops() -> dict:
    from sglang.srt.layers.quantization.marlin_utils import (
        _sm70_marlin_v100_gemm_op,
        _sm70_marlin_v100_repack_ops,
    )
    from sglang.jit_kernel.moe_wna16_marlin import moe_wna16_marlin_gemm

    status = {
        "dense_gemm": str(_sm70_marlin_v100_gemm_op()),
        "repack": str(_sm70_marlin_v100_repack_ops()[0]),
        "moe_gemm": str(moe_wna16_marlin_gemm),
    }
    for name in (
        "_C.marlin_gemm",
        "_C.gptq_marlin_repack",
        "_moe_C.moe_wna16_marlin_gemm",
    ):
        ns, op = name.split(".", 1)
        obj = getattr(torch.ops, ns, None)
        status[name] = bool(obj is not None and hasattr(obj, op))
    if not status["_C.marlin_gemm"]:
        raise RuntimeError("torch.ops._C.marlin_gemm missing; refuse Marlin numbers")
    return status


def quant_block_fp8(weight_fp32: torch.Tensor):
    n, k = weight_fp32.shape
    bn = bk = 128
    n_pad = (n + bn - 1) // bn * bn
    k_pad = (k + bk - 1) // bk * bk
    padded = torch.zeros(n_pad, k_pad, device=weight_fp32.device, dtype=torch.float32)
    padded[:n, :k] = weight_fp32
    blocks = padded.view(n_pad // bn, bn, k_pad // bk, bk)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = (amax / torch.finfo(torch.float8_e4m3fn).max).to(torch.float32)
    q_blocks = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    q = q_blocks.reshape(n_pad // bn, bn, k_pad)[: n_pad // bn, :, :k_pad]
    q = q.reshape(n_pad, k_pad)[:n, :k].contiguous()
    return q, scale.contiguous()


def dequant_fp16(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    bn = bk = 128
    n_pad = (n + bn - 1) // bn * bn
    k_pad = (k + bk - 1) // bk * bk
    padded = torch.zeros(n_pad, k_pad, device=q.device, dtype=torch.float32)
    padded[:n, :k] = q.float()
    blocks = padded.view(n_pad // bn, bn, k_pad // bk, bk)
    deq = blocks * scale[:, None, :, None]
    deq = deq.reshape(n_pad // bn, bn, k_pad).reshape(n_pad, k_pad)
    return deq[:n, :k].to(torch.float16)


def bench(fn, warmup=5, iters=15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    denom = a.norm() * b.norm()
    if float(denom) == 0:
        return 1.0
    return float((a * b).sum() / denom)


@dataclass
class Row:
    name: str
    backend: str
    m: int
    n: int
    k: int
    experts: int
    us: float
    tflops: float
    max_abs: float
    cosine: float
    ok: bool
    note: str = ""


def make_row(name, backend, m, n, k, experts, us, out, ref, note=""):
    flops = 2.0 * m * n * k * max(experts, 1)
    return Row(
        name,
        backend,
        m,
        n,
        k,
        experts,
        us,
        flops / (us * 1e-6) / 1e12,
        float((out.float() - ref).abs().max()),
        cosine(out, ref),
        True,
        note,
    )


def _dummy_linear(n, k, q, scale, device):
    layer = nn.Module()
    layer.weight = nn.Parameter(q, requires_grad=False)
    layer.weight_scale_inv = nn.Parameter(scale, requires_grad=False)
    layer.output_size_per_partition = n
    layer.input_size_per_partition = k
    layer.weight_block_size = [128, 128]
    layer.orig_dtype = torch.float16
    layer.prefix = "model.layers.0.mlp.down_proj"
    layer.bias = None
    layer.to(device)
    return layer


def run_one(name, n, k, m, experts, device) -> list[Row]:
    rows = []
    w = torch.randn(n, k, device=device, dtype=torch.float32) * 0.02
    x = torch.randn(m, k, device=device, dtype=torch.float32) * 0.02
    q, scale = quant_block_fp8(w)
    w16 = dequant_fp16(q, scale)
    x16 = x.to(torch.float16)
    ref = x @ w.T

    def cublas():
        return x16 @ w16.T

    out_cublas = cublas()
    rows.append(
        make_row(
            name, "cublas_dequant", m, n, k, experts, bench(cublas), out_cublas, ref, "vs_fp32"
        )
    )
    ref_q = out_cublas.float()

    try:
        from sglang.srt.layers.quantization.sm70_turbomind_fp8 import (
            apply_sm70_turbomind_fp8_linear,
            can_use_sm70_turbomind_fp8,
            prepare_sm70_turbomind_fp8_linear,
        )

        if not can_use_sm70_turbomind_fp8([128, 128]):
            raise RuntimeError("TurboMind ops failed to load")

        layer = _dummy_linear(n, k, q.clone(), scale.clone(), device)
        prepare_sm70_turbomind_fp8_linear(layer)

        def tm():
            return apply_sm70_turbomind_fp8_linear(layer, x16, None)

        out = tm()
        rows.append(make_row(name, "turbomind", m, n, k, experts, bench(tm), out, ref_q, "vs_cublas"))
    except Exception as exc:
        rows.append(
            Row(name, "turbomind", m, n, k, experts, 0, 0, 0, 0, False, f"{type(exc).__name__}: {exc}")
        )

    try:
        from sglang.srt.layers.quantization.marlin_utils_fp8 import (
            apply_fp8_marlin_linear,
            prepare_fp8_layer_for_marlin,
        )

        layer = _dummy_linear(n, k, q.clone(), scale.clone(), device)
        prepare_fp8_layer_for_marlin(layer, size_k_first=False)

        def marlin():
            return apply_fp8_marlin_linear(
                x16,
                layer.weight,
                layer.weight_scale,
                layer.workspace,
                n,
                k,
                None,
            )

        out = marlin()
        rows.append(make_row(name, "marlin", m, n, k, experts, bench(marlin), out, ref_q, "vs_cublas"))
    except Exception as exc:
        rows.append(
            Row(name, "marlin", m, n, k, experts, 0, 0, 0, 0, False, f"{type(exc).__name__}: {exc}")
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--ms", default="")
    parser.add_argument("--max-m", type=int, default=8192)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    ms = [int(x) for x in args.ms.split(",")] if args.ms else [m for m in MS if m <= args.max_m]

    print("cap", torch.cuda.get_device_capability(device))
    print("marlin_ops", json.dumps(assert_marlin_ops(), indent=2))

    rows = []
    for name, n, k, experts in SHAPES:
        for m in ms:
            label = f"{name}" + (f"_e{experts}" if experts else "")
            try:
                part = run_one(label, n, k, m, experts, device)
            except Exception as exc:
                part = [
                    Row(
                        label,
                        "setup",
                        m,
                        n,
                        k,
                        experts,
                        0,
                        0,
                        0,
                        0,
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
                ]
            rows.extend(part)
            for row in part:
                status = "OK" if row.ok else "FAIL"
                print(
                    f"{status:4s} {row.backend:16s} {row.name:22s} M={row.m:5d} "
                    f"{row.us:10.1f} us {row.tflops:7.2f} TF/s "
                    f"max_abs={row.max_abs:.3e} cos={row.cosine:.6f} {row.note}"
                )
            torch.cuda.empty_cache()

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump([asdict(r) for r in rows], f, indent=2)
        print("wrote", args.json_out)

    # Coverage decision helper
    dense = [r for r in rows if r.ok and r.experts == 0]
    by_backend = {}
    for r in dense:
        by_backend.setdefault(r.backend, []).append(r)
    print("\n# coverage hint (decode M<=64, prefill M>=512)")
    for backend, rs in by_backend.items():
        dec = [r for r in rs if r.m <= 64]
        pre = [r for r in rs if r.m >= 512]
        if dec:
            print(backend, "decode_median_us", sorted(r.us for r in dec)[len(dec) // 2])
        if pre:
            print(backend, "prefill_median_us", sorted(r.us for r in pre)[len(pre) // 2])


if __name__ == "__main__":
    main()
