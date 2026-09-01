"""SM70 W8A16 block-FP8 MoE vs a torch block-dequant reference."""

from __future__ import annotations

import os
import time
import unittest

import torch
import torch.nn.functional as F

os.environ.setdefault("SGLANG_MOE_BLOCK_M", "16")
os.environ.setdefault("SGLANG_MOE_BLOCK_N", "128")
os.environ.setdefault("SGLANG_MOE_BLOCK_K", "128")

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")
set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

_COSINE_FLOOR = 1.0 - 1e-3
_BLOCK = 128
_E, _H, _I, _K = 8, 2560, 640, 10


def _skip_unless_sm70() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        raise unittest.SkipTest("SM70 FP8 MoE cosine check requires an NVIDIA V100")


def _block_dequant(weight_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    e, n, k = weight_fp8.shape
    bn, bk = _BLOCK, _BLOCK
    w = weight_fp8.float().view(e, n // bn, bn, k // bk, bk)
    s = scale.float().view(e, n // bn, 1, k // bk, 1)
    return (w * s).reshape(e, n, k).to(torch.float16)


def _torch_moe(x, w1, w2, topk_w, topk_ids):
    tokens, hidden = x.shape
    out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x.device)
    for expert in range(w1.shape[0]):
        mask = topk_ids == expert
        if not mask.any():
            continue
        token_idx, slot_idx = mask.nonzero(as_tuple=True)
        y = F.linear(x[token_idx], w1[expert])
        gate, up = y.chunk(2, dim=-1)
        down = (F.silu(gate) * up) @ w2[expert].T
        out.index_add_(0, token_idx, down * topk_w[token_idx, slot_idx].unsqueeze(1))
    return out.to(x.dtype)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    left = a.float().reshape(-1)
    right = b.float().reshape(-1)
    return float(F.cosine_similarity(left[None, :], right[None, :], dim=1).item())


class TestSm70Fp8Moe(CustomTestCase):
    def _run_one(self, num_tokens: int) -> None:
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            fused_experts_impl,
        )

        torch.manual_seed(7)
        device = "cuda:0"
        x = torch.randn(num_tokens, _H, device=device, dtype=torch.float16) * 0.1
        w1_fp16 = torch.randn(_E, 2 * _I, _H, device=device, dtype=torch.float16) * 0.02
        w2_fp16 = torch.randn(_E, _H, _I, device=device, dtype=torch.float16) * 0.02
        scale1 = (
            torch.rand(
                _E, (2 * _I) // _BLOCK, _H // _BLOCK, device=device, dtype=torch.float32
            )
            * 0.05
            + 0.01
        )
        scale2 = (
            torch.rand(
                _E, _H // _BLOCK, _I // _BLOCK, device=device, dtype=torch.float32
            )
            * 0.05
            + 0.01
        )
        w1_q = torch.empty_like(w1_fp16, dtype=torch.float8_e4m3fn)
        w2_q = torch.empty_like(w2_fp16, dtype=torch.float8_e4m3fn)
        for e in range(_E):
            for ni, n0 in enumerate(range(0, 2 * _I, _BLOCK)):
                for ki, k0 in enumerate(range(0, _H, _BLOCK)):
                    block = w1_fp16[e, n0 : n0 + _BLOCK, k0 : k0 + _BLOCK].float()
                    w1_q[e, n0 : n0 + _BLOCK, k0 : k0 + _BLOCK] = (
                        block / scale1[e, ni, ki]
                    ).to(torch.float8_e4m3fn)
            for ni, n0 in enumerate(range(0, _H, _BLOCK)):
                for ki, k0 in enumerate(range(0, _I, _BLOCK)):
                    block = w2_fp16[e, n0 : n0 + _BLOCK, k0 : k0 + _BLOCK].float()
                    w2_q[e, n0 : n0 + _BLOCK, k0 : k0 + _BLOCK] = (
                        block / scale2[e, ni, ki]
                    ).to(torch.float8_e4m3fn)

        w1_ref = _block_dequant(w1_q, scale1)
        w2_ref = _block_dequant(w2_q, scale2)
        topk_ids = torch.randint(0, _E, (num_tokens, _K), device=device)
        topk_w = torch.softmax(torch.randn(num_tokens, _K, device=device), dim=-1).to(
            torch.float32
        )
        ref = _torch_moe(x, w1_ref, w2_ref, topk_w, topk_ids)
        got = fused_experts_impl(
            x.contiguous(),
            w1_q.contiguous().view(torch.uint8),
            w2_q.contiguous().view(torch.uint8),
            topk_w.contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            inplace=False,
            activation="silu",
            is_gated=True,
            w1_scale=scale1.contiguous(),
            w2_scale=scale2.contiguous(),
            block_shape=[128, 128],
            use_fp8_w8a16=True,
            filter_expert=False,
        )
        self.assertTrue(torch.isfinite(got).all())
        cosine = _cosine(got, ref)
        self.assertGreaterEqual(
            cosine, _COSINE_FLOOR, f"M={num_tokens} cosine={cosine:.6f}"
        )

    def test_m1(self):
        _skip_unless_sm70()
        self._run_one(1)

    def test_m8(self):
        _skip_unless_sm70()
        self._run_one(8)

    def test_m64(self):
        _skip_unless_sm70()
        self._run_one(64)

    def test_m2048(self):
        _skip_unless_sm70()
        self._run_one(2048)

    def test_microbench(self):
        _skip_unless_sm70()
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            fused_experts_impl,
        )

        torch.manual_seed(7)
        device = "cuda:0"
        rows = []
        for num_tokens in (1, 8, 64, 2048):
            x = torch.randn(num_tokens, _H, device=device, dtype=torch.float16) * 0.1
            w1 = torch.randint(
                0, 256, (_E, 2 * _I, _H), device=device, dtype=torch.uint8
            )
            w2 = torch.randint(0, 256, (_E, _H, _I), device=device, dtype=torch.uint8)
            scale1 = (
                torch.rand(
                    _E,
                    (2 * _I) // _BLOCK,
                    _H // _BLOCK,
                    device=device,
                    dtype=torch.float32,
                )
                * 0.05
                + 0.01
            )
            scale2 = (
                torch.rand(
                    _E, _H // _BLOCK, _I // _BLOCK, device=device, dtype=torch.float32
                )
                * 0.05
                + 0.01
            )
            topk_ids = torch.randint(0, _E, (num_tokens, _K), device=device)
            topk_w = torch.softmax(
                torch.randn(num_tokens, _K, device=device), dim=-1
            ).to(torch.float32)
            kwargs = dict(
                inplace=False,
                activation="silu",
                is_gated=True,
                w1_scale=scale1,
                w2_scale=scale2,
                block_shape=[128, 128],
                use_fp8_w8a16=True,
                filter_expert=False,
            )
            for _ in range(3):
                fused_experts_impl(x, w1, w2, topk_w, topk_ids.to(torch.int32), **kwargs)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                fused_experts_impl(x, w1, w2, topk_w, topk_ids.to(torch.int32), **kwargs)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 100.0
            rows.append((num_tokens, ms))
            print(f"SM70 FP8 MoE M={num_tokens} {ms:.3f} ms/iter", flush=True)
        self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()
