"""SM70 TurboMind grouped block-FP8 MoE vs a torch block-dequant reference.

The grouped kernel keeps expert weights in E4M3 and runs s884 HMMA over them,
while the Triton path in ``test_sm70_fp8_moe.py`` software-decodes every byte.
Both must land on the same reference, including when expert parallelism marks
most routed slots as remote.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

_COSINE_FLOOR = 1.0 - 1e-3
_BLOCK = 128
_E, _H, _I, _K = 8, 2560, 640, 10
_OPS_PATH = (
    Path(__file__).resolve().parents[5]
    / "python/sglang/jit_kernel/_sm70_turbomind_v100.so"
)


def _skip_unless_ready():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        raise unittest.SkipTest("SM70 TurboMind FP8 MoE requires an NVIDIA V100")
    path = Path(os.environ.get("SGLANG_SM70_TURBOMIND_OPS_PATH", _OPS_PATH))
    if not path.is_file():
        raise unittest.SkipTest(f"TurboMind extension not built at {path}")
    torch.ops.load_library(str(path))
    ops = torch.ops.sglang_sm70_turbomind
    if not hasattr(ops, "fp8_moe_gemm"):
        raise unittest.SkipTest("fp8_moe_gemm is not registered in the extension")
    return ops


def _block_dequant(weight_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    e, n, k = weight_fp8.shape
    w = weight_fp8.float().view(e, n // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK)
    s = scale.float().view(e, n // _BLOCK, 1, k // _BLOCK, 1)
    return (w * s).reshape(e, n, k).to(torch.float16)


def _quantize(weight_fp16: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(weight_fp16, dtype=torch.float8_e4m3fn)
    e, n, k = weight_fp16.shape
    for expert in range(e):
        for ni, n0 in enumerate(range(0, n, _BLOCK)):
            for ki, k0 in enumerate(range(0, k, _BLOCK)):
                block = weight_fp16[expert, n0 : n0 + _BLOCK, k0 : k0 + _BLOCK].float()
                out[expert, n0 : n0 + _BLOCK, k0 : k0 + _BLOCK] = (
                    block / scale[expert, ni, ki]
                ).to(torch.float8_e4m3fn)
    return out


def _torch_moe(x, w1, w2, topk_w, topk_ids):
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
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
    left, right = a.float().reshape(-1), b.float().reshape(-1)
    return float(F.cosine_similarity(left[None, :], right[None, :], dim=1).item())


class TestSm70Fp8MoeTurbomind(CustomTestCase):
    def _build(self, ops, device):
        torch.manual_seed(7)
        w13 = torch.randn(_E, 2 * _I, _H, device=device, dtype=torch.float16) * 0.02
        w2 = torch.randn(_E, _H, _I, device=device, dtype=torch.float16) * 0.02
        s13 = (
            torch.rand(
                _E, (2 * _I) // _BLOCK, _H // _BLOCK, device=device, dtype=torch.float32
            )
            * 0.05
            + 0.01
        )
        s2 = (
            torch.rand(
                _E, _H // _BLOCK, _I // _BLOCK, device=device, dtype=torch.float32
            )
            * 0.05
            + 0.01
        )
        q13, q2 = _quantize(w13, s13), _quantize(w2, s2)
        ref13, ref2 = _block_dequant(q13, s13), _block_dequant(q2, s2)

        packed = {}
        for name, weight, scale, interleave in (
            ("w13", q13, s13, True),
            ("w2", q2, s2, False),
        ):
            weights, scales, k_ld, q_ld = [], [], None, None
            for expert in range(_E):
                converted, expert_scales, meta = ops.fp8_prepare(
                    weight[expert].contiguous(),
                    scale[expert].contiguous(),
                    _BLOCK,
                    interleave,
                )
                if k_ld is None:
                    k_ld, q_ld = int(meta[0].item()), int(meta[1].item())
                weights.append(converted)
                scales.append(expert_scales)
            stacked_w = torch.stack(weights).contiguous()
            stacked_s = torch.stack(scales).contiguous()
            ptrs = ops.build_ptrs(stacked_w, stacked_s, k_ld, q_ld, _E)
            packed[name] = (stacked_w, stacked_s, ptrs[0], ptrs[1])
        return packed, ref13, ref2

    def _apply(self, ops, packed, x, topk_w, topk_ids):
        device = x.device
        tokens, top_k = topk_ids.shape
        slots = tokens * top_k
        expert_map = torch.full((_E + 1,), -1, dtype=torch.int32, device=device)
        expert_map[:_E] = torch.arange(_E, dtype=torch.int32, device=device)
        ids32 = topk_ids.to(torch.int32).clone()
        ids32.masked_fill_(ids32.lt(0), _E)

        out = torch.zeros(tokens, _H, dtype=torch.float16, device=device)
        permuted = torch.empty(slots, _H, dtype=torch.float16, device=device)
        gate_up = torch.empty(slots, _I, dtype=torch.float16, device=device)
        sorted_output = torch.empty(slots, _H, dtype=torch.float16, device=device)
        offsets64 = torch.empty(_E + 1, dtype=torch.int64, device=device)
        offsets32 = torch.empty(_E + 1, dtype=torch.int32, device=device)
        inverse = torch.empty(tokens, top_k, dtype=torch.int32, device=device)
        token_expert = torch.arange(slots, dtype=torch.int32, device=device).view(
            tokens, top_k
        )
        ops.moe_permute_with_scratch(
            x,
            ids32,
            token_expert,
            expert_map,
            _E + 1,
            _E,
            top_k,
            permuted,
            offsets64,
            inverse,
            torch.empty(slots, dtype=torch.int32, device=device),
            torch.empty(
                ops.moe_permute_sort_workspace_size(slots, _E + 1),
                dtype=torch.int8,
                device=device,
            ),
            torch.empty(tokens, top_k, dtype=torch.int32, device=device),
            torch.empty(tokens, top_k, dtype=torch.int32, device=device),
            torch.empty(tokens, top_k, dtype=torch.int32, device=device),
        )
        offsets32.copy_(offsets64)
        ops.fp8_moe_gemm(
            gate_up, permuted, offsets32, packed["w13"][2], packed["w13"][3],
            _E, _H, 2 * _I, _BLOCK, True,
        )
        ops.fp8_moe_gemm(
            sorted_output, gate_up, offsets32, packed["w2"][2], packed["w2"][3],
            _E, _I, _H, _BLOCK, False,
        )
        ops.moe_unpermute(sorted_output, topk_w, inverse, offsets64, top_k, out)
        return out

    def _run_one(self, num_tokens: int, invalid_frac: float = 0.0) -> None:
        ops = _skip_unless_ready()
        device = "cuda:0"
        packed, ref13, ref2 = self._build(ops, device)

        torch.manual_seed(num_tokens + 1)
        x = torch.randn(num_tokens, _H, device=device, dtype=torch.float16) * 0.1
        topk_ids = torch.randint(0, _E, (num_tokens, _K), device=device)
        if invalid_frac:
            remote = torch.rand(num_tokens, _K, device=device) < invalid_frac
            topk_ids = torch.where(remote, torch.full_like(topk_ids, -1), topk_ids)
        topk_w = torch.softmax(
            torch.randn(num_tokens, _K, device=device), dim=-1
        ).to(torch.float32)

        reference = _torch_moe(x, ref13, ref2, topk_w, topk_ids)
        got = self._apply(ops, packed, x, topk_w, topk_ids)
        self.assertTrue(torch.isfinite(got).all())
        cosine = _cosine(got, reference)
        self.assertGreaterEqual(
            cosine,
            _COSINE_FLOOR,
            f"M={num_tokens} invalid_frac={invalid_frac} cosine={cosine:.6f}",
        )

    def test_m1(self):
        self._run_one(1)

    def test_m2(self):
        self._run_one(2)

    def test_m4(self):
        self._run_one(4)

    def test_m8(self):
        self._run_one(8)

    def test_m64(self):
        self._run_one(64)

    def test_m2048(self):
        self._run_one(2048)

    def test_expert_parallel_m1(self):
        # EP8 with top_k 10 leaves roughly one local expert per token.
        self._run_one(1, invalid_frac=0.875)

    def test_expert_parallel_m2048(self):
        self._run_one(2048, invalid_frac=0.875)


if __name__ == "__main__":
    unittest.main()
