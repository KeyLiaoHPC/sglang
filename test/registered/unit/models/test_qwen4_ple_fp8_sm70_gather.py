"""SM70 PLE FP8 gather vs a torch dequant reference, including weight_scale."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

_COSINE_FLOOR = 1.0 - 1e-3


class TestQwen4PleFp8Sm70Gather(CustomTestCase):
    def test_gather_matches_torch(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            7,
            0,
        ):
            self.skipTest("SM70 PLE FP8 gather requires an NVIDIA V100")

        from sglang.srt.models.qwen4_exp import (
            _gather_ple_embedding_from_pinned_kernel_sm70,
        )

        torch.manual_seed(7)
        rows, dim = 64, 160
        table = torch.randn(rows, dim, dtype=torch.float32)
        table_fp8 = table.to(torch.float8_e4m3fn)
        scale = torch.tensor([1.375], dtype=torch.bfloat16)
        ids = torch.tensor([0, 3, 17, 63, 8, 8], dtype=torch.int64, device="cuda")
        host = table_fp8.cpu().pin_memory()
        out = torch.empty(ids.numel(), dim, dtype=torch.float16, device="cuda")
        _gather_ple_embedding_from_pinned_kernel_sm70[(ids.numel(),)](
            host.data_ptr(),
            ids,
            out,
            embedding_dim=dim,
            tp_vocab_start=0,
            tp_vocab_end=rows,
            BLOCK_D=256,
        )
        got = out.float() * scale.float().item()
        ref = table_fp8.float()[ids.cpu()].to("cuda") * scale.float().item()
        self.assertTrue(torch.isfinite(got).all())
        cosine = float(
            F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1), dim=1).item()
        )
        self.assertGreaterEqual(cosine, _COSINE_FLOOR, f"cosine={cosine:.6f}")


if __name__ == "__main__":
    unittest.main()
