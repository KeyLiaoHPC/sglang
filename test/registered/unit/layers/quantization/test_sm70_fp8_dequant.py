"""Exactness of the SM70 E4M3FN software decode used by W8A16 MoE."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.layers.attention.triton_ops.fp8_sm70 import e4m3fn_uint8_to_fp16_div256
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_NAN_BYTES = (0x7F, 0xFF)


class TestSm70Fp8Dequant(CustomTestCase):
    def test_bit_reinterpret_matches_torch_e4m3fn(self):
        raw = torch.arange(256, dtype=torch.int64).to(torch.uint8)
        decoded = e4m3fn_uint8_to_fp16_div256(raw).float() * 256.0
        ref = raw.view(torch.float8_e4m3fn).float()
        finite = torch.tensor(
            [b not in _NAN_BYTES for b in range(256)], dtype=torch.bool
        )
        self.assertTrue(torch.isfinite(decoded[finite]).all())
        torch.testing.assert_close(
            decoded[finite], ref[finite], rtol=0.0, atol=0.0
        )
        self.assertEqual(float(decoded[0]), 0.0)
        self.assertEqual(float(decoded[0x80]), 0.0)


if __name__ == "__main__":
    unittest.main()
