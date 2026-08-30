"""sm70 HC mix: torch.compile GEMM path vs Triton persistent kernel.

Flash-Next decode was 38% `_hc_mix_persistent_kernel`. On exact sm70 the
persistent path is disabled so mix uses volta s884 GEMM. This check keeps
the two implementations within 1e-3 cosine on Qwen4 GR shapes.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="HC mix sm70 cosine check requires an NVIDIA V100",
)

_COSINE_FLOOR = 1.0 - 1e-3
_HC, _HS, _LOW = 4, 2560, 320


def _mix_compute(x, w_down, w_up, hc, hs):
    t = F.silu(F.linear(x, w_down) / hc)
    t = torch.sigmoid(F.linear(t, w_up))
    return (t.unflatten(-1, (hc, hs)) * x.unflatten(-1, (hc, hs))).mean(dim=-2)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    left = a.float().reshape(-1)
    right = b.float().reshape(-1)
    return float(F.cosine_similarity(left[None, :], right[None, :], dim=1).item())


@pytest.mark.parametrize("rows", [1, 8])
def test_sm70_skips_persistent_mix_and_matches_triton(rows):
    from sglang.srt.layers.hc_mix_triton import (
        fused_hc_mix,
        fused_hc_mix_supported,
    )

    torch.manual_seed(7)
    device = "cuda:0"
    k = _HC * _HS
    x = torch.randn(rows, k, device=device, dtype=torch.float16)
    w_down = torch.randn(_LOW, k, device=device, dtype=torch.float16) * 0.02
    w_up = torch.randn(k, _LOW, device=device, dtype=torch.float16) * 0.02

    assert fused_hc_mix_supported(x, w_down, w_up) is False

    ref = fused_hc_mix(x, w_down, w_up, _HC, _HS)
    got = _mix_compute(x, w_down, w_up, _HC, _HS)
    assert torch.isfinite(got).all()
    cosine = _cosine(got, ref)
    assert cosine >= _COSINE_FLOOR, f"rows={rows} cosine={cosine:.6f}"
