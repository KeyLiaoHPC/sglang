"""Elementwise helpers used by Qwen4-Exp. Torch fallback on sm70."""

from __future__ import annotations

import torch


def fused_sigmoid_mul(
    x: torch.Tensor, gate: torch.Tensor, inplace: bool = False
) -> torch.Tensor:
    """y = x * sigmoid(gate). Bounded GDN/QSA output gate (not SiLU)."""
    y = x * torch.sigmoid(gate)
    if inplace:
        x.copy_(y)
        return x
    return y
