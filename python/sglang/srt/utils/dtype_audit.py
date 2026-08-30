"""Raise if any module output is bfloat16. V100 has no BF16 tensor cores."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


def install_bf16_audit(module: nn.Module) -> List[torch.utils.hooks.RemovableHandle]:
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _check(name: str, _mod: nn.Module, _inputs, output) -> None:
        tensors = []
        if torch.is_tensor(output):
            tensors = [output]
        elif isinstance(output, (tuple, list)):
            tensors = [t for t in output if torch.is_tensor(t)]
        for t in tensors:
            if t.dtype == torch.bfloat16:
                raise RuntimeError(
                    f"dtype_audit: {name} produced bfloat16 {tuple(t.shape)}; "
                    "V100 cannot run BF16 GEMM"
                )

    for name, child in module.named_modules():
        handles.append(child.register_forward_hook(lambda m, i, o, n=name: _check(n, m, i, o)))
    return handles
