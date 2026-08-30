"""Minimal parallel-context shim for Qwen4-Exp on this fork."""

from __future__ import annotations

from types import SimpleNamespace

from sglang.srt.distributed import get_tensor_model_parallel_world_size
from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size


def get_parallel():
    return SimpleNamespace(
        attn_tp_size=get_attention_tp_size(),
        attn_tp_rank=get_attention_tp_rank(),
        tp_size=get_tensor_model_parallel_world_size(),
        enable_dp_lm_head=False,
    )


def get_model():
    return SimpleNamespace(quantization=None)
