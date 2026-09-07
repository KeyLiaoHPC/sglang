"""Minimal parallel-context shim for Qwen4-Exp / GLM-5.3-Flash on this fork.

Imports are deferred so this module can be referenced from configs without
creating a configs <-> server_args <-> dp_attention cycle.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace


def get_parallel():
    from sglang.srt.distributed import get_tensor_model_parallel_world_size
    from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size
    from sglang.srt.server_args import get_global_server_args

    try:
        from sglang.srt.distributed.parallel_state import get_attn_tp_group

        attn_tp_group = get_attn_tp_group()
    except Exception:
        attn_tp_group = None
    try:
        from sglang.srt.distributed.parallel_state import (
            get_moe_expert_parallel_world_size,
        )

        moe_ep_size = int(get_moe_expert_parallel_world_size())
    except Exception:
        moe_ep_size = 1
    enable_dp_lm_head = False
    try:
        enable_dp_lm_head = bool(
            getattr(get_global_server_args(), "enable_dp_lm_head", False)
        )
    except Exception:
        enable_dp_lm_head = False
    try:
        tp_size = get_tensor_model_parallel_world_size()
    except Exception:
        tp_size = 1
    try:
        attn_tp_size = get_attention_tp_size()
        attn_tp_rank = get_attention_tp_rank()
    except Exception:
        attn_tp_size = tp_size
        attn_tp_rank = 0
    return SimpleNamespace(
        attn_tp_size=attn_tp_size,
        attn_tp_rank=attn_tp_rank,
        tp_size=tp_size,
        enable_dp_lm_head=enable_dp_lm_head,
        attn_tp_group=attn_tp_group,
        moe_ep_size=moe_ep_size,
    )


def get_model():
    return SimpleNamespace(quantization=None)


def get_spec():
    try:
        from sglang.srt.server_args import get_global_server_args

        algo = get_global_server_args().speculative_algorithm
    except Exception:
        algo = None
    return SimpleNamespace(speculative_algorithm=algo)


def get_mm():
    return SimpleNamespace(mm_enable_dp_encoder=False)


class _ForwardScope:
    @contextmanager
    def scoped(self, **_kwargs):
        yield


def get_forward():
    return _ForwardScope()
