"""SM70 W8A16 block-FP8 MoE: FP16 activations over E4M3 expert weights.

Two kernels cover the same math on V100:

``turbomind``
    A grouped s884 HMMA GEMM that consumes the checkpoint bytes through the
    TurboMind converter layout. Weights are repacked once at load.

``triton``
    The in-tree ``fused_moe_kernel`` W8A16 branch, which software-decodes every
    E4M3 byte inside the K loop. It needs no extension and stays the fallback
    and the numerical reference.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_DEFAULT_OPS_PATH = (
    Path(__file__).resolve().parents[3] / "jit_kernel" / "_sm70_turbomind_v100.so"
)
_OPS_LOAD_ATTEMPTED = False
_OPS_AVAILABLE = False

_BLOCK = 128
# Slots the preallocated workspace covers. Decode CUDA graphs capture at most
# eight tokens, so a graph replay never reaches the transient branch.
_GRAPH_MAX_TOKENS = 32

_REQUIRED_OPS = (
    "fp8_prepare",
    "build_ptrs",
    "fp8_moe_gemm",
    "moe_permute_with_scratch",
    "moe_unpermute",
    "moe_permute_sort_workspace_size",
)


def can_use_sm70_fp8_moe(
    weight_block_size: Optional[list[int]],
) -> bool:
    """Return whether SM70 W8A16 block-FP8 MoE covers this quantization."""
    if not envs.SGLANG_SM70_FP8_MOE.get():
        return False
    if weight_block_size != [128, 128]:
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (7, 0)


def _candidate_ops_paths() -> list[Path]:
    """Resolve the TurboMind extension without requiring it in the first PYTHONPATH tree.

    Dest-dev checkouts rsync python/ without gitignored ``*.so``. Isolation (or
    another PYTHONPATH entry) may still hold ``_sm70_turbomind_v100.so``.
    """
    paths: list[Path] = []
    env = os.environ.get("SGLANG_SM70_TURBOMIND_OPS_PATH")
    if env:
        paths.append(Path(env))
    paths.append(_DEFAULT_OPS_PATH)
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if not entry:
            continue
        paths.append(Path(entry) / "sglang" / "jit_kernel" / "_sm70_turbomind_v100.so")
    seen: set[str] = set()
    ordered: list[Path] = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(path)
    return ordered


def _load_ops() -> bool:
    global _OPS_AVAILABLE, _OPS_LOAD_ATTEMPTED
    if _OPS_LOAD_ATTEMPTED:
        return _OPS_AVAILABLE
    _OPS_LOAD_ATTEMPTED = True
    last_exc: Optional[BaseException] = None
    for ops_path in _candidate_ops_paths():
        if not ops_path.is_file():
            continue
        try:
            torch.ops.load_library(str(ops_path))
            ops = torch.ops.sglang_sm70_turbomind
            missing = [name for name in _REQUIRED_OPS if not hasattr(ops, name)]
            if missing:
                raise RuntimeError(f"missing operators: {', '.join(missing)}")
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "SM70 TurboMind FP8 MoE operators unavailable at %s: %s",
                ops_path,
                exc,
            )
            continue
        logger.info("Loaded SM70 TurboMind FP8 MoE operators from %s", ops_path)
        _OPS_AVAILABLE = True
        return True
    logger.warning(
        "SM70 TurboMind FP8 MoE operators unavailable: %s",
        last_exc or "no _sm70_turbomind_v100.so on SGLANG_SM70_TURBOMIND_OPS_PATH, in-tree jit_kernel, or PYTHONPATH",
    )
    return False


def sm70_fp8_moe_backend() -> str:
    backend = envs.SGLANG_SM70_FP8_MOE_BACKEND.get().lower()
    if backend not in ("auto", "turbomind", "triton", "marlin"):
        raise ValueError(
            "SGLANG_SM70_FP8_MOE_BACKEND must be auto, turbomind, triton, "
            f"or marlin; got {backend!r}."
        )
    return backend


def can_use_sm70_fp8_moe_marlin(
    weight_block_size: Optional[list[int]],
) -> bool:
    """Opt-in Marlin FP8 MoE on SM70. TurboMind remains the auto default."""
    if not can_use_sm70_fp8_moe(weight_block_size):
        return False
    force = os.environ.get("SGLANG_FORCE_FP8_MARLIN", "0") == "1"
    backend = sm70_fp8_moe_backend()
    if not force and backend != "marlin":
        return False
    try:
        from sglang.srt.layers.quantization.marlin_utils import (
            _sm70_marlin_v100_repack_ops,
        )

        repack, _ = _sm70_marlin_v100_repack_ops()
        return repack is not None
    except Exception:
        return False


def can_use_sm70_fp8_moe_turbomind(
    weight_block_size: Optional[list[int]],
) -> bool:
    """Return whether the grouped TurboMind kernel should serve this layer."""
    if not can_use_sm70_fp8_moe(weight_block_size):
        return False
    backend = sm70_fp8_moe_backend()
    if backend == "triton":
        return False
    available = _load_ops()
    if backend == "turbomind" and not available:
        raise RuntimeError(
            "SGLANG_SM70_FP8_MOE_BACKEND=turbomind was requested, but the SM70 "
            "TurboMind extension could not be loaded. Build it with "
            "scripts/build_sm70_turbomind.py."
        )
    return available


def sm70_fp8_moe_turbomind_covers(moe_runner_config) -> bool:
    """Fail closed on any runner option the grouped kernel does not reproduce.

    The TurboMind path is a plain permute / gated GEMM / GEMM / weighted
    combine. Anything that rescales or reshapes that pipeline must keep using
    the Triton kernel, which threads every option through.
    """
    config = moe_runner_config
    return (
        config.activation == "silu"
        and config.is_gated
        and not config.apply_router_weight_on_input
        and not config.no_combine
        and config.routed_scaling_factor in (None, 1.0)
        and config.gemm1_alpha is None
        and config.gemm1_clamp_limit is None
        and config.swiglu_limit is None
        and config.wide_output_scale == 1.0
        and config.gate_up_input_scale == 1.0
    )


def _repack_experts(
    ops,
    weight: torch.Tensor,
    scale: torch.Tensor,
    interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Convert every expert in place and return the packed weight and scales.

    ``fp8_prepare`` returns a [K, N] packed weight with the same byte count as
    the [N, K] source, so the converted bytes go straight back into the
    checkpoint buffer. Converting all experts at once would need a second full
    copy of the MoE weights, which does not fit in the memory left after
    loading this model on a 32 GB card.
    """
    num_experts = weight.shape[0]
    raw = weight.view(torch.uint8) if weight.dtype == torch.float8_e4m3fn else weight
    packed_scales = None
    k_ld = q_ld = None
    for expert_id in range(num_experts):
        converted, scales, meta = ops.fp8_prepare(
            weight[expert_id],
            scale[expert_id].contiguous(),
            _BLOCK,
            interleave,
        )
        if packed_scales is None:
            k_ld, q_ld = int(meta[0].item()), int(meta[1].item())
            packed_scales = torch.empty(
                (num_experts, *scales.shape),
                dtype=scales.dtype,
                device=scales.device,
            )
        raw[expert_id].copy_(converted.view_as(raw[expert_id]))
        packed_scales[expert_id].copy_(scales)
        del converted, scales
    return raw, packed_scales, k_ld, q_ld


def prepare_sm70_fp8_moe_turbomind(layer: torch.nn.Module, top_k: int) -> None:
    """Repack expert weights into the TurboMind s884 layout at load time."""
    if not _load_ops():
        raise RuntimeError("SM70 TurboMind FP8 MoE operators are unavailable")
    ops = torch.ops.sglang_sm70_turbomind

    num_experts, w13_rows, hidden = layer.w13_weight.shape
    intermediate = w13_rows // 2

    # w13 stores gate rows then up rows. fp8_prepare's gated interleave splits
    # the output dimension in half and zips it, which is exactly that layout,
    # so no manual pre-interleave is needed here.
    w13_weight, w13_scales, w13_k_ld, w13_q_ld = _repack_experts(
        ops, layer.w13_weight.data, layer.w13_weight_scale_inv.data, interleave=True
    )
    torch.cuda.empty_cache()
    w2_weight, w2_scales, w2_k_ld, w2_q_ld = _repack_experts(
        ops, layer.w2_weight.data, layer.w2_weight_scale_inv.data, interleave=False
    )
    torch.cuda.empty_cache()

    layer.w13_weight = Parameter(w13_weight, requires_grad=False)
    layer.w2_weight = Parameter(w2_weight, requires_grad=False)
    # The packed scales are per output column, not per [128, 128] block, so they
    # replace rather than reuse the checkpoint scale buffers.
    layer.w13_weight_scale_inv = Parameter(w13_scales, requires_grad=False)
    layer.w2_weight_scale_inv = Parameter(w2_scales, requires_grad=False)

    w13_ptrs = ops.build_ptrs(
        layer.w13_weight, layer.w13_weight_scale_inv, w13_k_ld, w13_q_ld, num_experts
    )
    w2_ptrs = ops.build_ptrs(
        layer.w2_weight, layer.w2_weight_scale_inv, w2_k_ld, w2_q_ld, num_experts
    )
    layer.sm70_w13_ptrs_w = Parameter(w13_ptrs[0], requires_grad=False)
    layer.sm70_w13_ptrs_s = Parameter(w13_ptrs[1], requires_grad=False)
    layer.sm70_w2_ptrs_w = Parameter(w2_ptrs[0], requires_grad=False)
    layer.sm70_w2_ptrs_s = Parameter(w2_ptrs[1], requires_grad=False)

    layer.sm70_num_experts = num_experts
    layer.sm70_hidden_size = hidden
    layer.sm70_intermediate_size = intermediate
    layer.sm70_fp8_turbomind = True
    layer.sm70_top_k = top_k

    device = layer.w13_weight.device
    # The dispatcher rewrites non-local experts to -1. Route them to one extra
    # sentinel expert and let the permute kernel's expert map push them past
    # the last real expert offset, so their rows are never multiplied.
    layer.sm70_sentinel_expert = num_experts
    expert_map = torch.full((num_experts + 1,), -1, dtype=torch.int32, device=device)
    expert_map[:num_experts] = torch.arange(
        num_experts, dtype=torch.int32, device=device
    )
    layer.sm70_expert_map = expert_map
    layer.sm70_map_num_experts = num_experts + 1
    # Reserve the decode workspaces here, never on first use. A lazy allocation
    # would land in whichever CUDA graph happened to capture first, and every
    # other graph would then replay against another graph's private pool.
    _reserve_graph_buffers(layer, top_k, device)


def _get_buffers(layer: torch.nn.Module, tokens: int, top_k: int, device):
    """Reuse pinned workspaces under the CUDA-graph batch sizes.

    Prefill workspaces stay transient: one persistent large set per MoE layer
    would exhaust VRAM before the first request.
    """
    hidden = layer.sm70_hidden_size
    intermediate = layer.sm70_intermediate_size
    num_experts = layer.sm70_num_experts
    slots = tokens * top_k

    if tokens <= _GRAPH_MAX_TOKENS and top_k == layer.sm70_top_k:
        cache = layer.sm70_buffers
        return {
            "out": cache["out"][:tokens],
            "permuted": cache["permuted"][:slots],
            "gate_up": cache["gate_up"][:slots],
            "sorted_output": cache["sorted_output"][:slots],
            "offsets64": cache["offsets64"],
            "offsets32": cache["offsets32"],
            "inverse": cache["inverse"][:tokens],
            "ids32": cache["ids32"][:tokens],
            "token_expert": cache["token_expert"][:tokens],
            "permuted_idx": cache["permuted_idx"][:slots],
            "workspace": cache["workspace"],
            "permuted_experts": cache["permuted_experts"][:tokens],
            "sorted_rows": cache["sorted_rows"][:tokens],
            "ids_for_sort": cache["ids_for_sort"][:tokens],
        }

    ops = torch.ops.sglang_sm70_turbomind
    return {
        "out": torch.empty(tokens, hidden, dtype=torch.float16, device=device),
        "permuted": torch.empty(slots, hidden, dtype=torch.float16, device=device),
        "gate_up": torch.empty(slots, intermediate, dtype=torch.float16, device=device),
        "sorted_output": torch.empty(
            slots, hidden, dtype=torch.float16, device=device
        ),
        "offsets64": torch.empty(num_experts + 1, dtype=torch.int64, device=device),
        "offsets32": torch.empty(num_experts + 1, dtype=torch.int32, device=device),
        "inverse": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
        "ids32": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
        "token_expert": torch.arange(
            slots, dtype=torch.int32, device=device
        ).view(tokens, top_k),
        "permuted_idx": torch.empty(slots, dtype=torch.int32, device=device),
        "workspace": torch.empty(
            ops.moe_permute_sort_workspace_size(slots, layer.sm70_map_num_experts),
            dtype=torch.int8,
            device=device,
        ),
        "permuted_experts": torch.empty(
            tokens, top_k, dtype=torch.int32, device=device
        ),
        "sorted_rows": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
        "ids_for_sort": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
    }


def _reserve_graph_buffers(layer: torch.nn.Module, top_k: int, device) -> None:
    ops = torch.ops.sglang_sm70_turbomind
    tokens = _GRAPH_MAX_TOKENS
    slots = tokens * top_k
    hidden = layer.sm70_hidden_size
    intermediate = layer.sm70_intermediate_size
    num_experts = layer.sm70_num_experts
    layer.sm70_buffers = {
        "out": torch.empty(tokens, hidden, dtype=torch.float16, device=device),
        "permuted": torch.empty(slots, hidden, dtype=torch.float16, device=device),
        "gate_up": torch.empty(slots, intermediate, dtype=torch.float16, device=device),
        "sorted_output": torch.empty(
            slots, hidden, dtype=torch.float16, device=device
        ),
        "offsets64": torch.empty(num_experts + 1, dtype=torch.int64, device=device),
        "offsets32": torch.empty(num_experts + 1, dtype=torch.int32, device=device),
        "inverse": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
        "ids32": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
        "token_expert": torch.arange(
            slots, dtype=torch.int32, device=device
        ).view(tokens, top_k),
        "permuted_idx": torch.empty(slots, dtype=torch.int32, device=device),
        "workspace": torch.empty(
            ops.moe_permute_sort_workspace_size(slots, layer.sm70_map_num_experts),
            dtype=torch.int8,
            device=device,
        ),
        "permuted_experts": torch.empty(
            tokens, top_k, dtype=torch.int32, device=device
        ),
        "sorted_rows": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
        "ids_for_sort": torch.empty(tokens, top_k, dtype=torch.int32, device=device),
    }


def apply_sm70_fp8_moe_turbomind(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    ops = torch.ops.sglang_sm70_turbomind
    tokens = x.shape[0]
    top_k = topk_ids.shape[1]
    device = x.device
    hidden = layer.sm70_hidden_size

    if tokens == 0:
        return torch.zeros(0, hidden, dtype=torch.float16, device=device)

    buffers = _get_buffers(layer, tokens, top_k, device)
    out = buffers["out"]
    out.zero_()

    ids32 = buffers["ids32"]
    ids32.copy_(topk_ids)
    ids32.masked_fill_(ids32.lt(0), layer.sm70_sentinel_expert)

    ops.moe_permute_with_scratch(
        x,
        ids32,
        buffers["token_expert"],
        layer.sm70_expert_map,
        layer.sm70_map_num_experts,
        layer.sm70_num_experts,
        top_k,
        buffers["permuted"],
        buffers["offsets64"],
        buffers["inverse"],
        buffers["permuted_idx"],
        buffers["workspace"],
        buffers["permuted_experts"],
        buffers["sorted_rows"],
        buffers["ids_for_sort"],
    )
    buffers["offsets32"].copy_(buffers["offsets64"])

    ops.fp8_moe_gemm(
        buffers["gate_up"],
        buffers["permuted"],
        buffers["offsets32"],
        layer.sm70_w13_ptrs_w,
        layer.sm70_w13_ptrs_s,
        layer.sm70_num_experts,
        hidden,
        2 * layer.sm70_intermediate_size,
        _BLOCK,
        True,
    )
    ops.fp8_moe_gemm(
        buffers["sorted_output"],
        buffers["gate_up"],
        buffers["offsets32"],
        layer.sm70_w2_ptrs_w,
        layer.sm70_w2_ptrs_s,
        layer.sm70_num_experts,
        layer.sm70_intermediate_size,
        hidden,
        _BLOCK,
        False,
    )
    ops.moe_unpermute(
        buffers["sorted_output"],
        topk_weights,
        buffers["inverse"],
        buffers["offsets64"],
        top_k,
        out,
    )
    return out
