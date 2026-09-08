from typing import Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu

if not is_cpu():
    from sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from sglang.srt.layers.attention.fla.kda import chunk_kda
    from sglang.srt.layers.attention.fla.kda_torch import (
        glm_kda_gate,
        kimi_kda_gate,
        llama_cpp_kda_decode_step,
        llama_cpp_kda_recurrent,
    )
    from sglang.srt.layers.attention.fla.utils import is_tf32_supported
else:
    is_tf32_supported = True

# llama.cpp uses recurrent (not chunk) for n_tokens==1; KDA chunk size there is 16.
_SM70_RECURRENT_MAX_T = 16


def _max_token_len(q: torch.Tensor, query_start_loc: Optional[torch.Tensor]) -> int:
    if query_start_loc is None:
        return int(q.shape[1])
    lens = query_start_loc[1:] - query_start_loc[:-1]
    return int(lens.max().item()) if lens.numel() else int(q.shape[1])


def _gate_as_q_shape(a: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    if a.shape == q.shape:
        return a
    return a.reshape(q.shape)


def _activate_gate(
    raw_g: torch.Tensor,
    q: torch.Tensor,
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    lower_bound: Optional[float],
) -> torch.Tensor:
    g = _gate_as_q_shape(raw_g, q)
    if A_log is None:
        return g
    if lower_bound is not None:
        return glm_kda_gate(g, A_log, dt_bias, float(lower_bound)).to(dtype=g.dtype)
    return kimi_kda_gate(g, A_log, dt_bias).to(dtype=g.dtype)


def _live_kda_cache_indices(
    cache_indices: torch.Tensor, ssm_states: torch.Tensor
) -> torch.Tensor:
    """Return slot indices that CUDA-graph replay will keep refreshing.

    Graph capture records ops on the *storage* of ``idx``. ``tensor.to(int64)``
    from an int32 slot list allocates a new buffer; replay then keeps reading
    the captured dummy slots and never writes the live request's KDA state.
    GLM-5.3 MLA has ``qk_rope_head_dim=0``, so a frozen KDA slot is enough
    to rewrite the same page and then lock into a short token loop.

    Padding must use reserved slot 0 (mamba pool dummy), not ``-1``.
    ``index_select(-1)`` writes the last allocatable slot, which can belong
    to a real request.
    """
    if cache_indices.device != ssm_states.device:
        cache_indices = cache_indices.to(device=ssm_states.device)
    if cache_indices.dtype != torch.int64:
        cache_indices = cache_indices.to(dtype=torch.int64)
    # In-place so CUDA-graph replay keeps this storage. ``clamp()`` would
    # allocate a new output and can freeze the captured dummy slots.
    cache_indices.clamp_(min=0)
    return cache_indices


def _torch_kda_decode_with_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    idx = _live_kda_cache_indices(cache_indices, ssm_states)
    packed = ssm_states.index_select(0, idx)
    out, packed = llama_cpp_kda_decode_step(
        q,
        k,
        v,
        g,
        beta,
        initial_state=packed,
        use_qk_l2norm_in_kernel=True,
    )
    if packed.dtype != ssm_states.dtype:
        packed = packed.to(dtype=ssm_states.dtype)
    ssm_states.index_copy_(0, idx, packed.contiguous())
    return out


def _torch_kda_with_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: Optional[torch.Tensor],
) -> torch.Tensor:
    idx = _live_kda_cache_indices(cache_indices, ssm_states)
    packed = ssm_states.index_select(0, idx)
    out, packed = llama_cpp_kda_recurrent(
        q,
        k,
        v,
        g,
        beta,
        initial_state=packed,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=query_start_loc,
    )
    if packed.dtype != ssm_states.dtype:
        packed = packed.to(dtype=ssm_states.dtype)
    ssm_states.index_copy_(0, idx, packed.contiguous())
    return out


class TritonKDAKernel(LinearAttnKernelBase):
    """Triton-based kernel for KDA (Kimi Delta Attention) linear attention."""

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        lower_bound = kwargs.get("lower_bound")
        # V100 Triton recurrent is ~1e5 small vs llama.cpp. Decode is one
        # token per sequence; use the graph-safe FP32 vectorized step.
        if not is_tf32_supported:
            g_act = _activate_gate(a, q, A_log, dt_bias, lower_bound)
            mean_buf = kwargs.get("probe_gate_mean")
            sat_buf = kwargs.get("probe_gate_sat")
            if mean_buf is not None and sat_buf is not None:
                from sglang.srt.layers.attention.glm53_cache_check import (
                    write_kda_gate_probe,
                )

                write_kda_gate_probe(mean_buf, sat_buf, g_act)
            beta = torch.sigmoid(b.float()).to(dtype=q.dtype)
            return _torch_kda_decode_with_cache(
                q,
                k,
                v,
                g_act,
                beta,
                ssm_states,
                cache_indices,
            )
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=True,
            lower_bound=lower_bound,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        g_act = _activate_gate(g, q, A_log, dt_bias, lower_bound)
        max_t = _max_token_len(q, query_start_loc)
        if (not is_tf32_supported) and max_t <= _SM70_RECURRENT_MAX_T:
            return _torch_kda_with_cache(
                q,
                k,
                v,
                g_act,
                beta,
                ssm_states,
                cache_indices,
                query_start_loc,
            )
        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g_act,
            beta=beta,
            initial_state=ssm_states,
            initial_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=query_start_loc,
        )
