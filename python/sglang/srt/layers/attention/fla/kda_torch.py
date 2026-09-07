# SPDX-License-Identifier: Apache-2.0
"""FP32 KDA recurrence matching llama.cpp ``ggml_gated_delta_net`` (KDA=true).

CPU: llama.cpp/ggml/src/ggml-cpu/ops.cpp
     ``ggml_compute_forward_gated_delta_net_one_chunk``
CUDA: llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cu (FP32 warp reduce, sm70-safe)

State layout is S[n, h, v, k] with per-key decay:
    S[v, k] *= exp(g[k])
    delta[v] = (v[v] - sum_k S[v, k] * k[k]) * beta
    S[v, k] += k[k] * delta[v]
    o[v] = scale * sum_k S[v, k] * q[k]
``g`` is already activated (log-space). ``beta`` is already sigmoided.
Q/K L2 uses the FLA kernel convention ``x / sqrt(sum(x*x) + eps)``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def l2norm_fla(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def glm_kda_gate(
    raw_g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float = -5.0,
) -> torch.Tensor:
    """GLM safe gate: lower_bound * sigmoid(exp(A_log) * (raw + dt_bias))."""
    h, kdim = raw_g.shape[-2], raw_g.shape[-1]
    a = A_log.float().reshape(-1)[:h].view(1, 1, h, 1)
    bias = dt_bias.float().reshape(-1)[: h * kdim].view(1, 1, h, kdim)
    return lower_bound * torch.sigmoid(torch.exp(a) * (raw_g.float() + bias))


def kimi_kda_gate(
    raw_g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> torch.Tensor:
    """Kimi / fused_sigmoid default: -exp(A_log) * softplus(raw + dt_bias)."""
    h, kdim = raw_g.shape[-2], raw_g.shape[-1]
    a = A_log.float().reshape(-1)[:h].view(1, 1, h, 1)
    bias = dt_bias.float().reshape(-1)[: h * kdim].view(1, 1, h, kdim)
    return -torch.exp(a) * F.softplus(raw_g.float() + bias)


def llama_cpp_kda_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Token-loop KDA matching llama.cpp. Returns ``(o, final_state)``.

    q/k/v/g: ``[B, T, H, D]``. beta: ``[B, T, H]`` (or ``[B, T, H, 1]``).
    initial_state: ``[N, H, V, K]`` with V=K=D. Packed varlen uses B=1.
    """
    if q.dim() != 4:
        raise ValueError(f"q must be [B,T,H,D], got {tuple(q.shape)}")
    bsz, tlen, n_heads, dim = q.shape
    if scale is None:
        scale = dim**-0.5

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    if bf.dim() == 4:
        bf = bf.squeeze(-1)

    if use_qk_l2norm_in_kernel:
        qf = l2norm_fla(qf, eps)
        kf = l2norm_fla(kf, eps)

    if cu_seqlens is None:
        n_seq = bsz
        cu_list = None
    else:
        cu = cu_seqlens.to(device=q.device, dtype=torch.int64)
        n_seq = int(cu.numel() - 1)
        cu_list = cu.tolist()
        if bsz != 1:
            raise ValueError("varlen KDA reference requires packed batch size 1")

    if initial_state is None:
        state = torch.zeros(
            n_seq, n_heads, dim, dim, device=q.device, dtype=torch.float32
        )
    else:
        state = initial_state.float().clone()
        if tuple(state.shape[-2:]) != (dim, dim):
            raise ValueError(f"state last dims must be [{dim},{dim}], got {tuple(state.shape)}")

    out = torch.empty(bsz, tlen, n_heads, dim, device=q.device, dtype=q.dtype)

    def _one_seq(q_s, k_s, v_s, g_s, b_s, s_h):
        # s_h: [H, V, K]
        seq_t = q_s.shape[0]
        outs = q_s.new_empty(seq_t, n_heads, dim)
        for ti in range(seq_t):
            s_h = s_h * torch.exp(g_s[ti])[:, None, :]
            kt = k_s[ti]
            kv = torch.einsum("hvk,hk->hv", s_h, kt)
            delta = (v_s[ti] - kv) * b_s[ti][:, None]
            s_h = s_h + delta[:, :, None] * kt[:, None, :]
            outs[ti] = scale * torch.einsum("hvk,hk->hv", s_h, q_s[ti])
        return outs, s_h

    if cu_list is None:
        for n in range(bsz):
            step_out, state[n] = _one_seq(
                qf[n], kf[n], vf[n], gf[n], bf[n], state[n]
            )
            out[n] = step_out.to(dtype=q.dtype)
    else:
        for n in range(n_seq):
            start, end = int(cu_list[n]), int(cu_list[n + 1])
            step_out, state[n] = _one_seq(
                qf[0, start:end],
                kf[0, start:end],
                vf[0, start:end],
                gf[0, start:end],
                bf[0, start:end],
                state[n],
            )
            out[0, start:end] = step_out.to(dtype=q.dtype)

    return out, state


def llama_cpp_kda_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One token per sequence; graph-safe (no host sync).

    q/k/v/g: ``[N, H, D]`` or packed ``[1, N, H, D]``. beta: ``[N, H]`` or
    ``[1, N, H]``. initial_state: ``[N, H, V, K]``. Returns ``(o, state)``
    with ``o`` matching q's rank.
    """
    packed = q.dim() == 4
    if packed:
        if q.shape[0] != 1:
            raise ValueError(f"packed decode expects B=1, got {tuple(q.shape)}")
        q, k, v, g = q[0], k[0], v[0], g[0]
        if beta.shape[0] == 1:
            beta = beta[0]
    if q.dim() != 3:
        raise ValueError(f"decode q must be [N,H,D], got {tuple(q.shape)}")
    ntok, n_heads, dim = q.shape
    if scale is None:
        scale = dim**-0.5

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    if bf.dim() == 3:
        bf = bf.squeeze(-1)
    if use_qk_l2norm_in_kernel:
        qf = l2norm_fla(qf, eps)
        kf = l2norm_fla(kf, eps)

    # S[v, k] *= exp(g[k]); same as the per-token loop with T=1.
    s_h = initial_state.float() * torch.exp(gf).unsqueeze(-2)
    kv = torch.einsum("nhvk,nhk->nhv", s_h, kf)
    delta = (vf - kv) * bf.unsqueeze(-1)
    s_h = s_h + delta.unsqueeze(-1) * kf.unsqueeze(-2)
    out = (scale * torch.einsum("nhvk,nhk->nhv", s_h, qf)).to(dtype=q.dtype)
    if packed:
        out = out.unsqueeze(0)
    return out, s_h
