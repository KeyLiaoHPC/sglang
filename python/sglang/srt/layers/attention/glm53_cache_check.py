"""GLM-5.3 serving-path cache probes. Host sync stays outside CUDA graphs."""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_step = 0
_sample = False
_ssm_hist: list[float] = []
_conv_hist: list[float] = []


def enabled() -> bool:
    return bool(envs.SGLANG_GLM53_CACHE_CHECK.get())


def _is_capture() -> bool:
    try:
        from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode

        return bool(get_is_capture_mode())
    except Exception:
        return False


def _is_rank0() -> bool:
    try:
        from sglang.srt.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank()) == 0
    except Exception:
        return True


def on_decode_metadata() -> None:
    """Tick once per decode metadata build. Call from Hybrid only."""
    global _step, _sample
    _sample = False
    if not enabled() or _is_capture():
        return
    _step += 1
    if not _is_rank0():
        return
    every = max(int(envs.SGLANG_GLM53_CACHE_CHECK_EVERY.get() or 64), 1)
    _sample = _step % every == 0


def should_log() -> bool:
    return _sample


def check_mla_last_slot(
    kv_indices: Optional[torch.Tensor],
    kv_indptr: Optional[torch.Tensor],
    out_cache_loc: Optional[torch.Tensor],
) -> None:
    if not should_log() or kv_indices is None or kv_indptr is None:
        return
    if out_cache_loc is None or out_cache_loc.numel() == 0:
        return
    if kv_indptr.numel() < 2:
        return
    last_ptr = int(kv_indptr[1].item())
    if last_ptr <= 0 or last_ptr > kv_indices.numel():
        logger.error(
            "MLA decode kv_indptr is empty or OOB: kv_indptr[1]=%s n_idx=%s step=%s",
            last_ptr,
            int(kv_indices.numel()),
            _step,
        )
        return
    last_loc = int(kv_indices[last_ptr - 1].item())
    wrote = int(out_cache_loc[0].item())
    if last_loc != wrote:
        logger.error(
            "MLA decode dropped the newest KV slot: "
            "kv_indices[-1]=%s out_cache_loc=%s seq_len=%s step=%s",
            last_loc,
            wrote,
            last_ptr,
            _step,
        )


def write_kda_probe(
    ssm_buf: torch.Tensor,
    conv_buf: torch.Tensor,
    ssm_states: torch.Tensor,
    conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> None:
    """Graph-safe: write layer-0 slot means into preallocated 1-element buffers."""
    idx = cache_indices.reshape(-1)[:1]
    ssm_buf.copy_(ssm_states.index_select(0, idx).float().abs().mean().reshape(1))
    conv_buf.copy_(conv_states.index_select(0, idx).float().abs().mean().reshape(1))


def write_kda_gate_probe(
    mean_buf: torch.Tensor,
    sat_buf: torch.Tensor,
    g_act: torch.Tensor,
) -> None:
    """Graph-safe: mean(g) and fraction of gates below -4.5."""
    gf = g_act.float()
    mean_buf.copy_(gf.mean().reshape(1))
    sat_buf.copy_((gf < -4.5).float().mean().reshape(1))


def write_mla_mass_probe(
    q_buf: torch.Tensor,
    k_tail: torch.Tensor,
    k_early: torch.Tensor,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
) -> None:
    """Graph-safe copy of Q and first/last 32 K slots for a later host softmax."""
    qf = q.reshape(q.shape[0], -1, q.shape[-1])[0].float().mean(dim=0).reshape(-1)
    d = int(q_buf.numel())
    q_buf.zero_()
    nq = min(d, int(qf.numel()))
    if nq:
        q_buf[:nq].copy_(qf[:nq])
    end = kv_indptr[1].to(torch.int64)
    nidx = kv_indices.numel()
    nslot = k_cache.shape[0]
    offs = torch.arange(k_tail.shape[0], device=kv_indices.device, dtype=torch.int64)
    tail_pos = (end - k_tail.shape[0] + offs).clamp(min=0, max=nidx - 1)
    early_pos = offs.clamp(max=(end - 1).clamp(min=0, max=nidx - 1))
    tail_slots = (
        kv_indices.index_select(0, tail_pos).to(torch.int64).clamp(min=0, max=nslot - 1)
    )
    early_slots = (
        kv_indices.index_select(0, early_pos).to(torch.int64).clamp(min=0, max=nslot - 1)
    )
    kt = k_cache.index_select(0, tail_slots).float()
    ke = k_cache.index_select(0, early_slots).float()
    if kt.dim() == 3:
        kt = kt.mean(dim=1)
        ke = ke.mean(dim=1)
    kd = int(kt.shape[-1])
    use = min(d, kd)
    k_tail.zero_()
    k_early.zero_()
    if use:
        k_tail[:, :use].copy_(kt[:, :use])
        k_early[:, :use].copy_(ke[:, :use])


def log_mla_mass_probe(
    q_buf: Optional[torch.Tensor],
    k_tail: Optional[torch.Tensor],
    k_early: Optional[torch.Tensor],
    seq_len: Optional[int] = None,
) -> None:
    if not should_log() or q_buf is None or k_tail is None or k_early is None:
        return
    qv = q_buf.float()
    st = torch.matmul(k_tail.float(), qv)
    se = torch.matmul(k_early.float(), qv)
    w = torch.softmax(torch.cat([st, se], dim=0), dim=0)
    n = int(k_tail.shape[0])
    tail_mass = float(w[:n].sum().item())
    early_mass = float(w[n:].sum().item())
    logger.info(
        "MLA mass step=%s seq_len=%s tail_mass=%s early_mass=%s",
        _step,
        seq_len,
        tail_mass,
        early_mass,
    )


def log_kda_probe(
    ssm_buf: Optional[torch.Tensor],
    conv_buf: Optional[torch.Tensor],
    seq_len: Optional[int] = None,
    gate_mean: Optional[torch.Tensor] = None,
    gate_sat: Optional[torch.Tensor] = None,
) -> None:
    if not should_log() or ssm_buf is None or conv_buf is None:
        return
    ssm = float(ssm_buf.item())
    conv = float(conv_buf.item())
    extra = ""
    if gate_mean is not None and gate_sat is not None:
        extra = f" mean_g={float(gate_mean.item())} sat_lt_m45={float(gate_sat.item())}"
    logger.info(
        "KDA probe step=%s seq_len=%s ssm=%s conv=%s%s",
        _step,
        seq_len,
        ssm,
        conv,
        extra,
    )
    if not math.isfinite(ssm) or not math.isfinite(conv):
        logger.error(
            "KDA numerical collapse: ssm=%s conv=%s step=%s seq_len=%s",
            ssm,
            conv,
            _step,
            seq_len,
        )
    _ssm_hist.append(ssm)
    _conv_hist.append(conv)
    if len(_ssm_hist) > 8:
        _ssm_hist.pop(0)
        _conv_hist.pop(0)
    if len(_ssm_hist) == 8 and _all_stuck(_ssm_hist):
        logger.error(
            "KDA slot frozen: ssm_hist=%s conv_hist=%s step=%s seq_len=%s",
            _ssm_hist,
            _conv_hist,
            _step,
            seq_len,
        )
    elif len(_conv_hist) == 8 and _all_stuck(_conv_hist) and not _all_stuck(_ssm_hist):
        logger.warning(
            "KDA conv mean stuck while ssm still moves: conv_hist=%s ssm_hist=%s step=%s seq_len=%s",
            _conv_hist,
            _ssm_hist,
            _step,
            seq_len,
        )


def _all_stuck(hist: list[float]) -> bool:
    for prev, cur in zip(hist, hist[1:]):
        denom = max(abs(prev), 1e-12)
        if abs(cur - prev) / denom >= 1e-6:
            return False
    return True
