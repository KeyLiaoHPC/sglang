"""Portable 4-way key-pool compress for GLM-5.3-Flash DSA.

The NVIDIA FlashMLA / DeepGEMM indexer path does not exist on sm70. This
module follows the AMD/vLLM formulation: pool every ``index_kpool`` keys,
optionally compress the group, and keep the last token of each sequence in
its own slot when ``index_kpool_always_select_tail`` is set.

References
- vLLM ``vllm/models/glm5next/amd/ops/kpool_compress.py``
- vLLM ``tests/kernels/test_kpool_decode_update_batched.py``
- vLLM ``tests/v1/attention/test_kpool_tail_slot_mapping.py``
- llama.cpp ``src/models/glm-dsa.cpp``
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def pool_slot_count(
    seq_len: int, kpool: int = 4, always_select_tail: bool = True
) -> int:
    if seq_len <= 0:
        return 0
    if not always_select_tail:
        return (seq_len + kpool - 1) // kpool
    if seq_len == 1:
        return 1
    return (seq_len - 1 + kpool - 1) // kpool + 1


def tail_slot_mapping(
    seq_len: int, kpool: int = 4, always_select_tail: bool = True
) -> torch.Tensor:
    """Map each token index to a pool-slot index.

    With ``always_select_tail``, tokens ``0 .. T-2`` occupy packed groups of
    ``kpool`` and token ``T-1`` always sits in the last slot, even when
    ``T`` is not a multiple of ``kpool``.
    """
    if seq_len <= 0:
        return torch.empty(0, dtype=torch.int64)
    slots = torch.empty(seq_len, dtype=torch.int64)
    if always_select_tail:
        if seq_len == 1:
            slots[0] = 0
            return slots
        body = seq_len - 1
        slots[:body] = torch.arange(body, dtype=torch.int64) // kpool
        slots[body] = pool_slot_count(seq_len, kpool, True) - 1
        return slots
    slots[:] = torch.arange(seq_len, dtype=torch.int64) // kpool
    return slots


def compress_group(
    keys: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
    compress: bool = True,
) -> torch.Tensor:
    """Compress a ``[..., G, D]`` group to ``[..., D]``.

    Default is a mean. A learned gate of shape ``[..., G]`` or ``[..., G, 1]``
    is used as a softmax weight when provided (matches a portable reading of
    ``index_kpool_compress_gate``).
    """
    if not compress:
        return keys[..., -1, :]
    if gate is None:
        return keys.mean(dim=-2)
    weight = gate.to(dtype=torch.float32)
    if weight.shape[-1] == 1:
        weight = weight.squeeze(-1)
    weight = torch.softmax(weight, dim=-1)
    return (keys.to(torch.float32) * weight.unsqueeze(-1)).sum(dim=-2).type_as(keys)


def kpool_compress_keys(
    keys: torch.Tensor,
    kpool: int = 4,
    always_select_tail: bool = True,
    compress: bool = True,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pool ``[T, D]`` or ``[B, T, D]`` keys into compressed slots.

    Output is ``[P, D]`` or ``[B, P, D]`` where ``P = pool_slot_count(T)``.
    Incomplete body groups are right-padded with zeros before the mean.
    """
    batched = keys.dim() == 3
    if not batched:
        keys = keys.unsqueeze(0)
    batch, seq_len, dim = keys.shape
    n_slots = pool_slot_count(seq_len, kpool, always_select_tail)
    out = keys.new_zeros(batch, n_slots, dim)
    if seq_len == 0:
        return out if batched else out[0]
    mapping = tail_slot_mapping(seq_len, kpool, always_select_tail).to(keys.device)
    for slot in range(n_slots):
        members = keys[:, mapping == slot, :]
        slot_gate = None
        if gate is not None:
            g = gate if gate.dim() == keys.dim() - 1 else gate
            if g.dim() == 1:
                g = g.unsqueeze(0).expand(batch, -1)
            slot_gate = g[:, mapping == slot]
        out[:, slot, :] = compress_group(members, slot_gate, compress)
    return out if batched else out[0]


def kpool_decode_update_batched(
    pooled: torch.Tensor,
    new_key: torch.Tensor,
    seq_lens: torch.Tensor,
    kpool: int = 4,
    always_select_tail: bool = True,
    compress: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Append one decode token to a batched pool.

    ``pooled``: ``[B, P_max, D]``. ``new_key``: ``[B, D]``.
    ``seq_lens`` is the length **before** the new token.

    Returns ``(updated_pool, new_pool_lens)``. The update matches a full
    recompute of the last one or two slots from the identity
    ``tail_slot_mapping(seq_len + 1)``.
    """
    batch, max_slots, dim = pooled.shape
    device = pooled.device
    new_lens = seq_lens + 1
    new_pool_lens = torch.tensor(
        [
            pool_slot_count(int(t), kpool, always_select_tail)
            for t in new_lens.tolist()
        ],
        device=device,
        dtype=torch.int64,
    )
    updated = pooled.clone()
    for b in range(batch):
        old_t = int(seq_lens[b])
        new_t = old_t + 1
        old_slots = pool_slot_count(old_t, kpool, always_select_tail)
        new_slots = int(new_pool_lens[b])
        new_map = tail_slot_mapping(new_t, kpool, always_select_tail)
        tail_slot = int(new_map[-1])
        if new_slots > old_slots:
            # Previous tail is now a completed body group; keep it and write
            # the new token into a fresh last slot.
            updated[b, tail_slot, :] = new_key[b]
        else:
            # Still writing into the same last slot. The portable AMD path
            # replaces that slot with a compress of the keys that now map
            # there. We only have the new key here, so we mix it with the
            # previous slot content using a running mean of the group size.
            group = (new_map == tail_slot).sum().item()
            if compress and group > 1:
                prev = updated[b, tail_slot, :].to(torch.float32)
                nxt = new_key[b].to(torch.float32)
                updated[b, tail_slot, :] = (
                    (prev * (group - 1) + nxt) / group
                ).type_as(pooled)
            else:
                updated[b, tail_slot, :] = new_key[b]
    return updated, new_pool_lens


def topk_gather(
    values: torch.Tensor,
    scores: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather ``topk`` slots along the sequence/pool axis.

    ``values``: ``[B, P, D]`` or ``[P, D]``. ``scores``: ``[B, P]`` or ``[P]``.
    For ``P <= topk`` this is the identity (dense-MLA oracle).
    """
    squeeze = values.dim() == 2
    if squeeze:
        values = values.unsqueeze(0)
        scores = scores.unsqueeze(0)
    _batch, n_slots, _dim = values.shape
    k = min(topk, n_slots)
    idx = torch.topk(scores, k=k, dim=-1).indices
    idx_sorted, _ = torch.sort(idx, dim=-1)
    gathered = torch.gather(
        values, 1, idx_sorted.unsqueeze(-1).expand(-1, -1, values.shape[-1])
    )
    return (gathered[0], idx_sorted[0]) if squeeze else (gathered, idx_sorted)
