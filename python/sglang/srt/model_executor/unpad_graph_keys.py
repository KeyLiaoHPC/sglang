"""Exact-signature CUDA-graph keys for SM70 unpad decode.

One graph identity is one captured ``(local_tokens, global_num_tokens_cpu)``
vector. Populate copies that live vector. No exact match means eager.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple, Union

UnpadGraphKey = Union[int, str]


def parse_unpad_graph_key_token(token: str) -> Tuple[int, Optional[int]]:
    """Parse ``4_dp0`` → (4, 0) or ``8`` → (8, None) for a balanced graph."""
    text = token.strip()
    if not text:
        raise ValueError("empty unpad graph key")
    if "_dp" in text:
        bs_s, dp_s = text.split("_dp", 1)
        return int(bs_s), int(dp_s)
    return int(text), None


def parse_unpad_extra_graph_keys(raw: str) -> List[Tuple[int, int]]:
    """Parse ``SGLANG_SM70_UNPAD_GRAPH_KEYS``. Bare ``4`` means polarity 0."""
    out: List[Tuple[int, int]] = []
    if not raw:
        return out
    for part in raw.replace(",", " ").split():
        bs, busy = parse_unpad_graph_key_token(part)
        out.append((bs, 0 if busy is None else busy))
    return out


def unpad_graph_key(bs: int, busy_dp: Optional[int]) -> UnpadGraphKey:
    """Balanced graphs stay ``bs``; one-busy-DP graphs are ``{bs}_dp{rank}``."""
    if busy_dp is None:
        return bs
    return f"{bs}_dp{busy_dp}"


def unpad_signature_key(counts: Optional[Iterable[int]]) -> Optional[UnpadGraphKey]:
    """Map a live token vector to the unique captured graph key, or None."""
    if not counts:
        return None
    ints = [int(c) for c in counts]
    if not ints:
        return None
    busy = [i for i, c in enumerate(ints) if c > 0]
    idle = [i for i, c in enumerate(ints) if c <= 0]
    if not busy:
        return None
    if idle:
        if len(busy) != 1:
            return None
        rank = busy[0]
        return unpad_graph_key(ints[rank], rank)
    if len(set(ints)) != 1:
        return None
    return ints[0]


def unpad_key_local_bs(key: UnpadGraphKey) -> int:
    if isinstance(key, int):
        return key
    return parse_unpad_graph_key_token(str(key))[0]


def unpad_key_is_polarity(key: UnpadGraphKey) -> bool:
    return isinstance(key, str) and "_dp" in str(key)
