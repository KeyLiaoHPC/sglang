"""GLM-5.3-Flash serving helpers used by the local V100 service."""

from typing import Optional

from sglang.srt.environ import envs


def apply_glm53_max_new_tokens(max_new_tokens: Optional[int]) -> Optional[int]:
    """Apply the GLM-5.3 max_new_tokens policy when the env var is set.

    Unset / None -> cap. Larger than cap -> clip. Smaller client values are kept.
    Other models are unchanged unless the launcher exports the env var.
    """
    if not envs.SGLANG_GLM53_MAX_NEW_TOKENS.is_set():
        return max_new_tokens
    cap = int(envs.SGLANG_GLM53_MAX_NEW_TOKENS.get())
    if max_new_tokens is None:
        return cap
    return min(int(max_new_tokens), cap)
