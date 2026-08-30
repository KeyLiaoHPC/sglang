"""Re-export of the GDN fused split kernel used by Qwen3.5 / Qwen4-Exp.

This fork keeps the implementation under ``sglang.jit_kernel.triton.gdn_fused_proj``.
The PR #36497 path is preserved so added Qwen4 tests can import it.
"""

from sglang.jit_kernel.triton.gdn_fused_proj import (  # noqa: F401
    fused_qkvzba_split_reshape_cat,
    fused_qkvzba_split_reshape_cat_contiguous,
    fused_qkvzba_split_reshape_cat_contiguous_kernel,
    fused_qkvzba_split_reshape_cat_kernel,
)
