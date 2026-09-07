"""GLM-5.3-Flash tool-call detector.

Upstream PR 37925 was not on main when this port landed. vLLM serves
GLM-5.3-Flash with ``--tool-call-parser glm47`` and the same
``<tool_call>name<arg_key>...<arg_value>`` grammar as GLM-4.7 / GLM-5.
This module is the named GLM-5.3 entry point and reuses that detector.
"""

from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector


class Glm53Detector(Glm47MoeDetector):
    """Alias of ``Glm47MoeDetector`` for GLM-5.3-Flash / glm5_next."""

    pass
