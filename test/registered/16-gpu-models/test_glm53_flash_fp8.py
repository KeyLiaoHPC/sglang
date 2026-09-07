"""16-GPU FP8 serving template for GLM-5.3-Flash on V100 (TP16+EP16).

Adapted from the GLM-5.1 8-GPU FP8 test. The first serving milestone is
text-only, dense MLA, short prompts. Sparse DSA / MTP / vision are later.
"""

import os
import unittest

from sglang.test.accuracy_test_runner import AccuracyTestParams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.performance_test_runner import PerformanceTestParams
from sglang.test.run_combined_tests import run_combined_tests
from sglang.test.test_utils import ModelLaunchSettings

register_cuda_ci(est_time=2400, suite="nightly-16-gpu-v100", nightly=True)

GLM53_FLASH_PATH = os.environ.get(
    "SGLANG_GLM53_MODEL_PATH", "/mnt/nvme/13-AIModel/GLM-5.3-Flash"
)

COMMON_ARGS = [
    "--trust-remote-code",
    "--reasoning-parser=glm53",
    "--tool-call-parser=glm53",
    "--kv-cache-dtype=fp16",
    "--context-length=65536",
    "--mem-fraction-static=0.82",
    "--attention-backend=flash_attn_v100",
    "--port=31248",
]


class TestGlm53FlashFp8(unittest.TestCase):
    """GLM-5.3-Flash FP8 on 16 x V100 (tp=16, ep=16)."""

    def test_glm53_flash_fp8_dense_mla(self):
        variants = [
            ModelLaunchSettings(
                GLM53_FLASH_PATH,
                tp_size=16,
                extra_args=COMMON_ARGS + ["--ep-size=16"],
                variant="TP16+EP16-dense-MLA",
                env={
                    "SGLANG_GLM53_DENSE_MLA": "1",
                    "SGLANG_GLM53_LANGUAGE_ONLY": "1",
                },
            ),
        ]
        run_combined_tests(
            models=variants,
            test_name="GLM-5.3-Flash-FP8",
            accuracy_params=AccuracyTestParams(dataset="gsm8k", baseline_accuracy=0.0),
            performance_params=PerformanceTestParams(
                profile_dir="performance_profiles_glm53_flash_fp8",
            ),
        )


if __name__ == "__main__":
    unittest.main()
