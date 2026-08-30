"""CPU tests for exact-signature unpad CUDA-graph keys."""

import unittest

from sglang.srt.model_executor.unpad_graph_keys import (
    parse_unpad_extra_graph_keys,
    unpad_graph_key,
    unpad_key_is_polarity,
    unpad_key_local_bs,
    unpad_signature_key,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestUnpadGraphKeys(unittest.TestCase):
    def test_polarity_and_balanced_do_not_collide(self):
        self.assertEqual(unpad_signature_key([1, 0]), "1_dp0")
        self.assertEqual(unpad_signature_key([0, 1]), "1_dp1")
        self.assertEqual(unpad_signature_key([1, 1]), 1)
        self.assertEqual(unpad_signature_key([4, 0]), "4_dp0")
        self.assertEqual(unpad_signature_key([0, 4]), "4_dp1")
        self.assertEqual(unpad_signature_key([4, 4]), 4)
        self.assertEqual(unpad_signature_key([8, 8]), 8)
        self.assertEqual(unpad_signature_key([8, 0]), "8_dp0")

    def test_unbalanced_both_busy_is_eager(self):
        self.assertIsNone(unpad_signature_key([3, 1]))
        self.assertIsNone(unpad_signature_key([0, 0]))
        self.assertIsNone(unpad_signature_key([]))
        self.assertIsNone(unpad_signature_key(None))

    def test_key_helpers(self):
        self.assertEqual(unpad_graph_key(8, None), 8)
        self.assertEqual(unpad_graph_key(4, 0), "4_dp0")
        self.assertTrue(unpad_key_is_polarity("4_dp0"))
        self.assertFalse(unpad_key_is_polarity(8))
        self.assertEqual(unpad_key_local_bs("4_dp0"), 4)
        self.assertEqual(unpad_key_local_bs(8), 8)

    def test_parse_extra_keys(self):
        self.assertEqual(parse_unpad_extra_graph_keys(""), [])
        self.assertEqual(
            parse_unpad_extra_graph_keys("4_dp0,8_dp0"),
            [(4, 0), (8, 0)],
        )
        self.assertEqual(parse_unpad_extra_graph_keys("4"), [(4, 0)])


if __name__ == "__main__":
    unittest.main()
