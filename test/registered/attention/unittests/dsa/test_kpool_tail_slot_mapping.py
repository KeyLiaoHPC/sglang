"""Port of vLLM tests/v1/attention/test_kpool_tail_slot_mapping.py."""

import unittest

from sglang.srt.layers.attention.dsa.kpool_compress import (
    pool_slot_count,
    tail_slot_mapping,
)
from sglang.test.test_utils import CustomTestCase


class TestKpoolTailSlotMapping(CustomTestCase):
    def test_always_select_tail_unaligned(self):
        seq_len = 10
        kpool = 4
        mapping = tail_slot_mapping(seq_len, kpool, always_select_tail=True)
        self.assertEqual(int(mapping[-1]), pool_slot_count(seq_len, kpool, True) - 1)
        self.assertEqual(mapping.tolist(), [0, 0, 0, 0, 1, 1, 1, 1, 2, 3])

    def test_always_select_tail_aligned(self):
        mapping = tail_slot_mapping(8, 4, always_select_tail=True)
        self.assertEqual(mapping.tolist(), [0, 0, 0, 0, 1, 1, 1, 2])
        self.assertEqual(int(mapping[-1]), 2)

    def test_no_tail_special_case(self):
        mapping = tail_slot_mapping(10, 4, always_select_tail=False)
        self.assertEqual(mapping.tolist(), [0, 0, 0, 0, 1, 1, 1, 1, 2, 2])

    def test_single_token(self):
        mapping = tail_slot_mapping(1, 4, always_select_tail=True)
        self.assertEqual(mapping.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
