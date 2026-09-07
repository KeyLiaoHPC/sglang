"""Port of vLLM tests/kernels/test_kpool_decode_update_batched.py."""

import unittest

import torch

from sglang.srt.layers.attention.dsa.kpool_compress import (
    kpool_compress_keys,
    kpool_decode_update_batched,
    pool_slot_count,
    topk_gather,
)
from sglang.test.test_utils import CustomTestCase


class TestKpoolDecodeUpdateBatched(CustomTestCase):
    def test_decode_matches_full_recompute_last_slot(self):
        torch.manual_seed(0)
        batch, dim, kpool = 3, 8, 4
        seq_lens = torch.tensor([3, 4, 7])
        max_t = int(seq_lens.max())
        keys = torch.randn(batch, max_t + 1, dim)
        pooled = keys.new_zeros(batch, 8, dim)
        for b, t in enumerate(seq_lens.tolist()):
            compressed = kpool_compress_keys(
                keys[b, :t], kpool=kpool, always_select_tail=True
            )
            pooled[b, : compressed.shape[0]] = compressed
        new_key = keys[torch.arange(batch), seq_lens]
        updated, new_pool_lens = kpool_decode_update_batched(
            pooled, new_key, seq_lens, kpool=kpool
        )
        for b, t in enumerate((seq_lens + 1).tolist()):
            ref = kpool_compress_keys(
                keys[b, :t], kpool=kpool, always_select_tail=True
            )
            n = int(new_pool_lens[b])
            self.assertEqual(n, pool_slot_count(t, kpool, True))
            # Last slot is the only one the decode kernel is required to match.
            torch.testing.assert_close(updated[b, n - 1], ref[-1], atol=1e-5, rtol=1e-5)

    def test_topk_is_identity_below_2048(self):
        torch.manual_seed(1)
        pooled = torch.randn(16, 32)
        scores = torch.arange(16, dtype=torch.float32)
        gathered, idx = topk_gather(pooled, scores, topk=2048)
        self.assertEqual(gathered.shape[0], 16)
        self.assertTrue(torch.equal(idx, torch.arange(16)))
        torch.testing.assert_close(gathered, pooled)


if __name__ == "__main__":
    unittest.main()
