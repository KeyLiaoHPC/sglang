import array
import unittest
from types import SimpleNamespace

from sglang.srt.managers.data_parallel_controller import DataParallelController


class _FakeController:
    def __init__(self, dp_size=2, page_size=64):
        self.workers = [None] * dp_size
        self.status = [True] * dp_size
        self.server_args = SimpleNamespace(page_size=page_size)

    _sticky_prefix_dp_rank = DataParallelController._sticky_prefix_dp_rank


class TestStickyPrefixDpRank(unittest.TestCase):
    def test_same_prefix_same_rank(self):
        ctl = _FakeController()
        ids = array.array("I", list(range(80)))
        a = SimpleNamespace(extra_key=None, input_ids=ids)
        b = SimpleNamespace(extra_key=None, input_ids=array.array("I", list(ids) + [999]))
        self.assertEqual(ctl._sticky_prefix_dp_rank(a), ctl._sticky_prefix_dp_rank(b))

    def test_extra_key_overrides_ids(self):
        ctl = _FakeController()
        ids = array.array("I", list(range(80)))
        a = SimpleNamespace(extra_key="conv-a", input_ids=ids)
        b = SimpleNamespace(extra_key="conv-a", input_ids=array.array("I", [1, 2, 3]))
        self.assertEqual(ctl._sticky_prefix_dp_rank(a), ctl._sticky_prefix_dp_rank(b))

    def test_single_worker_is_none(self):
        ctl = _FakeController(dp_size=1)
        ids = array.array("I", list(range(80)))
        self.assertIsNone(
            ctl._sticky_prefix_dp_rank(SimpleNamespace(extra_key=None, input_ids=ids))
        )


if __name__ == "__main__":
    unittest.main()
