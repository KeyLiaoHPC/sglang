"""CPU checks for the 8cc112d48 skip-topk indexer-KV port."""

from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

from sglang.srt.configs.model_config import dsa_layer_skips_topk, is_deepseek_dsa


def _dsa_cfg(**kwargs):
    ns = SimpleNamespace(
        architectures=["DeepseekV3ForCausalLM"],
        index_topk=2048,
        index_topk_freq=1,
        index_topk_pattern=None,
        cli_factor=1,
    )
    for key, value in kwargs.items():
        setattr(ns, key, value)
    return ns


class TestDsaSkipTopkIndexerKV(CustomTestCase):
    def test_helper_recognizes_dsa(self):
        self.assertTrue(is_deepseek_dsa(_dsa_cfg()))

    def test_freq_one_never_skips(self):
        cfg = _dsa_cfg(index_topk_freq=1)
        self.assertFalse(dsa_layer_skips_topk(cfg, 0))
        self.assertFalse(dsa_layer_skips_topk(cfg, 7))

    def test_freq_two_matches_fork_formula(self):
        cfg = _dsa_cfg(index_topk_freq=2)
        # max(layer-1, 0) % 2 != 0
        self.assertFalse(dsa_layer_skips_topk(cfg, 0))
        self.assertFalse(dsa_layer_skips_topk(cfg, 1))
        self.assertTrue(dsa_layer_skips_topk(cfg, 2))
        self.assertFalse(dsa_layer_skips_topk(cfg, 3))

    def test_pattern_s_skips(self):
        cfg = _dsa_cfg(index_topk_pattern="NSNS")
        self.assertFalse(dsa_layer_skips_topk(cfg, 0))
        self.assertTrue(dsa_layer_skips_topk(cfg, 1))
        self.assertFalse(dsa_layer_skips_topk(cfg, 2))
        self.assertTrue(dsa_layer_skips_topk(cfg, 3))

    def test_cli_factor(self):
        cfg = _dsa_cfg(cli_factor=4)
        self.assertFalse(dsa_layer_skips_topk(cfg, 0))
        self.assertTrue(dsa_layer_skips_topk(cfg, 1))
        self.assertFalse(dsa_layer_skips_topk(cfg, 4))


if __name__ == "__main__":
    import unittest

    unittest.main()
