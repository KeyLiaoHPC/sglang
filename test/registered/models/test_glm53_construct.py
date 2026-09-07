"""Import and construct Glm5Next without a forward pass."""

import os
import unittest
from unittest.mock import MagicMock

from sglang.test.test_utils import CustomTestCase


class TestGlm53Construct(CustomTestCase):
    def test_import_and_entry_class(self):
        from sglang.srt.models.glm5_next import (
            EntryClass,
            Glm5NextForConditionalGeneration,
        )

        self.assertIn(Glm5NextForConditionalGeneration, EntryClass)

    def test_config_roundtrip(self):
        from sglang.srt.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig

        text = Glm5NextTextConfig(
            hidden_size=4096,
            num_hidden_layers=4,
            num_attention_heads=64,
            vocab_size=154880,
            eos_token_id=[154820, 154827, 154829],
            index_topk=2048,
            index_kpool=4,
            index_kpool_compress=True,
            index_kpool_always_select_tail=True,
        )
        cfg = Glm5NextConfig(text_config=text, vision_config=None)
        self.assertEqual(cfg.model_type, "glm5_next")
        self.assertEqual(cfg.text_config.vocab_size, 154880)
        self.assertIsNone(cfg.vision_config)

    def test_config_accepts_deepseek_sparse_attention_layer_types(self):
        from sglang.srt.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig

        layer_types = [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "deepseek_sparse_attention",
        ]
        text = Glm5NextTextConfig.from_dict(
            {
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "num_attention_heads": 64,
                "vocab_size": 154880,
                "index_topk": 2048,
                "layer_types": layer_types,
            }
        )
        self.assertEqual(list(text.layer_types), layer_types)
        self.assertEqual(text.linear_attn_config["kda_layers"], [0, 1, 2])
        cfg = Glm5NextConfig(text_config=text, vision_config=None)
        self.assertEqual(list(cfg.layer_types), layer_types)

    def test_is_deepseek_dsa_dense_gate(self):
        os.environ["SGLANG_GLM53_DENSE_MLA"] = "1"
        from sglang.srt.configs.model_config import is_deepseek_dsa
        from sglang.srt.configs.glm5_next import Glm5NextTextConfig

        cfg = Glm5NextTextConfig(
            hidden_size=4096,
            num_hidden_layers=4,
            num_attention_heads=64,
            vocab_size=154880,
            index_topk=2048,
            architectures=["Glm5NextForConditionalGeneration"],
        )
        result = is_deepseek_dsa(cfg)
        self.assertIsInstance(result, bool)

    def test_tool_and_reasoning_aliases(self):
        from sglang.srt.function_call.function_call_parser import FunctionCallParser
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        self.assertIn("glm53", FunctionCallParser.ToolCallParserEnum)
        self.assertIn("glm5", FunctionCallParser.ToolCallParserEnum)
        self.assertIn("glm53", ReasoningParser.DetectorMap)

    def test_kpool_identity_below_topk(self):
        import torch

        from sglang.srt.layers.attention.dsa.kpool_compress import topk_gather

        values = torch.randn(32, 8)
        scores = torch.rand(32)
        gathered, _ = topk_gather(values, scores, topk=2048)
        self.assertEqual(gathered.shape[0], 32)


if __name__ == "__main__":
    unittest.main()
