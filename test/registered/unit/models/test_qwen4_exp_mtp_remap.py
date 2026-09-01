"""CPU tests for Qwen4-Exp MTP checkpoint name remapping."""

import unittest

from sglang.srt.models.qwen4_exp_mtp import remap_qwen4_exp_mtp_checkpoint_name
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestQwen4ExpMtpRemap(CustomTestCase):
    def test_skips_non_mtp_and_rope(self):
        self.assertIsNone(
            remap_qwen4_exp_mtp_checkpoint_name("model.layers.0.mlp.gate.weight")
        )
        self.assertIsNone(
            remap_qwen4_exp_mtp_checkpoint_name("mtp.layers.0.rotary_emb.inv_freq")
        )

    def test_fusion_and_mixer_names(self):
        cases = {
            "mtp.fc_embedding.weight": "fc_embedding.weight",
            "mtp.fc_hidden.weight": "fc_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight": "pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight": "pre_fc_norm_hidden.weight",
            "mtp.hyper_connection_mixer.hc_norm.weight": (
                "model.hyper_connection_mixer.hc_norm.weight"
            ),
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (
                "model.hyper_connection_mixer.input_mix_weight_down.weight"
            ),
        }
        for src, dst in cases.items():
            self.assertEqual(remap_qwen4_exp_mtp_checkpoint_name(src), dst)

    def test_layer_qkv_and_expert_fp8_scales(self):
        self.assertEqual(
            remap_qwen4_exp_mtp_checkpoint_name(
                "mtp.layers.0.self_attn.q_proj.weight"
            ),
            "model.layers.0.q_proj.weight",
        )
        self.assertEqual(
            remap_qwen4_exp_mtp_checkpoint_name(
                "mtp.layers.0.mlp.experts.7.gate_proj.weight_scale_inv"
            ),
            "model.layers.0.mlp.experts.7.gate_proj.weight_scale_inv",
        )
        self.assertEqual(
            remap_qwen4_exp_mtp_checkpoint_name(
                "model.mtp.layers.0.self_attn.o_proj.weight"
            ),
            "model.layers.0.o_proj.weight",
        )


if __name__ == "__main__":
    unittest.main()
