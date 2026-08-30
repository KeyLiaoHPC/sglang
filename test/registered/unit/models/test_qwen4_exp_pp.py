"""CPU unit tests for Qwen4-Exp pipeline-parallel proxies and PLE stage cuts."""

from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.model_executor.cuda_graph_runner import (
    DecodeInputBuffers,
    qwen4_exp_pp_proxy_width,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    _pack_qwen4_exp_pp_proxies,
    _qwen4_exp_hc_width,
    _qwen4_exp_ple_ckpt_on_stage,
    _qwen4_exp_ple_on_stage,
    _unpack_qwen4_exp_pp_proxies,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _DummyMixer(nn.Module):
    def mix(self, hidden_states):
        return hidden_states[..., : hidden_states.shape[-1] // 4], (
            hidden_states,
            hidden_states,
        )


class _DummyLayer(nn.Module):
    def __init__(self, layer_id: int, has_ple: bool = False):
        super().__init__()
        self.layer_id = layer_id
        self.ple = self if has_ple else None
        self.prefetch_calls = 0
        self.forward_calls = 0

    def start_prefetch(self, ple_batch, forward_batch):
        self.prefetch_calls += 1

    def forward(self, hidden_states, residual=None, ple_batch=None, **kwargs):
        self.forward_calls += 1
        # Match Qwen4 layer cuts: residual is consumed inside the layer.
        return hidden_states + 1, None


class _DummyQwen4ExpPP(nn.Module):
    """8-layer stand-in that uses the same PP/PLE helpers as Qwen4ExpModel.forward."""

    def __init__(self, pp_rank: int, pp_size: int = 2, n_layers: int = 8):
        super().__init__()
        per = n_layers // pp_size
        self.start_layer = pp_rank * per
        self.end_layer = (pp_rank + 1) * per
        self.pp_group = SimpleNamespace(
            is_first_rank=(pp_rank == 0),
            is_last_rank=(pp_rank == pp_size - 1),
        )
        self.config = SimpleNamespace(ple_layer_ids=[3])
        self.layers = nn.ModuleList(
            [
                _DummyLayer(i, has_ple=((i + 1) in self.config.ple_layer_ids))
                for i in range(n_layers)
            ]
        )
        self.hyper_connection_mixer = _DummyMixer()
        self.embed_tokens = (
            nn.Identity() if self.pp_group.is_first_rank else PPMissingLayer()
        )

    def forward(self, hidden_states, pp_proxy_tensors=None):
        from sglang.srt.models.qwen4_exp import (
            _pack_qwen4_exp_pp_proxies,
            _qwen4_exp_ple_on_stage,
            _unpack_qwen4_exp_pp_proxies,
        )

        if self.pp_group.is_first_rank:
            residual = None
        else:
            if pp_proxy_tensors is None:
                raise ValueError("missing pp_proxy_tensors")
            hidden_states, residual = _unpack_qwen4_exp_pp_proxies(pp_proxy_tensors)
        ple_on_stage = _qwen4_exp_ple_on_stage(
            self.start_layer, self.end_layer, self.config.ple_layer_ids
        )
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            if ple_on_stage and i + 1 < self.end_layer:
                next_ple = getattr(self.layers[i + 1], "ple", None)
                if next_ple is not None:
                    next_ple.start_prefetch(None, None)
            hidden_states, residual = layer(hidden_states, residual)
        if not self.pp_group.is_last_rank:
            return PPProxyTensors(_pack_qwen4_exp_pp_proxies(hidden_states, residual))
        mixed, _ = self.hyper_connection_mixer.mix(hidden_states)
        return mixed, hidden_states


class TestQwen4ExpPP(CustomTestCase):
    def test_hc_width_and_detector(self):
        self.assertEqual(_qwen4_exp_hc_width(2560, 4), 10240)
        cfg = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", hc_count=4),
            hf_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"]),
            hidden_size=2560,
        )
        self.assertEqual(qwen4_exp_pp_proxy_width(cfg), 10240)
        other = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="llama", hc_count=4),
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            hidden_size=2560,
        )
        self.assertIsNone(qwen4_exp_pp_proxy_width(other))

    def test_ple_stays_on_stage0(self):
        self.assertTrue(_qwen4_exp_ple_on_stage(0, 4, [3]))
        self.assertFalse(_qwen4_exp_ple_on_stage(4, 8, [3]))
        self.assertFalse(_qwen4_exp_ple_on_stage(0, 4, []))

    def test_forward_signature_exposes_pp_proxy(self):
        import inspect

        params = inspect.signature(Qwen4ExpForConditionalGeneration.forward).parameters
        self.assertIn("pp_proxy_tensors", params)

    def test_ple_ckpt_skip_off_stage(self):
        name = (
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        )
        self.assertTrue(_qwen4_exp_ple_ckpt_on_stage(name, 0, 24))
        self.assertFalse(_qwen4_exp_ple_ckpt_on_stage(name, 24, 48))
        self.assertTrue(_qwen4_exp_ple_ckpt_on_stage("visual.pos_embed.weight", 24, 48))

    def test_missing_proxies_raise(self):
        stage1 = _DummyQwen4ExpPP(pp_rank=1)
        hidden = torch.zeros(2, 10240)
        with self.assertRaises(ValueError):
            stage1.forward(hidden, pp_proxy_tensors=None)
        with self.assertRaises(ValueError):
            _unpack_qwen4_exp_pp_proxies(PPProxyTensors({"residual_hc": hidden}))

    def test_three_keys_on_first_rank_and_last_rank_logits(self):
        stage0 = _DummyQwen4ExpPP(pp_rank=0)
        stage1 = _DummyQwen4ExpPP(pp_rank=1)
        hidden = torch.zeros(2, 10240)
        proxies = stage0.forward(hidden)
        self.assertIsInstance(proxies, PPProxyTensors)
        self.assertEqual(
            set(proxies.tensors),
            {"hidden_states", "residual_hc", "residual_hc_normed"},
        )
        for key in proxies.tensors:
            self.assertEqual(tuple(proxies.tensors[key].shape), (2, 10240))
        mixed, hc_hidden = stage1.forward(hidden, pp_proxy_tensors=proxies)
        self.assertEqual(tuple(mixed.shape), (2, 2560))
        self.assertEqual(tuple(hc_hidden.shape), (2, 10240))

    def test_embed_missing_on_later_rank(self):
        stage0 = _DummyQwen4ExpPP(pp_rank=0)
        stage1 = _DummyQwen4ExpPP(pp_rank=1)
        self.assertNotIsInstance(stage0.embed_tokens, PPMissingLayer)
        self.assertIsInstance(stage1.embed_tokens, PPMissingLayer)

    def test_ple_prefetch_does_not_cross_stage(self):
        stage0 = _DummyQwen4ExpPP(pp_rank=0)
        stage1 = _DummyQwen4ExpPP(pp_rank=1)
        hidden = torch.zeros(2, 10240)
        proxies = stage0.forward(hidden)
        stage1.forward(hidden, pp_proxy_tensors=proxies)
        self.assertEqual(stage0.layers[2].prefetch_calls, 1)
        self.assertEqual(stage1.layers[2].prefetch_calls, 0)
        self.assertEqual(stage1.layers[6].prefetch_calls, 0)

    def test_residual_none_vs_real_tuple_diverges(self):
        hidden = torch.randn(3, 10240)
        mix_tuple = (hidden + 1.0, hidden + 2.0)
        packed_none = _pack_qwen4_exp_pp_proxies(hidden, None)
        packed_real = _pack_qwen4_exp_pp_proxies(hidden, mix_tuple)
        unpacked_none_h, unpacked_none_r = _unpack_qwen4_exp_pp_proxies(
            PPProxyTensors(packed_none)
        )
        unpacked_real_h, unpacked_real_r = _unpack_qwen4_exp_pp_proxies(
            PPProxyTensors(packed_real)
        )
        self.assertIsNotNone(unpacked_none_r)
        self.assertTrue(torch.allclose(unpacked_none_r[0], torch.zeros_like(hidden)))
        self.assertIsNotNone(unpacked_real_r)
        query_none = unpacked_none_h
        query_real = unpacked_real_h + unpacked_real_r[0]
        self.assertFalse(torch.allclose(query_none, query_real))

    def test_decode_buffers_allocate_three_10240_keys(self):
        buffers = DecodeInputBuffers.create(
            device=torch.device("cpu"),
            max_bs=2,
            max_num_token=2,
            hidden_size=2560,
            vocab_size=32,
            dtype=torch.float16,
            dp_size=1,
            pp_size=2,
            is_encoder_decoder=False,
            require_mlp_tp_gather=False,
            seq_len_fill_value=1,
            encoder_len_fill_value=0,
            num_tokens_per_bs=1,
            cache_loc_dtype=torch.int64,
            enable_mamba_track=False,
            qwen4_exp_pp_width=10240,
        )
        self.assertEqual(
            set(buffers.pp_proxy_tensors),
            {"hidden_states", "residual_hc", "residual_hc_normed"},
        )
        for tensor in buffers.pp_proxy_tensors.values():
            self.assertEqual(tuple(tensor.shape), (2, 10240))


if __name__ == "__main__":
    import unittest

    unittest.main()
