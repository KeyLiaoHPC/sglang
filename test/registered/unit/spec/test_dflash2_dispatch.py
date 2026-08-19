import inspect
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.models.dflash import (
    DFlash2DraftModel,
    DFlashDraftModel,
    EntryClass,
    _get_dflash_layer_attention_params,
)
from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def test_qwen36_dflash1_config_keeps_dflash2_off():
    parsed = parse_dflash_draft_config(
        draft_hf_config={
            "num_hidden_layers": 5,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 248070,
                "target_layer_ids": [1, 16, 31, 46, 61],
            },
        }
    )

    assert parsed.conv_kernel_size == 0
    assert parsed.conv_group_size == 0
    assert parsed.selector_rank == 0
    assert parsed.selector_top_k == 0

    src = inspect.getsource(DFlashDraftModel.__init__)
    assert "if not draft_config.conv_kernel_size" in src
    assert "self.candidate_selector" in src


def test_qwen38_dflash2_checkpoint_opens_selector_and_bidirectional_swa():
    config = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        is_causal=False,
        num_hidden_layers=5,
        hidden_size=5120,
        sliding_window=2048,
        layer_types=["sliding_attention"] * 5,
        dflash_config={
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "mask_token_id": 248070,
            "target_layer_ids": [5, 19, 33, 47, 61],
        },
    )
    parsed = parse_dflash_draft_config(draft_hf_config=config)

    assert parsed.conv_kernel_size == 2
    assert parsed.conv_group_size == 16
    assert parsed.selector_rank == 256
    assert parsed.selector_top_k == 16
    assert DFlash2DraftModel in EntryClass
    # Hugging Face stores the current token in sliding_window; SGLang stores 2047.
    for layer_id in range(5):
        window, attn_type = _get_dflash_layer_attention_params(config, layer_id)
        assert window == 2047
        assert attn_type == AttentionType.ENCODER_ONLY


def test_qwen36_missing_is_causal_stays_causal_swa():
    config = SimpleNamespace(
        num_hidden_layers=5,
        layer_types=["sliding_attention"] * 4 + ["full_attention"],
        sliding_window=2048,
    )

    window, attn_type = _get_dflash_layer_attention_params(config, 0)
    assert window == 2047
    assert attn_type == AttentionType.DECODER
    window, attn_type = _get_dflash_layer_attention_params(config, 4)
    assert window == -1
    assert attn_type == AttentionType.ENCODER_ONLY


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"conv_kernel_size": 2}, "together"),
        ({"selector_rank": 256}, "rank and top_k"),
    ],
)
def test_unpaired_dflash2_fields_raise(fields, match):
    with pytest.raises(ValueError, match=match):
        parse_dflash_draft_config(
            draft_hf_config={
                "num_hidden_layers": 5,
                "dflash_config": fields,
            }
        )


def test_populate_draft_tokens_signature_stays_dspark_compatible():
    params = list(inspect.signature(DFlashWorkerV2._populate_draft_tokens).parameters)
    assert params == [
        "self",
        "draft_hidden",
        "block_ids",
        "lm_head",
        "draft_tokens",
        "can_run_graph",
    ]
    assert DSparkWorkerV2._populate_draft_tokens is not DFlashWorkerV2._populate_draft_tokens


def test_dflash_and_dspark_worker_selection_unchanged():
    from sglang.srt.environ import envs
    from sglang.srt.speculative.dflash_worker import DFlashWorker

    with envs.SGLANG_ENABLE_SPEC_V2.override(True):
        assert SpeculativeAlgorithm.DFLASH.create_worker(SimpleNamespace()) is DFlashWorkerV2
    with envs.SGLANG_ENABLE_SPEC_V2.override(False):
        assert SpeculativeAlgorithm.DFLASH.create_worker(SimpleNamespace()) is DFlashWorker
    assert SpeculativeAlgorithm.DSPARK.create_worker(SimpleNamespace()) is DSparkWorkerV2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
