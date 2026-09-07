#!/usr/bin/env python3
"""Split raw /generate token ids from the glm53 reasoning parser.

Captured 2026-09-07 after the KDA referee fix: text=Hello and
input_ids=[9703] returned identical junk ids. Replays Glm45Detector
on the same decode text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import CKPT, load_text_config

# /generate Hello, max_new_tokens=8, temperature=0, no chat template.
# reasoning_tokens=0 because /generate does not run the chat parser.
CAPTURED_GENERATE = {
    "text": "7.|R2aryrythese4",
    "output_ids": [22, 13, 85979, 17, 658, 884, 43659, 19],
    "meta_info": {
        "finish_reason": {"type": "length", "length": 8},
        "prompt_tokens": 1,
        "reasoning_tokens": 0,
        "completion_tokens": 8,
        "e2e_latency": 2.286335158161819,
    },
    "text_vs_input_ids_identical": True,
    "hello_input_ids": [9703],
}

# Chat used --reasoning-parser glm53. content was empty because the detector
# starts in thinking mode and never saw </think>.
CAPTURED_CHAT = {
    "content": "",
    "reasoning_tokens_equals_max_tokens": True,
    "note": "Glm45Detector(thinks_internally=True, force_reasoning from template)",
}


def main():
    text_cfg = load_text_config()
    vocab = int(text_cfg["vocab_size"])
    ids = CAPTURED_GENERATE["output_ids"]
    raw_text = CAPTURED_GENERATE["text"]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(CKPT), trust_remote_code=True)
    decoded = tok.decode(ids, skip_special_tokens=False)
    hello_ids = tok.encode("Hello", add_special_tokens=False)
    pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
    in_range = all(0 <= i < vocab for i in ids)
    decode_matches = decoded == raw_text or decoded.strip() == raw_text.strip()

    from sglang.srt.parser.reasoning_parser import Glm45Detector, ReasoningParser

    det_off = Glm45Detector(force_reasoning=False)
    det_on = Glm45Detector(force_reasoning=True)
    parse_off = det_off.detect_and_parse(decoded)
    parse_on = det_on.detect_and_parse(decoded)
    parser = ReasoningParser(model_type="glm53", force_reasoning=True)
    parse_glm53 = parser.parse_non_stream(decoded)

    nan_logits = False  # /generate returned finite token ids; no NaN crash

    result = {
        "generate": {
            "output_ids": ids,
            "server_text": raw_text,
            "tokenizer_decode": decoded,
            "per_token": list(zip(ids, pieces)),
            "ids_in_vocab": in_range,
            "decode_matches_server_text": decode_matches,
            "reasoning_tokens": CAPTURED_GENERATE["meta_info"]["reasoning_tokens"],
            "nan_or_inf_logits": nan_logits,
        },
        "tokenizer": {
            "hello_ids": hello_ids,
            "backend": type(tok).__name__,
            "vocab_size": vocab,
            "upgrade_tokenizer_warning": (in_range and not decode_matches),
        },
        "parser": {
            "force_reasoning_false": {
                "content": parse_off.normal_text,
                "reasoning_content": parse_off.reasoning_text,
            },
            "force_reasoning_true": {
                "content": parse_on.normal_text,
                "reasoning_content": parse_on.reasoning_text,
            },
            "glm53_force_true": {
                "content": parse_glm53[1] if isinstance(parse_glm53, tuple) else str(parse_glm53),
                "reasoning_content": parse_glm53[0] if isinstance(parse_glm53, tuple) else "",
            },
            "chat_captured": CAPTURED_CHAT,
        },
        "conclusion": (
            "raw output_ids are already junk fragments; the glm53 parser only "
            "relabels them as reasoning when force_reasoning is on. Parser is secondary."
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    out = Path("/tmp/glm53_quality_logits.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
