#!/usr/bin/env bash
# Multi-turn smoke for Qwen3.8-27B + DFlash2 on port 31246.

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
  printf '[smoke_qwen38_dflash2_multiturn] Do not source this file; run it.\n' >&2
  return 2
fi

set -Eeuo pipefail

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-31246}"
URL="http://${HOST}:${PORT}/v1/chat/completions"

python_bin="${PYTHON:-python3}"

"$python_bin" - "$URL" <<'PY'
import json
import sys
import urllib.error
import urllib.request

url = sys.argv[1]


def post(messages, *, temperature, max_tokens, enable_thinking):
    body = {
        "model": "default",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = json.load(resp)
    choice = payload["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    finish = choice.get("finish_reason")
    meta = payload.get("meta_info") or {}
    accept_len = meta.get("spec_accept_length")
    print(
        json.dumps(
            {
                "finish_reason": finish,
                "content": content,
                "reasoning_content": reasoning,
                "spec_accept_length": accept_len,
            },
            ensure_ascii=False,
        )
    )
    if not content and not reasoning:
        raise SystemExit("empty message")
    if finish not in (None, "stop", "length"):
        raise SystemExit(f"unexpected finish_reason={finish!r}")
    if accept_len is not None and float(accept_len) <= 1:
        raise SystemExit(f"spec_accept_length={accept_len} is not > 1")
    return message


print("T-MT-1 thinking off, two turns")
first = post(
    [{"role": "user", "content": "用一句话说明 17 是不是质数"}],
    temperature=0,
    max_tokens=128,
    enable_thinking=False,
)
second_messages = [
    {"role": "user", "content": "用一句话说明 17 是不是质数"},
    first,
    {"role": "user", "content": "那 18 呢？同样一句话"},
]
second = post(second_messages, temperature=0, max_tokens=128, enable_thinking=False)
text2 = (second.get("content") or "") + (second.get("reasoning_content") or "")
if "18" not in text2 and "合" not in text2:
    raise SystemExit("second turn did not mention 18 or a composite")

print("T-MT-3 third turn")
third = post(
    second_messages
    + [
        second,
        {"role": "user", "content": "只回答这两个数里较大的那个"},
    ],
    temperature=0,
    max_tokens=64,
    enable_thinking=False,
)
text3 = third.get("content") or ""
if "18" not in text3:
    raise SystemExit(f"third turn did not return 18: {text3!r}")

print("T-MT-2 thinking on, two turns")
think1 = post(
    [{"role": "user", "content": "25 的平方根是多少？请先想再答"}],
    temperature=0,
    max_tokens=512,
    enable_thinking=True,
)
content1 = think1.get("content") or ""
reasoning1 = think1.get("reasoning_content") or ""
if "5" not in content1 and "5" not in reasoning1:
    raise SystemExit("thinking turn did not mention 5")
think2 = post(
    [
        {"role": "user", "content": "25 的平方根是多少？请先想再答"},
        think1,
        {"role": "user", "content": "把你刚才的数字乘以 2，只给最终值"},
    ],
    temperature=0,
    max_tokens=128,
    enable_thinking=True,
)
text_t2 = (think2.get("content") or "") + (think2.get("reasoning_content") or "")
if "10" not in text_t2:
    raise SystemExit(f"second thinking turn did not mention 10: {text_t2!r}")

print("ok")
PY
