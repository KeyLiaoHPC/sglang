"""MTP bit-exact class for Qwen3.8-Flash-Next (port of upstream 6e8a4abb5).

The upstream class launches Inkling + unified radix. This fork's quality
gate is the same exactness bar against a live v2rc4 sibling (default 31250).
It does not launch a server and never targets production 31245.
"""

import json
import os
import unittest
import urllib.error
import urllib.request

from sglang.test.test_utils import CustomTestCase

# Not registered for CUDA CI: needs the 8xV100 v2rc4 sibling, not a 1-GPU runner.


def _port() -> int:
    return int(os.environ.get("PORT", "31250"))


class TestQ38FlashMTPBitExact(CustomTestCase):
    def test_greedy_replay_matches(self):
        port = _port()
        if port == 31245 and os.environ.get("ALLOW_PROD", "0") != "1":
            self.skipTest("refusing production 31245")
        url = f"http://127.0.0.1:{port}/v1/models"
        try:
            urllib.request.urlopen(url, timeout=3)
        except (urllib.error.URLError, TimeoutError, OSError):
            self.skipTest(f"no sibling on {port}")
        # Importing the script's helpers would pull HOST/PORT at import; call it.
        from pathlib import Path
        import subprocess
        import sys

        script = (
            Path(__file__).resolve().parents[3]
            / "scripts"
            / "q38flash"
            / "83-mtp-bitexact.py"
        )
        env = os.environ.copy()
        env["PORT"] = str(port)
        env["OUT"] = "/tmp/q38flash-mtp-bitexact-unittest.json"
        proc = subprocess.run(
            [sys.executable, str(script)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        rec = json.loads(Path(env["OUT"]).read_text())
        self.assertTrue(rec["tokens_match"])
        self.assertTrue(rec["paris_a"])


if __name__ == "__main__":
    unittest.main()
