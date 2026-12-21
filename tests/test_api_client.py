# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual loopback handler with an in-memory engine. No weights needed."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "kit").is_dir():
    raise unittest.SkipTest("Run in the assembled source distribution")
sys.path[:0] = [str(ROOT), str(ROOT / "kit/nanoquant-mlx")]
import qwen_client as client
from nanoquant_mlx.mac import local_api as api


class Engine:
    info: ClassVar[dict] = {
        "id": "qwen4-35b-a3b-mixed",
        "max_tokens": 2048,
        "max_thinking_tokens": 2048,
    }
    seen = None

    def prepare(self, messages, n, thinking):
        self.seen = messages, n, thinking
        return messages

    def stream(self, messages, n, thinking, heartbeat):
        if messages[-1]["content"] == "fail":
            raise RuntimeError("local model detail")
        yield "café"
        yield " 東京"

    def result(self):
        return "stop", {"total_tokens": 12}, {}

    def reset(self):
        self.seen = None


class Local(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = api.HTTPServer(("127.0.0.1", 0), api.Handler)
        cls.server.engine = Engine()
        cls.port = cls.server.server_port
        cls.worker = threading.Thread(
            target=cls.server.serve_forever, args=(0.02,), daemon=True
        )
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join(5)
        cls.server.server_close()

    def test_real_handler_history(self):
        messages = [
            {"role": a, "content": b}
            for a, b in [
                ("system", "Answer briefly"),
                ("user", "Hello"),
                ("assistant", "Hi"),
                ("user", "Next?"),
            ]
        ]
        v = client.chat(messages, port=self.port, max_tokens=16, thinking_tokens=42)
        self.assertEqual(v["choices"][0]["message"]["content"], "café 東京")
        self.assertEqual(v["usage"]["total_tokens"], 12)
        self.assertEqual(self.server.engine.seen, (messages, 16, 42))

    def test_cli_streaming_and_json(self):
        for flags in [[], ["--json"]]:
            p = subprocess.run(
                [str(ROOT / "qwen-mac"), "ask", "--port", str(self.port), *flags],
                input="bonjour",
                text=True,
                timeout=8,
                check=False,
                capture_output=True,
                cwd=ROOT.parent,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            value = (
                json.loads(p.stdout)["choices"][0]["message"]["content"]
                if flags
                else p.stdout.strip()
            )
            self.assertEqual(value, "café 東京")
            self.assertEqual(self.server.engine.seen[2], 0)

    def test_reject_bad_input(self):
        with self.assertRaisesRegex(ValueError, "user"):
            client.chat([{"role": "assistant", "content": "hi"}], port=self.port)
        with self.assertRaisesRegex(ValueError, "256 KiB"):
            client.chat(
                [{"role": "user", "content": "a" * client.LIMIT}], port=self.port
            )
        with self.assertRaisesRegex(ValueError, "port"):
            client.chat([], port=70000)

    def test_server_error_surfaces(self):
        with self.assertRaisesRegex(ValueError, "Generation failed"):
            list(
                client.stream_text(
                    [{"role": "user", "content": "fail"}], port=self.port
                )
            )
        with self.assertRaisesRegex(ValueError, "Generation failed"):
            client.chat([{"role": "user", "content": "fail"}], port=self.port)

    def test_stream_needs_terminator(self):
        @contextlib.contextmanager
        def partial(*args, **kwargs):
            yield io.BytesIO(
                b': pending\n\ndata: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            )

        with patch.object(client, "_reply", partial):
            s = client.stream_text([])
            self.assertEqual(next(s), "first")
            with self.assertRaisesRegex(ValueError, "before the response finished"):
                next(s)

    def test_unused_port(self):
        for problem in (ConnectionRefusedError(), TimeoutError()):
            with (
                patch.object(
                    client.http.client.HTTPConnection, "connect", side_effect=problem
                ),
                contextlib.redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                client.main(["--port", "8941", "question"])
            self.assertIn("qwen-mac serve", err.getvalue())

    def test_serve_keeps_paths_and_no_open(self):
        with tempfile.TemporaryDirectory(prefix="qwen test ") as d:
            base = Path(d)
            root = base / "src"
            (root / "kit/.venv/bin").mkdir(parents=True)
            (root / "kit/.venv/bin/python").symlink_to(sys.executable)
            server = root / "kit/qwen35-chat"
            server.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            server.chmod(0o755)
            cli = root / "qwen-mac"
            cli.write_bytes((ROOT / "qwen-mac").read_bytes())
            cli.chmod(0o755)
            for flags in [["--workspace", "small", "--port", "8941"], ["--plan"]]:
                r = subprocess.run(
                    [str(cli), "serve", d, *flags],
                    text=True,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                extra = [] if "--plan" in flags else ["--no-open"]
                self.assertEqual(
                    r.stdout.splitlines(),
                    ["--folder", str(base / "c6"), *extra, *flags],
                )
