# SPDX-License-Identifier: Apache-2.0
"""Exercise interactive launch policy without creating a GPU context."""

import contextlib
import io
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "kit").is_dir():
    raise unittest.SkipTest("Run in the assembled distribution")
sys.path.insert(0, str(ROOT))
import app_host
import session

GIB = session.GIB
SMALL = 59 * GIB // 8
STANDARD = 65 * GIB // 8


def choose(available, storage="auto", workspace="auto", **changes):
    host = {
        "powered": True,
        "pressure": 1,
        "headroom": available,
        "ram": 16 * GIB,
        "internal_free": 100 * GIB,
    } | changes
    rows = []
    for mode in ("staged", "in-place"):
        for kind, target in (("standard", STANDARD), ("small", SMALL)):
            row = {
                "storage": mode,
                "workspace": kind,
                "model": "test",
                "profile": "c6",
                "temporary": 17 * GIB if mode == "staged" else 0,
                "limit": target - 5 * GIB // 2,
                "min_headroom": target,
            }
            row["blocked"] = session.plan.obstacles(row, host, False)
            rows.append(row)
    return session.select(rows, host, storage, workspace, 2048), rows


class Admission(unittest.TestCase):
    @patch.dict(os.environ, QWEN_DESKTOP_CHAT="1")
    def test_battery_is_advisory_only_for_the_window(self):
        result, original = choose(6 * GIB, powered=False)
        self.assertTrue(result["warnings"][0].startswith(session.WARNING))
        self.assertTrue(all("connect power" in r["blocked"] for r in original))
        self.assertIsNone(session.plan.choose(original, "auto", "auto", 2048))
        self.assertIsNone(choose(SMALL, powered=False, pressure=2)[0]["selected"])
        opts = session.start.parameters(["--folder", "/models/c6", "--no-open"])
        cmd = session.guarded_command(result["selected"], Path("/models/c6"), opts)
        self.assertIn("--desktop-battery", cmd)
        self.assertIn(str(ROOT / "desktop_guard.py"), cmd)
        self.assertTrue((ROOT / "desktop_guard.py").is_file())
        self.assertNotIn("--require-ac", cmd)
        self.assertEqual(cmd[cmd.index("--swap-mib") + 1], "192")

    def test_exact_boundaries_and_strict_benchmark(self):
        for free, kind, advisory in (
            (STANDARD, "standard", False),
            (STANDARD - 1, "small", False),
            (SMALL, "small", False),
            (SMALL - 1, "small", True),
            (6 * GIB, "small", True),
        ):
            with self.subTest(available=free):
                plan, original = choose(free)
                self.assertEqual(plan["selected"]["workspace"], kind)
                self.assertEqual(plan["conditions"]["headroom"], free)
                self.assertEqual(bool(plan["warnings"]), advisory)
                self.assertEqual(bool(plan["selected"]["warnings"]), advisory)
                self.assertFalse(plan["selected"]["blocked"])
                if advisory:
                    self.assertTrue(
                        all("memory headroom" in r["blocked"] for r in original)
                    )
                    self.assertIsNone(
                        session.plan.choose(original, "auto", "auto", 2048)
                    )

    def test_other_reasons_still_block(self):
        for conditions, reason in [
            ({"pressure": 2}, "memory pressure"),
            ({"pressure": 4}, "memory pressure"),
            ({"powered": False}, "connect power"),
            ({"ram": 6 * GIB}, "physical memory"),
        ]:
            plan, _ = choose(4 * GIB, **conditions)
            self.assertIsNone(plan["selected"])
            self.assertTrue(all(reason in row["blocked"] for row in plan["options"]))
        plan, _ = choose(6 * GIB, "staged", internal_free=10 * GIB)
        self.assertIsNone(plan["selected"])
        plan, _ = choose(6 * GIB, internal_free=10 * GIB)
        self.assertEqual(plan["selected"]["storage"], "in-place")
        with self.assertRaises(ValueError):
            choose(-1)

    def test_explicit_workspace_and_live_guard(self):
        plan, _ = choose(6 * GIB, "in-place", "standard")
        self.assertEqual(plan["selected"]["workspace"], "standard")
        self.assertIn("8.125 GiB", plan["warnings"][0])
        opts = session.start.parameters(["--folder", "/models/c6", "--no-open"])
        cmd = session.guarded_command(plan["selected"], Path("/models/c6"), opts)
        self.assertIn("nanoquant_mlx.mac.guard", cmd)
        self.assertIn("--require-ac", cmd)
        self.assertIn("--no-open", cmd)
        self.assertNotIn("--min-headroom", cmd)
        self.assertEqual(cmd[cmd.index("--gib") + 1], "5.625")
        self.assertEqual(cmd[cmd.index("--swap-mib") + 1], "192")
        self.assertEqual(cmd[cmd.index("--workspace") + 1], "standard")
        self.assertEqual(cmd[cmd.index("--storage") + 1], "in-place")

    def test_warning_text_and_html(self):
        plan, _ = choose(6 * GIB)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            session.display(plan)
        self.assertTrue(err.getvalue().encode().startswith(app_host.LOW_MEMORY))
        self.assertIn("6.00 GiB", err.getvalue())
        self.assertIn("7.375 GiB recommended", err.getvalue())
        self.assertEqual(
            app_host.problem(err.getvalue() + "Cannot open local port"), "port"
        )
        html = (
            ROOT / "kit/nanoquant-mlx/nanoquant_mlx/mac/web/index.html"
        ).read_bytes()
        self.assertEqual(session.warning_page(html, ""), html)
        page = session.warning_page(html, plan["warnings"][0] + "<script>")
        self.assertIn(b'role="status"', page)
        self.assertIn(b"7.375 GiB", page)
        self.assertIn(b"&lt;script&gt;", page)
        self.assertIn(b'id="composer"', page)

    def test_app_gets_one_advisory_before_ready(self):
        code = """
import sys,time
print('Warning. Low available memory. Only for this test.', flush=True)
print('Warning. Low available memory. Second observation.', flush=True)
print(f'Open http://127.0.0.1:{sys.argv[-1]}  ·  Qwen4 35B  ·  Ctrl+C to stop', flush=True)
time.sleep(5)
"""
        got = []
        r, w = os.pipe()
        with os.fdopen(r, "rb") as reader, os.fdopen(w, "wb") as writer:

            def send(line):
                got.append(line)
                if line.startswith("ready "):
                    writer.close()

            self.assertEqual(
                app_host.supervise([sys.executable, "-IBc", code], reader, send),
                "closed",
            )
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0], "caution")
        self.assertRegex(got[1], r"^ready [0-9]+$")

    def test_browser_chat_still_opens_by_default(self):
        options = session.start.parameters(["--folder", "/models/c6"])
        for free in (6 * GIB, 10 * GIB):
            plan, _ = choose(free)
            cmd = session.guarded_command(plan["selected"], Path("/models/c6"), options)
            self.assertNotIn("--no-open", cmd)
            self.assertEqual(cmd[cmd.index("--port") + 1], "8765")
