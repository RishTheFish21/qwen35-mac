# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the app lifetime and the published aggregate arithmetic."""

from __future__ import annotations

import collections
import copy
import hashlib
import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "kit").is_dir():
    raise unittest.SkipTest("Run in the assembled source distribution")
sys.path.insert(0, str(ROOT))
import app_host as host
import check_results as checks


class Arithmetic(unittest.TestCase):
    def test_small_exact_distribution(self):
        # Exhaustive reference for two subjects with different tie rates.
        answers = collections.Counter(
            sum(row) for row in itertools.product(*([[-1, 1]] * 2 + [[-1, 0, 0]] * 3))
        )
        actual = checks.distribution([(2, 1, 1), (3, 1, 0)])
        self.assertEqual(actual, [answers[i] for i in range(-5, 6)])
        self.assertEqual(checks.endpoints(checks.distribution([(2, 0, 0)])), [0, 0])

    def test_public_arithmetic(self):
        details = json.loads((ROOT / "RESULTS.json").read_bytes())
        meta = ROOT / "kit/convert/data"
        source = json.loads((meta / "catalog.json").read_bytes())["source"]
        c6 = json.loads((meta / "c6.json").read_bytes())
        lines = checks.verify(details, source, c6)
        self.assertTrue(any("-5.00, +4.29" in row for row in lines))
        for keys, value in (
            (("text_weight_bytes", "c6"), c6["payload"] - 1),
            (("c6_staged", "turns"), 2),
            (("c6_sustained", 0, "sustained_visit_complete"), True),
            (("c6_sustained", 0, "system_peak_swap_growth"), 0),
            (("c6_sustained", 0, "full_512_128_turns"), 0),
            (("direct_comparison", "c6", "peak_swap_growth"), 1),
            (("c6_memory", "min_headroom", "small"), 999),
            (("c6_memory", "cache_size_calculations", "1048576", "kv_bytes"), 512),
            (("choices", "by_subject", "biology", "c6_gains"), 4),
            (("choices", "counts", "n"), 281),
            (("choices", "interval_points"), [0, 0]),
        ):
            damaged = copy.deepcopy(details)
            node = damaged
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
            with self.assertRaises(ValueError):
                checks.verify(damaged, source, c6)


class Desktop(unittest.TestCase):
    def test_folder_override_is_only_data(self):
        launcher = ROOT / "qwen-mac"
        config = {
            "launcher": str(launcher),
            "python": sys.executable,
            "sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
            "base": "/unmounted drive",
        }
        self.assertIsNone(host.model_command(config, None))
        with tempfile.TemporaryDirectory(prefix="new location ") as temp:
            base = Path(temp)
            folder = base / "c6"
            folder.mkdir()
            self.assertIsNone(host.model_command(config, str(folder)))
            (folder / "packed.json").touch()
            (folder / "session.py").write_text("raise SystemExit(1)")
            for pick in (base, folder):
                cmd = host.model_command(config, str(pick))
                self.assertEqual(cmd[2], str(ROOT / "session.py"))
                self.assertEqual(cmd[cmd.index("--folder") + 1], str(folder))
                self.assertIn("--no-open", cmd)
            with self.assertRaises(ValueError):
                host.model_command(config | {"sha256": "0" * 64}, str(folder))
            (base / "alias").symlink_to(folder)
            self.assertIsNone(host.model_command(config, str(base / "alias")))
            (folder / "packed.json").unlink()
            (folder / "packed.json").symlink_to(launcher)
            self.assertIsNone(host.model_command(config, str(base)))

    def test_launcher_is_pinned_and_paths_are_single_arguments(self):
        launcher = ROOT / "qwen-mac"
        config = {
            "launcher": str(launcher),
            "sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
            "base": "/local folder/this model",
        }
        self.assertEqual(
            host.command(config),
            [
                str(launcher),
                "chat",
                config["base"],
                "--workspace",
                "small",
                "--no-open",
            ],
        )
        for edit in ({"base": None}, {"base": "relative"}, {"sha256": "a" * 64}):
            with self.assertRaises(ValueError):
                host.command(config | edit)

    def test_private_log_text_never_reaches_window(self):
        self.assertEqual(host.problem("pressure at private path"), "memory")
        self.assertEqual(host.problem("arbitrary private details"), "failed")

    def test_only_the_requested_local_address_is_accepted(self):
        script = """
print("Open http://127.0.0.1:1  ·  Qwen4 35B  ·  Ctrl+C to stop")
print("memory headroom")
"""
        notices = []
        r, w = os.pipe()
        with os.fdopen(r, "rb") as reader, os.fdopen(w, "wb"):
            self.assertEqual(
                host.supervise(
                    [sys.executable, "-IBc", script], reader, notices.append
                ),
                "memory",
            )
        self.assertEqual(notices, [])

    def test_parent_pipe_close_stops_just_its_child(self):
        script = """
import os, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(str(os.getpid()))
print(f'Open http://127.0.0.1:{sys.argv[-1]}  ·  Qwen4 35B  ·  Ctrl+C to stop', flush=True)
time.sleep(6)
"""
        r, w = os.pipe()
        notices = []
        with (
            tempfile.TemporaryDirectory() as name,
            os.fdopen(r, "rb") as reader,
            os.fdopen(w, "wb") as writer,
        ):

            def connected(line):
                notices.append(line)
                writer.close()

            target = Path(name) / "pid"
            status = host.supervise(
                [sys.executable, "-IBc", script, str(target)], reader, connected
            )
            self.assertEqual(status, "closed")
            self.assertEqual(len(notices), 1)
            self.assertRegex(notices[0], r"^ready [0-9]{4,5}$")
            with self.assertRaises(ProcessLookupError):
                os.kill(int(target.read_text()), 0)
