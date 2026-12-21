# SPDX-License-Identifier: Apache-2.0
"""Offline tests of the public installer and reporting boundary. No model or network."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "kit").is_dir():
    raise unittest.SkipTest("Run in the assembled source distribution")
sys.path.insert(0, str(ROOT))
import contribute as c
import prepare as p


def setUpModule():
    c.bootstrap()


def sample():
    return {"headroom_mib": 8100, "pressure": 1, "thermal": "nominal"}


def chat(profile="c6", status="ok"):
    machine = {
        "chip": "Apple M3",
        "memory_bytes": 16 << 30,
        "os": "15.1",
        "mlx": "0.32.5",
        "python": "3.12.13",
        "tokenizers": "0.23.3",
        "internal": False,
        "protocol": "USB",
        "ac": True,
        "load": "desktop",
    }
    pair = {
        "reused": [0, 0],
        "reasoning_tokens": [12, 4],
        "first_s": [1, 1],
        "correct": [True, True],
    }
    metrics = {
        "startup_s": 1,
        "idle_s": 61,
        "footprint": 1 << 30,
        "resident": 1 << 30,
        "pressure": 1,
        "swap_growth": 0,
        "reset": True,
        "reasoning": pair,
        "direct": dict(pair, reused=[0, 5], reasoning_tokens=[0, 0]),
    }
    return {
        "kit": p.IDENTITY,
        "version": c.check.VERSION,
        "profile": profile,
        "workspace": "small",
        "storage": "staged",
        "outcome": status,
        "machine": machine,
        "metrics": metrics if status == "ok" else None,
    }


def fake(runner, mode="quick", profiles=("c6",)):
    with contextlib.redirect_stdout(io.StringIO()):
        return c.capture(
            {k: Path("private") / k for k in profiles},
            mode,
            "staged",
            "desktop",
            "unspecified",
            runner=runner,
            sample=sample,
        )


class Reporting(unittest.TestCase):
    def test_ok(self):
        data = fake(Mock(return_value=chat()))
        self.assertNotIn("private", json.dumps(data))
        self.assertEqual(c.summary(data)["visits"][0]["checks_passed"], 4)

    def test_first_stop_ends_pair(self):
        runner = Mock(return_value=chat("community", "memory"))
        data = fake(runner, "standard", ("community", "c6"))
        self.assertEqual(runner.call_count, 1)
        self.assertEqual(data["visits"][0]["status"], "memory")
        data["visits"].append(copy.deepcopy(data["visits"][0]))
        with self.assertRaises(ValueError):
            c.validate(data)

    def test_no_error_text_on_interrupt(self):
        for problem, status in (
            (OSError("private"), "no_report"),
            (KeyboardInterrupt(), "interrupted"),
        ):
            data = fake(Mock(side_effect=problem))
            self.assertEqual(data["visits"][0]["status"], status)
            self.assertNotIn("private", json.dumps(data))

    def test_completion_and_order(self):
        data = fake(
            Mock(side_effect=[chat("community"), chat()]), profiles=("community", "c6")
        )
        with self.assertRaises(ValueError):
            c.validate(dict(data, visits=data["visits"][:1]))
        with self.assertRaises(ValueError):
            c.validate(dict(data, visits=data["visits"][::-1]))
        with self.assertRaises(ValueError):
            c.validate(dict(data, mode="standard"))

    def test_private_or_invalid_fields(self):
        data = fake(Mock(return_value=chat()))
        for path, key, value in (
            ((), "runner", "a" * 64),
            ((), "email", "private"),
            (("visits", 0, "before"), "headroom_mib", False),
            (("visits", 0, "report", "machine"), "chip", "private"),
            (("visits", 0, "report", "metrics"), "prompt", "private"),
            (
                ("visits", 0, "report", "metrics", "reasoning"),
                "first_s",
                [1, float("inf")],
            ),
        ):
            bad = copy.deepcopy(data)
            obj = bad
            for k in path:
                obj = obj[k]
            obj[key] = value
            with self.assertRaises(ValueError):
                c.validate(bad)

    def test_no_overwrite_and_bad_json(self):
        data = fake(Mock(return_value=chat()))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "check.json"
            c.save(data, f)
            self.assertEqual(c.read_json(f), data)
            self.assertEqual(f.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                c.save(data, f)
            for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
                f.write_text(text)
                with self.assertRaises(ValueError):
                    c.read_json(f)
            link = f.with_name("link")
            link.symlink_to(f)
            with self.assertRaises(ValueError):
                c.read_json(link)

    def test_workloads(self):
        expected = [
            ("community", "chat"),
            ("community", "speed"),
            ("c6", "chat"),
            ("c6", "speed"),
        ]
        self.assertEqual(c.steps(["community", "c6"], "standard"), expected)
        for storage in c.STORAGE:
            cmd, _ = c.invocation(
                "speed", Path("model"), Path("out"), "standard", storage, "desktop"
            )
            self.assertEqual("--temporary-local" in cmd, storage == "staged")
            self.assertEqual(cmd[cmd.index("--slots") + 1], "8")
        with self.assertRaises(ValueError):
            c.steps(["c6", "c6"], "quick")

    def test_preview_does_not_load_model(self):
        output = io.StringIO()
        with (
            patch("subprocess.run", side_effect=AssertionError),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(c.main(["--preview"]), 0)
        self.assertIn("chip", json.loads(output.getvalue())["machine"])


class Setup(unittest.TestCase):
    def test_sizes_and_kit(self):
        catalog, templates = p.verified(p.KIT)
        sizes = p.estimate(catalog, templates)
        self.assertEqual(len(p.files(catalog)), 11)
        self.assertEqual(len(catalog["ranges"]), 299)
        self.assertLess(sizes["extra"], sizes["c6"])
        self.assertLess(sizes["single_minimum"], sizes["shared_minimum"])
        self.assertLess(sizes["shared_minimum"], sizes["separate_minimum"])

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                p.base_path(ROOT)
            with self.assertRaises(ValueError):
                p.base_path(Path("."))
            marker = folder / p.PENDING
            marker.write_text("a" * 64)
            with self.assertRaises(ValueError):
                p.state(folder, "b" * 64, None)
            self.assertEqual(p.state(folder, "a" * 64, None), "resume")
            self.assertEqual(marker.read_text(), "a" * 64)

    def test_resume_input_download(self):
        catalog, _ = p.verified(p.KIT)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / "blocks"
            folder.mkdir()
            (folder / p.PENDING).write_text(catalog["sha256"])
            run = Mock(side_effect=InterruptedError)
            with (
                patch.object(p, "snapshot_available", return_value=True),
                self.assertRaises(InterruptedError),
            ):
                p.download(base, catalog, run=run)
            self.assertEqual(run.call_args.args[0][-1], "--resume")
            self.assertTrue(run.call_args.kwargs["online"])

    def test_existing_models_only_verify(self):
        catalog, templates = p.verified(p.KIT)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for k in p.BUILDS:
                model = base / k
                model.mkdir()
                (model / "packed.json").write_bytes(
                    (p.KIT / "convert/data" / (k + ".json")).read_bytes()
                )
            run = Mock()
            with contextlib.redirect_stdout(io.StringIO()):
                p.build(base, catalog, templates, pair=True, run=run)
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                self.assertEqual(call.args[0][-2:], ["--check", "--verify"])

    def test_pair_uses_cloning_on_resume(self):
        catalog, templates = p.verified(p.KIT)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for k in (*p.BUILDS, "blocks"):
                (base / k).mkdir()
            (base / "community/packed.json").write_bytes(
                (p.KIT / "convert/data/community.json").read_bytes()
            )
            (base / "c6" / p.PENDING).write_text(templates["c6"]["sha256"])
            run = Mock(side_effect=[None, InterruptedError])
            with (
                patch.object(p, "blocks_ready"),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(InterruptedError),
            ):
                p.build(base, catalog, templates, pair=True, run=run)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[0].name, "qwen35-share")
            self.assertIn("--resume", cmd)
            self.assertFalse(run.call_args.kwargs.get("online"))


if __name__ == "__main__":
    unittest.main()
