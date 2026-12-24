# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the prebuilt download path. No Hugging Face client required."""

import contextlib
import fcntl
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "kit").is_dir():
    raise unittest.SkipTest("Run in the assembled source distribution")
sys.path.insert(0, str(ROOT))
import prebuilt as p


class Transfer(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="C6 model ")
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.calls = []
        self.contents = {"weights.bin": b"small file", "packed.json": b"{}"}
        self.files = {
            k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in self.contents.items()
        }
        self.final = self.base / "c6"
        self.stage = self.base / ".qwen35-prebuilt"
        self.enterContext(patch.dict(os.environ))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(p, "RESERVE", 0))

    def test_root_config_is_used_once_and_installed_under_c6(self):
        hub = Mock()
        paths = []

        def download(**kwargs):
            paths.append(kwargs["filename"])
            path = kwargs["local_dir"] / kwargs["filename"]
            path.write_bytes(self.contents[path.name])
            return str(path)

        hub.hf_hub_download.side_effect = download
        self.contents["config.json"] = b"config"
        self.files["config.json"] = (6, hashlib.sha256(b"config").hexdigest())
        with patch.dict(sys.modules, huggingface_hub=hub):
            p.install(self.base, self.files)
            p.install(self.base, self.files)
        self.assertEqual(paths, ["c6/weights.bin", "c6/packed.json", "config.json"])
        self.assertEqual((self.final / "config.json").read_bytes(), b"config")
        self.assertFalse((self.stage / "config.json").exists())

    def get(self, folder, name, replace):
        self.calls.append((name, replace))
        target = folder / "c6" / name
        target.write_bytes(self.contents[name])
        return target

    def test_inventory(self):
        entries = p.inventory()
        self.assertEqual(len(entries), 63)
        self.assertEqual(sum(v[0] for v in entries.values()), 31976040187)
        self.assertEqual(sum(k.startswith("v2-bank-") for k in entries), 40)
        self.assertEqual(sum(k.endswith(".rows") for k in entries), 16)
        self.assertTrue(all(len(x[1]) == 64 for x in entries.values()))

    def test_fresh_and_repeat_offline(self):
        self.assertEqual(p.install(self.base, self.files, self.get), "installed")
        self.assertEqual(self.calls, [("weights.bin", False), ("packed.json", False)])
        self.assertEqual({f.name for f in self.final.iterdir()}, set(self.files))
        self.assertEqual(p.install(self.base, self.files, None), "existing")
        self.final.rename(self.base / "moved")
        self.assertEqual(p.install(self.base, self.files, self.get), "installed")

    def test_interruption_resumes(self):
        def interrupted(folder, name, replace):
            if name == "packed.json":
                raise KeyboardInterrupt()
            return self.get(folder, name, replace)

        with self.assertRaises(KeyboardInterrupt):
            p.install(self.base, self.files, interrupted)
        self.assertFalse(self.final.exists())
        self.assertEqual(p.install(self.base, self.files, self.get), "installed")
        self.assertEqual(self.calls, [("weights.bin", False), ("packed.json", False)])

    def test_integrity_and_repair(self):
        def bad(folder, name, replace):
            path = self.get(folder, name, replace)
            path.write_bytes(b"Small file")
            return path

        with self.assertRaisesRegex(ValueError, "Integrity"):
            p.install(self.base, self.files, bad)
        self.assertFalse(self.final.exists())
        p.install(self.base, self.files, self.get)
        self.assertIn(("weights.bin", True), self.calls)
        (self.final / "weights.bin").write_bytes(b"own edits")
        with self.assertRaisesRegex(ValueError, "differs"):
            p.install(self.base, self.files, None)
        self.assertEqual((self.final / "weights.bin").read_bytes(), b"own edits")

    def test_low_space_stops_before_network(self):
        with (
            patch.object(p.shutil, "disk_usage", return_value=Mock(free=1)),
            self.assertRaisesRegex(ValueError, "Allow"),
        ):
            p.install(self.base, self.files, self.get)
        self.assertFalse(self.final.exists())
        self.assertFalse(self.calls)

    def test_block_symlink_and_concurrent_download(self):
        m = p.private_stage(self.stage)
        with m.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "Another"):
                p.install(self.base, self.files, None)
        (self.stage / "c6/packed.json").symlink_to(m)
        with self.assertRaisesRegex(ValueError, "layout"):
            p.install(self.base, self.files, None)
        self.assertEqual(m.read_text(), p.IDENTITY)

    def test_refuse_wrong_destination_or_extra_files(self):
        with self.assertRaisesRegex(ValueError, "Integrity"):
            p.install(
                self.base, self.files, lambda folder, name, replace: self.base / "wrong"
            )
        (self.stage / "c6/private").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected file"):
            p.install(self.base, self.files, None)

    def test_external_path_is_not_followed(self):
        other = self.base / "personal"
        other.mkdir()
        self.stage.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            p.install(self.base, self.files, None)
        self.assertEqual(list(other.iterdir()), [])
