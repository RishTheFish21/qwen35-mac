"""Write-once study inputs and per-attempt receipts for the new Qwen measurements."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from q35_protocol import canonical, digest, fingerprint, label
from qwen4_inventory import ROOT

STUDIES = ROOT / "studies"


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > (32 << 20):
        raise ValueError("Invalid study artifact")
    return json.loads(path.read_bytes())


def atomic(path, payload, *, replace=False):
    """Publish only a complete file. Hard-link publication refuses an existing name."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".pending-", delete=False
    ) as f:
        pending = Path(f.name)
        try:
            f.write(canonical(payload) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        if replace:
            os.replace(pending, path)
        else:
            os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def freeze(path, payload):
    try:
        atomic(path, payload)
    except FileExistsError:
        if canonical(read(path)) != canonical(payload):
            raise ValueError(
                "Frozen inputs changed. Choose a new study label."
            ) from None


def make_folder(root, *names):
    if root.is_symlink():
        raise ValueError("Unsafe study root")
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        root = root / label(name)
        if root.is_symlink():
            raise ValueError("Unsafe study path")
        root.mkdir(exist_ok=True)
    return root


def inspect_guard(path, request_hash, limit):
    data = read(path)
    if data.get("request") != request_hash or data["limit"] != limit:
        raise ValueError("Guard is bound to a different specification or budget")
    return data


def passed(data):
    return (
        data["exit"] == 0
        and data["stop_reason"] is None
        and data["max_pressure"] == 1
        and 0 < max(data["peak_footprint"], data["peak_resident"]) <= data["limit"]
        and data["peak_swap_growth"] == 0
        and data.get("require_ac") is True
    )


class Trial:
    def __init__(self, study, run, spec, *, base=STUDIES):
        self.path = make_folder(base, study, run)
        self.spec = spec
        self.key = fingerprint(spec)

    @contextmanager
    def locked(self):
        fd = os.open(
            self.path / ".trial.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            freeze(self.path / "spec.json", self.spec)
            yield self
        finally:
            os.close(fd)

    def begin(self, *, resume=False):
        if fingerprint(read(self.path / "spec.json")) != self.key:
            raise ValueError("Different specification")
        if (self.path / "final.json").exists():
            raise FileExistsError("Already finalized")
        attempts = sorted(self.path.glob("try-*"))
        for i, folder in enumerate(attempts, 1):
            if (
                folder.is_symlink()
                or folder.name != f"try-{i:04d}"
                or not folder.is_dir()
            ):
                raise ValueError("Invalid attempt sequence")
            if (folder / "receipt.json").exists():
                receipt = self.verify_receipt(folder)
                if receipt["state"] == "success":
                    raise ValueError(
                        "Successful attempt missing final receipt. Recover it first."
                    )
        if attempts and not resume:
            raise FileExistsError("Use resume for an unfinished attempt")
        folder = self.path / f"try-{len(attempts) + 1:04d}"
        folder.mkdir()
        request = {
            "spec_sha256": self.key,
            "attempt": folder.name,
            "started_ns": time.time_ns(),
        }
        atomic(folder / "request.json", request)
        return folder, fingerprint(request)

    def finish(self, folder, *, state, reason=None):
        if state not in ("success", "stopped", "failed", "skipped", "interrupted"):
            raise ValueError("Unknown attempt state")
        if folder.parent != self.path or folder.is_symlink():
            raise ValueError("Foreign attempt")
        available = {}
        for name in (
            "request.json",
            "worker-guard.json",
            "result.json",
            "partial.json",
        ):
            path = folder / name
            if path.exists():
                read(path)
                available[name] = digest(path)
        receipt = {
            "spec_sha256": self.key,
            "state": state,
            "reason": reason,
            "files": available,
            "finished_ns": time.time_ns(),
        }
        self.verify_receipt(folder, receipt)
        atomic(folder / "receipt.json", receipt)
        if state == "success":
            self.seal(folder)
        return receipt

    def verify_receipt(self, folder, receipt=None):
        if folder.parent != self.path or folder.is_symlink():
            raise ValueError("Untrusted attempt directory")
        if receipt is None:
            receipt = read(folder / "receipt.json")
        if (
            receipt["spec_sha256"] != self.key
            or fingerprint(read(self.path / "spec.json")) != self.key
        ):
            raise ValueError("Experiment inputs changed")
        files = receipt["files"]
        if "request.json" not in files or set(files) - {
            "request.json",
            "worker-guard.json",
            "result.json",
            "partial.json",
        }:
            raise ValueError("Invalid receipt files")
        for name, expected in files.items():
            path = folder / name
            if path.is_symlink() or not path.is_file() or digest(path) != expected:
                raise ValueError("Study payload changed")
        req = read(folder / "request.json")
        if req["spec_sha256"] != self.key or req["attempt"] != folder.name:
            raise ValueError("Wrong attempt")
        if receipt["state"] == "success":
            if "result.json" not in files:
                raise ValueError("No finished result")
            data = read(folder / "result.json")
            if data["request"] != fingerprint(req) or data["spec_sha256"] != self.key:
                raise ValueError("Wrong run fingerprint")
            if self.spec["backend"] != "synthetic" and (
                "worker-guard.json" not in files
                or not passed(
                    inspect_guard(
                        folder / "worker-guard.json",
                        fingerprint(req),
                        self.spec["budget"]["limit"],
                    )
                )
            ):
                raise ValueError("Invalid guard for a completed run")
        return receipt

    def seal(self, folder):
        receipt = self.verify_receipt(folder)
        if receipt["state"] != "success":
            raise ValueError("Cannot finalize a failed attempt")
        atomic(
            self.path / "final.json",
            {
                "attempt": folder.name,
                "spec_sha256": self.key,
                "receipt_sha256": digest(folder / "receipt.json"),
            },
        )

    def result(self):
        final = read(self.path / "final.json")
        folder = self.path / label(final["attempt"])
        if (
            folder.is_symlink()
            or final["spec_sha256"] != self.key
            or digest(folder / "receipt.json") != final["receipt_sha256"]
            or self.verify_receipt(folder)["state"] != "success"
        ):
            raise ValueError("Invalid finalization")
        return read(folder / "result.json")
