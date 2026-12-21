"""Build or fetch the exact compact BF16 input in bounded verified pieces."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
import time
import urllib.request
from pathlib import Path

MIB = 1 << 20
HEX = re.compile("[a-f0-9]{64}")


def regular(f, size):
    info = os.fstat(f.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise ValueError("Unexpected input size or file type")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def require(data, n, sha):
    if len(data) != n or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Size or SHA-256 mismatch in release data")
    return data


def validate(catalog):
    """Validate all extents and prove that every byte belongs to exactly one row."""
    last = {}
    size = 0
    if not HEX.fullmatch(catalog["sha256"]):
        raise ValueError("Expected a pinned combined digest")
    for name, offset, n, sha in catalog["ranges"]:
        if (
            not re.fullmatch(r"model-[0-9]{5}-of-00033\.safetensors", name)
            or not HEX.fullmatch(sha)
            or type(n) is not int
            or type(offset) is not int
            or not 1 <= n <= 32 * MIB
            or offset < last.get(name, 8)
            or offset + n > catalog["raw_sizes"][name]
        ):
            raise ValueError("Overlapping or invalid release ranges")
        last[name] = offset + n
        size += n
    cursor = 0
    for off, n in sorted(
        (v[1], v[2]) for spans in catalog["matrices"].values() for v in spans
    ):
        if type(off) is not int or off != cursor or type(n) is not int or n <= 0:
            raise ValueError("Unexpected compact input mapping")
        cursor += n
    if (
        cursor != size
        or size != catalog["bytes"]
        or last.keys() != catalog["raw_sizes"].keys()
    ):
        raise ValueError("Incomplete slice coverage")


def pwrite(fd, offset, data):
    view = memoryview(data).cast("B")
    while view:
        n = os.pwrite(fd, view, offset)
        if n <= 0:
            raise OSError("Incomplete output")
        view = view[n:]
        offset += n


def download(descriptor, source, size, *, opener=urllib.request.urlopen):
    """A server that ignores the range must never trigger a full shard download."""
    name, offset, count, sha = descriptor
    url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{name}"
    end = offset + count - 1
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
    )
    with opener(req, timeout=90) as reply:
        if (
            reply.status != 206
            or not reply.geturl().startswith("https://")
            or reply.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}"
            or reply.headers.get("Content-Encoding", "identity") != "identity"
            or int(reply.headers.get("Content-Length", count)) != count
        ):
            raise ValueError(
                "Server did not supply the pinned range. Use a local source directory."
            )
        return require(reply.read(count + 1), count, sha)


def obtain(desc, catalog, local):
    name, start, n, sha = desc
    size = catalog["raw_sizes"][name]
    if local is not None:
        with (local / name).open("rb", buffering=0) as handle:
            before = regular(handle, size)
            data = os.pread(handle.fileno(), n, start)
            if regular(handle, size) != before:
                raise OSError("Original file changed during read")
            return require(data, n, sha)
    for attempt in range(3):
        try:
            return download(desc, catalog["source"], size)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise AssertionError("Unreachable")


def finish_file(source, target):
    """Publish on the same volume without replacing another file."""
    os.link(source, target, follow_symlinks=False)
    source.unlink()


def stage_file(directory, target, n, sha, generate):
    """Recheck a finished block before reusing it. Never trust a partial write."""
    filename = directory / target
    if filename.is_symlink():
        raise ValueError("Linked staging file")
    if filename.exists():
        with filename.open("rb", buffering=0) as f:
            regular(f, n)
            return require(f.read(n + 1), n, sha)
    data = require(generate(), n, sha)
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=".incoming-", delete=False
    ) as f:
        p = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            require(f.read(n + 1), n, sha)
            finish_file(p, filename)
        finally:
            p.unlink(missing_ok=True)
    return data


def gather(catalog, directory, local, guard):
    """A directory of independent blocks permits interruption and exact recovery."""
    validate(catalog)
    combined = hashlib.sha256()
    for i, desc in enumerate(catalog["ranges"]):
        guard()
        _, _, n, sha = desc
        data = stage_file(
            directory,
            f"block-{i:04d}.bf16",
            n,
            sha,
            lambda d=desc: obtain(d, catalog, local),
        )
        combined.update(data)
        del data
        if (i + 1) % 25 == 0 or i + 1 == len(catalog["ranges"]):
            print(f"Verified {i + 1}/{len(catalog['ranges'])} BF16 blocks", flush=True)
    if combined.hexdigest() != catalog["sha256"]:
        raise ValueError("Incomplete combined BF16 input")


class Pieces:
    """Read concatenated original matrices without retaining full tensors."""

    def __init__(self, catalog, directory):
        validate(catalog)
        self.catalog = catalog
        self.directory = directory
        self.cached = None
        self.parts = []
        offset = 0
        for i, (_, _, count, sha) in enumerate(catalog["ranges"]):
            self.parts.append((offset, offset + count, i, sha))
            offset += count

    def read(self, offset, count):
        if min(offset, count) < 0 or offset + count > self.catalog["bytes"]:
            raise ValueError("Reading beyond the compact input")
        pieces = []
        for a, b, i, sha in self.parts:
            start = max(offset, a)
            stop = min(offset + count, b)
            if start >= stop:
                continue
            if self.cached is None or self.cached[0] != i:
                p = self.directory / f"block-{i:04d}.bf16"
                if p.is_symlink():
                    raise ValueError("Linked input block")
                with p.open("rb", buffering=0) as f:
                    regular(f, b - a)
                    self.cached = (i, require(f.read(b - a + 1), b - a, sha))
            pieces.append(self.cached[1][start - a : stop - a])
            if stop == offset + count:
                break
        raw = b"".join(pieces)
        if len(raw) != count:
            raise OSError("Incomplete BF16 read")
        return raw

    def rows(self, key, n, d):
        width = d * 2
        seen = 0
        for first, offset, count in self.catalog["matrices"][key]:
            if first != seen or count % width or first + count // width > n:
                raise ValueError("Unexpected row boundary")
            for j in range(0, count // width, 1024):
                rows = min(1024, count // width - j)
                yield first + j, self.read(offset + width * j, width * rows)
            seen += count // width
        if seen != n:
            raise ValueError("Missing matrix rows")
