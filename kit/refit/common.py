"""Small pinned inputs, file validation and restartable components for Qwen fitting."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from convert import pack, ranges
from nanoquant_mlx import active_bundle as bundle
from refit import CATALOG

DATA = Path(__file__).resolve().parent / "data"
MARKER = ".qwen-fit-pending"
GIB = 1 << 30
PROFILES = ("mixed6", "fitted6")


def pin(data):
    raw = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def metadata(name, expected):
    f = DATA / name
    if f.is_symlink() or not f.is_file() or f.stat().st_size > 1 << 20:
        raise ValueError("Unrecognized fitting metadata")
    return ranges.require(f.read_bytes(), f.stat().st_size, expected)


def catalog():
    data = json.loads(metadata("catalog.json", CATALOG))
    if (
        data["version"] != "q35-h64-v1"
        or data["source"] != bundle.SOURCE
        or len(data["weights"]) != 40
        or len(data["traces"]) != 40
        or len(data["documents"]) != 96
        or len(data["shards"]) != 21
    ):
        raise ValueError("Unexpected input set")
    for layer, items in enumerate(data["weights"]):
        for (file, offset, length), expected in zip(
            items, (GIB, GIB // 2), strict=True
        ):
            if (
                Path(file).name != file
                or length != expected
                or offset < 8
                or offset + length > data["shards"][file]["size"]
            ):
                raise ValueError("Invalid expert source")
        if data["traces"][layer]["file"] != f"calibration-{layer:02d}.npz":
            raise ValueError("Unrecognized calibration file")
    return data


def target(c, name):
    if name not in PROFILES:
        raise ValueError("Unknown fitted model")
    key = name + ".json"
    raw = metadata(key, c["templates"][key])
    desc = json.loads(raw)
    if len(desc["files"]) != 57 or len(desc["recipe"]["banks"]) != 40:
        raise ValueError("Invalid deployment inventory")
    return raw, desc


def deployment(folder, profile):
    if (
        profile not in ("community", "c6")
        or (folder / ".qwen-conversion-pending").exists()
    ):
        raise ValueError("Require a verified Community or C6 model")
    raw, expected = pack.template(pack.catalog(), profile)
    verify(folder / bundle.INDEX, len(raw), hashlib.sha256(raw).hexdigest())
    actual, _ = bundle.inspect_bundle(folder)
    if actual != expected:
        raise ValueError("Unexpected base model")
    return actual


def verify(path, n, checksum):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != n:
        raise ValueError(f"Missing or invalid file {path.name}")
    with path.open("rb", buffering=0) as f:
        identity = ranges.regular(f, n)
        if bundle.file_hash(f.fileno(), n) != checksum or identity != ranges.regular(
            f, n
        ):
            raise ValueError(f"File failed verification {path.name}")
        return identity


def stream_copy(source, fd, size):
    if source.is_symlink() or not source.is_file():
        raise ValueError("Expected a regular source file")
    with source.open("rb", buffering=0) as f:
        info = ranges.regular(f, size)
        for off in range(0, size, pack.CHUNK):
            n = min(pack.CHUNK, size - off)
            data = os.pread(f.fileno(), n, off)
            if len(data) != n:
                raise OSError("Short source file")
            ranges.pwrite(fd, off, data)
        if ranges.regular(f, size) != info:
            raise ValueError("Source changed while copying")
