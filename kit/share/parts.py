"""Rebuild only new weights and clone identical components on one APFS volume."""

from __future__ import annotations

import ctypes
import os
import stat
import tempfile
from pathlib import Path

from convert import pack, ranges
from refit import common

bundle = pack.bundle
PROFILES = ("c6", *common.PROFILES)


def recipe(profile):
    if profile not in PROFILES:
        raise ValueError("Choose c6, mixed6 or fitted6")
    c = pack.catalog()
    prior = "community" if profile == "c6" else "c6"
    _, source = pack.template(c, prior)
    raw, target = (
        pack.template(c, "c6")
        if profile == "c6"
        else common.target(common.catalog(), profile)
    )
    if source["files"].keys() != target["files"].keys() or len(target["files"]) != 57:
        raise ValueError("Unexpected model file layout")
    shared = {
        name: record
        for name, record in target["files"].items()
        if source["files"][name] == record
    }
    changed = (
        {bundle.STATIC_FILE}
        if profile == "c6"
        else {
            bundle.bank_filename(i)
            for i, v in enumerate(target["recipe"]["banks"])
            if v is not None
        }
    )
    if set(shared) != set(target["files"]) - changed:
        raise ValueError("The pinned profiles differ in an unexpected component")
    return prior, source, raw, target, shared


def plan(profile):
    prior, _, _, target, same = recipe(profile)
    cloned = sum(v["bytes"] for v in same.values())
    return {
        "base": prior,
        "profile": profile,
        "sha256": target["sha256"],
        "payload": target["payload"],
        "common_files": len(same),
        "clone_eligible_bytes": cloned,
        "new_payload_bytes": target["payload"] - cloned,
    }


def clone(src, dst):
    if (
        src.is_symlink()
        or not src.is_file()
        or os.path.lexists(dst)
        or src.stat().st_dev != dst.parent.stat().st_dev
    ):
        raise ValueError("Cloning requires two distinct paths on one volume")
    fn = getattr(ctypes.CDLL(None, use_errno=True), "fclonefileat", None)
    if fn is None:
        raise OSError("This system does not support APFS cloning")
    fn.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32)
    fn.restype = ctypes.c_int
    directory = os.open(dst.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        with os.fdopen(
            os.open(src, os.O_RDONLY | os.O_NOFOLLOW), "rb", buffering=0
        ) as source:
            fd = source.fileno()
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or not os.path.samestat(
                before, src.lstat()
            ):
                raise ValueError("File changed before clone")
            identity = ranges.regular(source, before.st_size)
            if fn(fd, directory, os.fsencode(dst.name), 0) != 0:
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code) + " during APFS clone")
            if (
                not os.path.samestat(before, src.lstat())
                or ranges.regular(source, before.st_size) != identity
                or dst.is_symlink()
                or not dst.is_file()
                or dst.stat().st_nlink != 1
                or os.path.samefile(src, dst)
                or dst.stat().st_size != before.st_size
            ):
                raise ValueError("Changed input or invalid cloned output")
    finally:
        os.close(directory)


def publish(src, dst, record, guard):
    """Check the actual clone. Commit a new file without replacing an existing one."""
    guard()
    if src.name != dst.name or src.is_symlink() or not src.is_file():
        raise ValueError("Use a regular source with the expected filename")
    n, sha = record["bytes"], record["sha256"]
    if os.path.lexists(dst):
        if dst.is_symlink() or dst.stat().st_nlink != 1 or os.path.samefile(src, dst):
            raise ValueError("A resumed file must be independent")
        common.verify(dst, n, sha)
        return False
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".cloning-") as tmp:
        path = Path(tmp) / dst.name
        clone(src, path)
        common.verify(path, n, sha)
        with path.open("rb", buffering=0) as f:
            os.fsync(f.fileno())
        guard()
        ranges.finish_file(path, dst)
    return True


class FixedReader:
    """Community's fixed.bin already contains every unchanged static value."""

    def __init__(self, file, n):
        self.file = file
        self.identity = ranges.regular(file, n)

    def check(self):
        if ranges.regular(self.file, self.identity[2]) != self.identity:
            raise ValueError("Community static stack changed during conversion")

    def read(self, name, start, count):
        if (
            name != bundle.STATIC_FILE
            or type(start) is not int
            or type(count) is not int
            or start < 0
            or not 0 < count <= pack.CHUNK
            or start + count > self.identity[2]
        ):
            raise ValueError(
                "Requested range outside the verified Community static stack"
            )
        data = os.pread(self.file.fileno(), count, start)
        if len(data) != count:
            raise OSError("Short Community static read")
        return data


def rebuild(base, out, blocks, guard):
    """Use the exact six-bit quantizer and byte order of the ordinary converter."""
    from nanoquant_mlx.mac.common import limits

    limits()
    catalog = pack.catalog()
    _, prior, blob, desc, _ = recipe("c6")
    for name, sha in pack.SUPPORT.items():
        p = base / name
        if p.is_symlink() or not p.is_file() or not 0 < p.stat().st_size <= 24 << 20:
            raise ValueError("Unexpected support file")
        publish(p, out / name, {"bytes": p.stat().st_size, "sha256": sha}, guard)
    old, geometry = bundle.inspect_bundle(base)
    if old != prior:
        raise ValueError("Changed Community model")
    source = geometry[2]
    _, _, fields, sizes, *_ = bundle.geometry(out, desc["recipe"])
    bundle.validate_manifest(desc, sizes)
    pieces = ranges.Pieces(catalog, blocks)
    name = bundle.STATIC_FILE
    original = prior["files"][name]
    if (base / name).is_symlink() or not (base / name).is_file():
        raise ValueError("Invalid static input")
    with (base / name).open("rb", buffering=0) as f:
        reader = FixedReader(f, original["bytes"])
        if bundle.file_hash(f.fileno(), original["bytes"]) != original["sha256"]:
            raise ValueError("Unexpected Community static bytes")
        reader.check()
        pack.component(
            out,
            name,
            sizes[name],
            desc["files"][name]["sha256"],
            lambda fd: pack.fixed(fd, reader, fields, source, pieces, guard),
            guard,
        )
        reader.check()
    guard()
    pack.component(
        out,
        bundle.INDEX,
        len(blob),
        catalog["templates"]["c6"],
        lambda fd: ranges.pwrite(fd, 0, blob),
        guard,
    )
    if bundle.inspect_bundle(out)[0] != desc:
        raise ValueError("Different C6 model after rebuilding")
