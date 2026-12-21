"""Optional, session-only copies of v2 expert banks on the local Data volume."""

from __future__ import annotations

import fcntl
import mmap
import os
import plistlib
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from .active_banks import file_stamp
from .active_budget import GIB, MIB
from .qwen4_store import read_exact

RESERVE = 64 * GIB
BLOCK = 4 * MIB
WORKSPACE = 2 * BLOCK


def require_space(free, size):
    if any(type(v) is not int or v <= 0 for v in (free, size)) or free < size + RESERVE:
        raise ValueError(
            "Too little space for the temporary experts and 64 GiB of free space"
        )


def transfer(src, dst, n, work):
    if (
        os.fstat(src).st_size != n
        or os.fstat(dst).st_size
        or os.fstat(dst).st_nlink
        or n <= 0
        or not len(work)
    ):
        raise ValueError("Require a complete source and an empty, unlinked destination")
    for offset in range(0, n, len(work)):
        with work[: min(n - offset, len(work))] as data:
            read_exact(src, data, offset)
            written = 0
            while written < len(data):
                size = os.pwrite(dst, data[written:], offset + written)
                if size <= 0:
                    raise OSError("Could not write the temporary bank")
                written += size
    os.fsync(dst)
    if os.fstat(dst).st_size != n or os.fstat(dst).st_nlink:
        raise OSError("Temporary bank length or link count changed")


def write_all(fd, block, count, pos):
    sent = 0
    while sent < count:
        with block[sent:count] as part:
            n = os.pwrite(fd, part, pos + sent)
        if not 0 < n <= count - sent:
            raise OSError("Short temporary bank write")
        sent += n


def duplex(src, dst, n, work, pool):
    """One read, one outstanding write. Wait before reusing either half."""
    if (
        os.fstat(src).st_size != n
        or os.fstat(dst).st_size
        or os.fstat(dst).st_nlink
        or n <= 0
        or len(work) < 2
        or len(work) % 2
    ):
        raise ValueError("Need a complete source and empty anonymous destination")
    stride = len(work) // 2
    future = None
    with work[:stride] as a, work[stride:] as b:
        try:
            for i, pos in enumerate(range(0, n, stride)):
                buf = (a, b)[i % 2]
                count = min(stride, n - pos)
                with buf[:count] as data:
                    read_exact(src, data, pos)
                if future is not None:
                    future.result()
                future = pool.submit(write_all, dst, buf, count, pos)
        finally:
            # Also drain a write when another read fails. Only then may the
            # memoryviews and their parent map be released.
            if future is not None:
                future.result()
    os.fsync(dst)
    if os.fstat(dst).st_size != n or os.fstat(dst).st_nlink:
        raise OSError("Temporary bank length or link count changed")


def verify(handle, length, sha):
    from .active_bundle import file_hash

    fd = handle.fileno()
    before = file_stamp(os.fstat(fd))
    if file_hash(fd, length) != sha:
        raise ValueError("Wrong temporary bank content")
    info = os.fstat(fd)
    if info.st_nlink or before != file_stamp(info):
        raise ValueError("Temporary bank changed during verification")
    return handle, before


def mirror(store, stack, directory):
    """A single verifier reads the last synced file while we copy the next."""
    from .active_bundle import bank_filename

    if sorted(store.bank_files) != [bank_filename(i) for i in range(40)]:
        raise ValueError("Expected all 40 bank files")
    names = [bank_filename(i) for i in range(40)]
    total = sum(store.sizes[k] for k in names)
    require_space(shutil.disk_usage(directory).free, total)
    copied = {}
    pending = None
    start = perf_counter()
    with (
        mmap.mmap(-1, BLOCK) as data,
        memoryview(data) as work,
        ThreadPoolExecutor(max_workers=1) as checks,
        ThreadPoolExecutor(max_workers=1) as writes,
    ):
        for name in names:
            source = store.fd(name)
            length = store.sizes[name]
            require_space(shutil.disk_usage(directory).free, length)
            handle = stack.enter_context(
                tempfile.TemporaryFile(dir=directory, buffering=0)  # noqa: SIM115
            )
            dest = handle.fileno()
            if (
                os.fstat(dest).st_dev != directory.stat().st_dev
                or os.fstat(dest).st_dev == os.fstat(source).st_dev
            ):
                raise ValueError("Separate storage required")
            fcntl.fcntl(source, fcntl.F_NOCACHE, 1)
            try:
                fcntl.fcntl(dest, fcntl.F_NOCACHE, 1)
                duplex(source, dest, length, work, writes)
            finally:
                fcntl.fcntl(source, fcntl.F_NOCACHE, 0)
            if source != store.fd(name):
                raise ValueError("Source changed")
            if pending is not None:
                previous, future = pending
                copied[previous] = future.result()
            sha = store.pin["files"][name]["sha256"]
            pending = name, checks.submit(verify, handle, length, sha)
            require_space(shutil.disk_usage(directory).free, 1)
        if pending is not None:
            name, future = pending
            copied[name] = future.result()
    for name, (handle, stamp) in copied.items():
        store.fd(name)
        info = os.fstat(handle.fileno())
        if info.st_nlink or file_stamp(info) != stamp:
            raise ValueError("Changed temporary file after readback")
    if sorted(copied) != sorted(names):
        raise ValueError("Incomplete copies")
    require_space(shutil.disk_usage(directory).free, 1)
    return copied, {"copied_bytes": total, "verified_s": perf_counter() - start}


def switch(store, descriptors):
    if set(descriptors) != set(store.bank_files):
        raise ValueError("Partial location change")
    for name, (handle, stamp) in descriptors.items():
        info = os.fstat(handle.fileno())
        if file_stamp(info) != stamp or info.st_size != store.sizes[name]:
            raise ValueError("Stale expert file")
    for name, (handle, stamp) in descriptors.items():
        store.files[name] = handle.fileno()
        store.stamps[name] = stamp
        store.bank_files[name] = handle, stamp


def destination(source, size):
    """Keep files on the internal macOS data volume, even with a custom TMPDIR."""
    root = Path("/System") / "Volumes" / "Data"
    directory = Path(tempfile.gettempdir()).resolve(strict=True)
    local = root.stat().st_dev
    if (
        directory.stat().st_dev != local
        or source.stat().st_dev == local
        or not hasattr(fcntl, "F_NOCACHE")
    ):
        raise ValueError(
            "Temporary experts require an external model and internal Mac temporary directory"
        )
    try:
        raw = subprocess.check_output(
            ["/usr/sbin/diskutil", "info", "-plist", str(root)],
            timeout=8,
            stderr=subprocess.DEVNULL,
        )
        if plistlib.loads(raw).get("Internal") is not True:
            raise ValueError("Internal storage required for temporary experts")
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException) as exc:
        raise ValueError("Could not verify internal temporary storage") from exc
    require_space(shutil.disk_usage(directory).free, size)
    return directory


def install(store, size):
    """Change descriptors once, after checking every copy, before model construction."""
    if hasattr(store, "local_copy") or type(size) is not int or size <= 0:
        raise ValueError("Invalid or duplicate temporary storage request")
    if sum(store.sizes[f] for f in store.bank_files) != size:
        raise ValueError("Wrong temporary bank total")
    directory = destination(store.folder, size)
    with ExitStack() as pending:
        copies, record = mirror(store, pending, directory)
        if record["copied_bytes"] != size:
            raise ArithmeticError("Incorrect staged bank total")
        switch(store, copies)
        store.stack.enter_context(pending.pop_all())
    store.local_copy = record
    return record
