"""Measured file residency and bounded, page-aligned one-pass tensor reads on Darwin."""

from __future__ import annotations

import ctypes
import mmap
import os
import sys

import numpy as np

from .qwen4_store import read_exact

PAGE = mmap.PAGESIZE
TILE = 8 << 20


def span(start, size, whole, page=PAGE):
    if (
        any(type(i) is not int for i in (start, size, whole, page))
        or start < 0
        or size <= 0
        or whole < start + size
        or page <= 0
        or page & (page - 1)
    ):
        raise ValueError("Invalid byte range or page geometry")
    return start // page * page, min(whole, ((start + size + page - 1) // page) * page)


def tiles(start, size, whole, *, page=PAGE, limit=TILE):
    first, last = span(start, size, whole, page)
    if type(limit) is not int or limit < page or limit % page:
        raise ValueError("Invalid staging tile")
    for begin in range(first, last, limit):
        end = min(last, begin + limit)
        a = max(start, begin)
        b = min(start + size, end)
        yield begin, end - begin, a - begin, a - start, b - a


def aligned(fd, buffer, offset):
    """Read only into a bounded page-aligned mapping. Return physical range bytes and calls."""
    whole = os.fstat(fd).st_size
    count = 0
    actual = 0
    with memoryview(buffer).cast("B") as out:
        first, last = span(offset, len(out), whole)
        with mmap.mmap(-1, min(TILE, last - first)) as stage, memoryview(stage) as view:
            for begin, n, src, dst, length in tiles(offset, len(out), whole):
                with view[:n] as tile:
                    read_exact(fd, tile, begin)
                    out[dst : dst + length] = tile[src : src + length]
                    actual += n
                    count += 1
    return actual, count


def resident(fd, start, size):
    """Read the INCORE bit only for this process's read-only project file."""
    if sys.platform != "darwin":
        raise NotImplementedError("Darwin mincore only")
    first, last = span(start, size, os.fstat(fd).st_size)
    if last - first > (1 << 30):
        raise ValueError("Residency sample too large")
    native = ctypes.CDLL(None, use_errno=True)
    fn = native.mincore
    fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    fn.restype = ctypes.c_int
    n = last - first
    pages = (ctypes.c_uint8 * ((n + PAGE - 1) // PAGE))()
    # Copy-on-write makes the address available through Python's buffer protocol.
    # No page is written or touched by the caller.
    with mmap.mmap(fd, n, access=mmap.ACCESS_COPY, offset=first) as buf:
        start = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        if fn(start, n, pages) != 0:
            raise OSError(ctypes.get_errno(), "mincore failed")
    return sum(int(v) & 1 for v in pages) * PAGE


def slide(fd, buffer, offset):
    """Page-size multiple into its final mapping plus at most one page of scratch.

    Read from the start of the first page. Slide the valid prefix toward byte 0
    with a contiguous overlap-safe assignment, then read the missing suffix.
    The caller cannot observe the output until the whole operation completes.
    """
    dst = np.frombuffer(buffer, dtype=np.uint8)
    if not dst.flags.writeable:
        raise ValueError("Read-only target")
    whole = os.fstat(fd).st_size
    n = dst.size
    first, last = span(offset, n, whole)
    if dst.ctypes.data % PAGE or n % PAGE:
        return aligned(fd, buffer, offset)
    read_exact(fd, dst, first)
    cut = offset - first
    if not cut:
        return n, 1
    dst[: n - cut] = dst[cut:]
    tail = last - first - n
    if not cut <= tail <= PAGE:
        raise ArithmeticError("Broken page coverage")
    with mmap.mmap(-1, tail) as page_handle, memoryview(page_handle) as suffix:
        read_exact(fd, suffix, first + n)
        dst[n - cut :] = suffix[:cut]
    return n + tail, 2


def unpack_bank(fd, fields, buffers, *, count=256):
    """Transpose a row-interleaved archive into nine contiguous MLX arrays."""
    stride = sum(f.width for f in fields)
    if (
        not 1 <= count <= 256
        or len(fields) != len(buffers)
        or not fields
        or not 0 < stride <= TILE
        or stride * count != os.fstat(fd).st_size
    ):
        raise ValueError("Invalid full bank geometry")
    col = 0
    outputs = []
    for f, b in zip(fields, buffers, strict=True):
        if (
            f.offset != col
            or f.width <= 0
            or b.nbytes != count * f.width
            or not b.flags.c_contiguous
            or not b.flags.writeable
        ):
            raise ValueError("Invalid archive column")
        col += f.width
        outputs.append(b.view(np.uint8).reshape(count, -1))
    per = max(1, TILE // stride)
    with mmap.mmap(-1, per * stride) as scratch:

        def transpose(start, n):
            data = np.frombuffer(scratch, dtype=np.uint8, count=n * stride).reshape(
                n, stride
            )
            read_exact(fd, data, start * stride)
            for f, col in zip(fields, outputs, strict=True):
                col[start : start + n] = data[:, f.offset : f.offset + f.width]

        for start in range(0, count, per):
            transpose(start, min(per, count - start))
    return stride * count, (count + per - 1) // per


def canonical(store, fields, buffers, pairs):
    """Fast path only for a one-to-one, full bank. The caller sets F_NOCACHE."""
    if pairs != [(i, i) for i in range(256)]:
        return False
    if (
        len(fields) != 9
        or len(buffers) != 9
        or any(
            f.size != b.nbytes
            or f.shape != b.shape
            or b.shape[0] != 256
            or not b.flags.writeable
            or not b.flags.c_contiguous
            for f, b in zip(fields, buffers, strict=True)
        )
    ):
        raise ValueError("Wrong full layer geometry")
    archives = getattr(store, "bank_files", {})
    total = sum(f.size for f in fields)
    if fields[0].file in archives:
        from .active_banks import file_stamp

        if any(f.file != fields[0].file for f in fields):
            raise ValueError("Mixed archives")
        handle, stamp = archives[fields[0].file]
        fd = handle.fileno()
        if file_stamp(os.fstat(fd)) != stamp:
            raise ValueError("Archive changed before scan")
        actual, calls = unpack_bank(fd, fields, buffers)
        if file_stamp(os.fstat(fd)) != stamp:
            raise ValueError("Archive changed during scan")
    else:
        if any(f.file in archives for f in fields):
            raise ValueError("Mixed control and packed layer")
        fs = [
            (store.fd(f.file), b, f.offset)
            for f, b in zip(fields, buffers, strict=True)
        ]
        if store.workers > 1:
            from concurrent.futures import wait

            tasks = []
            try:
                for args in fs:
                    tasks.append(store.pool.submit(slide, *args))
            finally:
                wait(tasks)
            runs = [task.result() for task in tasks]
        else:
            runs = [slide(*args) for args in fs]
        actual, calls = map(sum, zip(*runs, strict=True))
    store.stats["expert_bytes"] += total
    store.stats["calls"] += calls
    store.stats["read_padding"] += actual - total
    store.stats["aligned_layers"] += 1
    return True


def tensor_once(fd, buffer, offset):
    """One-shot large static fields use the same transfer contract as a full bank."""
    import fcntl

    if buffer.nbytes < 1 << 20 or not hasattr(fcntl, "F_NOCACHE"):
        read_exact(fd, buffer, offset)
        return 0
    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    try:
        actual, _ = slide(fd, buffer, offset)
        return actual - buffer.nbytes
    finally:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 0)
