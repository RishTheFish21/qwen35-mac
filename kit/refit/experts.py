"""Bounded, layer-by-layer fit. Application threads read no user documents."""

from __future__ import annotations

import io
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from time import perf_counter

import numpy as np
from convert import pack, ranges
from nanoquant_mlx import active_banks as banks
from nanoquant_mlx import active_bundle as bundle
from refit.alg import q35_rotated as rotation
from refit.alg import q35_rounding as rounding
from refit.alg.q35_banks import encode_row
from refit.alg.q35_sample_fit import Design
from refit.alg.q35_source_replay import floats
from refit.common import MARKER, deployment, stream_copy, target

ROW_BYTES = 2 * 512 * 2048


def layers(desc, layer=None):
    items = desc["recipe"]["banks"]
    ids = [i for i, s in enumerate(items) if s is not None]
    if layer is not None:
        if type(layer) is not int or layer not in ids:
            raise ValueError("Select one of the fitted layers listed by plan")
        ids = [layer]
    for i in ids:
        f = items[i]
        if (
            f["layer"] != i
            or f["method"] != "h64x64-feedback-routed"
            or f["code"] not in ("334", "444")
            or f["sha256"] != desc["files"][bundle.bank_filename(i)]["sha256"]
        ):
            raise ValueError("Unsupported bank recipe")
    return ids


class Sources:
    """Each shard is checked in full once and remains open until the build exits."""

    def __init__(self, stack, folder, c):
        self.stack = stack
        self.root = folder
        self.catalog = c
        self.live = {}

    def handle(self, name):
        if name not in self.live:
            desc = self.catalog["shards"][name]
            path = self.root / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing original weights {name}")
            handle = self.stack.enter_context(path.open("rb", buffering=0))
            fd = handle.fileno()
            token = ranges.regular(handle, desc["size"])
            if bundle.file_hash(fd, desc["size"]) != desc["hash"]:
                raise ValueError(f"Original checksum mismatch in {name}")
            self.live[name] = (handle, token)
        return self.live[name][0]

    def check(self):
        for name, (handle, token) in self.live.items():
            if ranges.regular(handle, self.catalog["shards"][name]["size"]) != token:
                raise ValueError(f"Original changed during fitting in {name}")

    def row(self, layer, expert):
        if (
            type(expert) is not int
            or not 0 <= expert < 256
            or type(layer) is not int
            or not 0 <= layer < 40
        ):
            raise ValueError("Invalid expert address")
        packed = []
        for name, offset, n in self.catalog["weights"][layer]:
            width = n // 256
            raw = os.pread(self.handle(name).fileno(), width, offset + expert * width)
            if len(raw) != width:
                raise OSError("Truncated original expert")
            packed.append(np.frombuffer(raw, dtype="<u2"))
        incoming, down = packed
        gate, up = incoming.reshape(2, 512, 2048)
        return gate, up, down.reshape(2048, 512)


def design(c, folder, i):
    if (folder / MARKER).exists():
        raise ValueError("Finish the calibration step first")
    record = c["traces"][i]
    path = folder / record["file"]
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != record["bytes"]
    ):
        raise ValueError("Unexpected layer trace")
    # Read only the expected number of bytes. Check the digest before parsing arrays.
    with path.open("rb") as f:
        blob = ranges.require(
            f.read(record["bytes"] + 1), record["bytes"], record["sha256"]
        )
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        x, ids, p = z["x"], z["ids"], z["p"]
    if x.shape != (12288, 2048) or x.dtype != np.uint16 or ids.shape != (12288, 8):
        raise ValueError("Unexpected trace geometry")
    return Design((floats(x), ids, p, [128] * 96), 20, 8501 + i)


def ordered(read, compute, n, workers):
    """Bound the outstanding raw inputs and write in logical expert order."""
    if (
        type(workers) is not int
        or workers not in (1, 2, 3)
        or type(n) is not int
        or not 1 <= n <= 256
    ):
        raise ValueError("Unsupported worker geometry")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for i in range(n):
            queue.append(pool.submit(compute, i, read(i)))
            if len(queue) >= workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def bank(fd, c, desc, trace, source, kernel, index, workers, guard):
    f = desc["recipe"]["banks"][index]
    layout = banks.descriptor(
        index, f["code"], f["method"], list(range(256)), f["recipe"]
    )
    recipe = design(c, trace, index)

    def read(e):
        return source.row(index, e)

    def fit(e, raw):
        x, _ = recipe.take(e, "routed")
        return rotation.fit(
            kernel, tuple(map(floats, raw)), x, f["code"], "h64x64", reg=1.0
        )

    offset = 0
    for e, grids in enumerate(ordered(read, fit, 256, workers), 1):
        for part in encode_row(layout, grids):
            ranges.pwrite(fd, offset, part)
            offset += len(part)
        if offset != e * layout["stride"]:
            raise ArithmeticError("Unexpected encoded row length")
        if e % 32 == 0:
            guard()
            source.check()
            print(f"Layer {index:02d}, {e}/256 experts", flush=True)
    if offset != layout["size"]:
        raise ValueError("Incomplete layer")


def build(c, a, guard):
    blob, desc = target(c, a.profile)
    selected = layers(desc, a.layer)
    with ExitStack() as stack:
        source = Sources(stack, a.original, c)
        # Compile the original coordinate-refinement loop into a private directory.
        if rounding.SOURCE.is_symlink() or rounding.SOURCE.stat().st_size > 1 << 20:
            raise ValueError("Invalid local kernel")
        ranges.require(
            rounding.SOURCE.read_bytes(),
            rounding.SOURCE.stat().st_size,
            c["algorithms"]["q35_rounding.c"],
        )
        kernel = stack.enter_context(rounding.compiled(a.out))
        for i in selected:
            name = bundle.bank_filename(i)
            meta = desc["files"][name]
            start = perf_counter()
            wrote = pack.component(
                a.out,
                name,
                meta["bytes"],
                meta["sha256"],
                lambda fd, j=i: bank(
                    fd, c, desc, a.trace, source, kernel, j, a.workers, guard
                ),
                guard,
            )
            print(
                f"{'Fitted' if wrote else 'Rechecked'} {name} in {perf_counter() - start:.1f} s",
                flush=True,
            )
        source.check()
    if a.layer is not None:
        return
    base = deployment(a.c6, "c6")
    fitted = {bundle.bank_filename(i) for i in selected}
    for name, meta in desc["files"].items():
        if name in fitted:
            continue
        if base["files"][name] != meta:
            raise ValueError("A required C6 component differs")
        pack.component(
            a.out,
            name,
            meta["bytes"],
            meta["sha256"],
            lambda fd, k=name, n=meta["bytes"]: stream_copy(a.c6 / k, fd, n),
            guard,
        )
        print(f"Verified {name}", flush=True)
    for name, checksum in pack.SUPPORT.items():
        src = a.c6 / name
        n = src.stat().st_size
        if not 0 < n <= 24 << 20:
            raise ValueError("Unexpected support file")
        pack.component(
            a.out,
            name,
            n,
            checksum,
            lambda fd, p=src, size=n: stream_copy(p, fd, size),
            guard,
        )
    pack.component(
        a.out,
        bundle.INDEX,
        len(blob),
        c["templates"][a.profile + ".json"],
        lambda fd: ranges.pwrite(fd, 0, blob),
        guard,
    )
    if bundle.inspect_bundle(a.out)[0] != desc:
        raise ValueError("Deployment differs from the selected model")
