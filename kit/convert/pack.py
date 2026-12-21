"""Offline conversion of a pinned Community snapshot and optional BF16 blocks."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from nanoquant_mlx import active_bundle as bundle
from nanoquant_mlx.active_archive import SUPPORT
from nanoquant_mlx.qwen4_rows import control_spans
from nanoquant_mlx.qwen4_store import OPS, PARTS, Field

from . import ranges

DATA = Path(__file__).resolve().parent / "data"
CHUNK = 4 << 20


def load_data(name, digest):
    path = DATA / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError("Unknown conversion metadata")
    return ranges.require(path.read_bytes(), path.stat().st_size, digest)


def catalog():
    from .pins import SOURCE_SHA256

    c = json.loads(load_data("catalog.json", SOURCE_SHA256))
    if (
        c["model"] != bundle.BASE
        or c["source"] != bundle.SOURCE
        or c["support"] != SUPPORT
        or set(c["templates"]) != {"community", "c6"}
    ):
        raise ValueError("Wrong snapshot or deployment version")
    ranges.validate(c)
    return c


def template(c, name):
    data = load_data(name + ".json", c["templates"][name])
    return data, json.loads(data)


def metadata(folder, c):
    out = {}
    for name, sha in SUPPORT.items():
        p = folder / name
        if name == "inventory.json":
            out[name] = load_data(name, sha)
        else:
            if not p.is_file() or p.stat().st_size > 24 << 20:
                raise ValueError("Missing the pinned Community metadata")
            data = p.read_bytes()
            out[name] = ranges.require(data, len(data), sha)
    return out


class Inputs:
    def __init__(self, folder, c, stack):
        self.files = {}
        for name, d in sorted(c["control_files"].items()):
            f = stack.enter_context((folder / name).open("rb", buffering=0))
            stamp = ranges.regular(f, d["size"])
            if bundle.file_hash(f.fileno(), d["size"]) != d["hash"]:
                raise ValueError(f"Community shard checksum mismatch in {name}")
            self.files[name] = (f, stamp)
        self.check()

    def check(self):
        for f, before in self.files.values():
            if ranges.regular(f, before[2]) != before:
                raise ValueError("Source shard changed during conversion")

    def read(self, name, start, count):
        f, stamp = self.files[name]
        if not 0 < count <= 16 << 20 or start < 0 or start + count > stamp[2]:
            raise ValueError("Invalid source range or tile")
        data = os.pread(f.fileno(), count, start)
        if len(data) != count:
            raise OSError("Incomplete source read")
        return data


def component(folder, name, n, expected, writer, guard):
    """Only publish a complete checked component, reusing verified earlier work."""
    guard()
    target = folder / name
    if target.is_symlink() or Path(name).name != name:
        raise ValueError("Invalid component path")
    if target.exists():
        if not target.is_file() or target.stat().st_nlink != 1:
            raise ValueError("Invalid existing component")
        with target.open("rb", buffering=0) as handle:
            if bundle.file_hash(handle.fileno(), n) != expected:
                raise ValueError(f"Existing file differs from the pinned {name}")
        return False
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".writing-", delete=False) as f:
        tmp = Path(f.name)
        try:
            fd = f.fileno()
            writer(fd)
            f.flush()
            os.fsync(fd)
            if bundle.file_hash(fd, n) != expected:
                raise ValueError(f"Converted bytes differ from the pinned {name}")
            guard()
            ranges.finish_file(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    return True


def quantize(raw, d):
    import mlx.core as mx

    rows = np.frombuffer(raw, dtype="<u2").reshape(-1, d)
    if not 1 <= len(rows) <= 1024 or d % 64 or ((rows & 0x7F80) == 0x7F80).any():
        raise ValueError("Expected finite BF16 matrix rows")
    x = mx.view(mx.array(rows), mx.bfloat16)
    w, s, b = mx.quantize(x, group_size=64, bits=6, mode="affine")
    mx.eval(w, s, b)
    if w.dtype != mx.uint32 or s.dtype != mx.bfloat16 or b.dtype != mx.bfloat16:
        raise ValueError("Inconsistent MLX quantizer types")
    return np.array(w), np.array(mx.view(s, mx.uint16)), np.array(mx.view(b, mx.uint16))


def fixed(fd, reader, fields, source, pieces, guard):
    selected = set() if pieces is None else set(pieces.catalog["matrices"])
    encoded = {k[:-6] + part for k in selected for part in PARTS}
    ordinary = {k: f for k, f in fields.items() if f.file == bundle.STATIC_FILE}
    if not encoded <= ordinary.keys():
        raise ValueError("Missing a converted tensor")
    written = 0
    for k, f in ordinary.items():
        if k in encoded:
            continue
        src = source[k]
        if f.shape != src.shape or f.dtype != src.dtype:
            raise ValueError("Unconverted tensor shape changed")
        for start in range(0, f.size, CHUNK):
            n = min(CHUNK, f.size - start)
            ranges.pwrite(
                fd, f.offset + start, reader.read(src.file, src.offset + start, n)
            )
            written += n

    def raw_order(k):
        return min(v[1] for v in pieces.catalog["matrices"][k])

    for j, k in enumerate(sorted(selected, key=raw_order)):
        if j % 20 == 0:
            guard()
        n, width = source[k].shape
        d = width * 8
        for first, raw in pieces.rows(k, n, d):
            for part, matrix in zip(PARTS, quantize(raw, d), strict=True):
                f = ordinary[k[:-6] + part]
                if (
                    not matrix.flags.c_contiguous
                    or matrix.shape[1:] != f.shape[1:]
                    or matrix.nbytes != f.width * len(matrix)
                    or first + len(matrix) > f.shape[0]
                ):
                    raise ValueError("Bad quantized output")
                ranges.pwrite(fd, f.offset + first * f.width, matrix)
                written += matrix.nbytes
    if written != sum(f.size for f in ordinary.values()):
        raise ValueError("Incomplete fixed stack")


def interleave(fd, reader, spans, count, tile):
    """Concatenate channels for each expert or lexical row, in canonical order."""
    if count <= 0 or tile <= 0 or not spans or any(w <= 0 for _, _, w in spans):
        raise ValueError("Incorrect row geometry")
    width = sum(w for _, _, w in spans)
    for first in range(0, count, tile):
        n = min(tile, count - first)
        out = np.empty((n, width), dtype=np.uint8)
        col = 0
        for name, offset, w in spans:
            raw = reader.read(name, offset + w * first, w * n)
            out[:, col : col + w] = np.frombuffer(raw, "u1").reshape(n, w)
            col += w
        ranges.pwrite(fd, first * width, out)


def spans_for(source, layer):
    spans = []
    for op in OPS:
        for part in PARTS:
            f = source[f"model.layers.{layer}.mlp.switch_mlp.{op}.{part}"]
            if f.shape[0] != 256:
                raise ValueError("Incorrect expert count")
            spans.append((f.file, f.offset, f.width))
    return spans


def build(folder, c, profile, control, blocks, guard):
    if (profile == "c6") != (blocks is not None):
        raise ValueError("C6 requires the original BF16 blocks")
    blob, desc = template(c, profile)
    inputs = metadata(control, c)
    inventory = json.loads(inputs["inventory.json"])
    source = {k: Field.from_header(v) for k, v in inventory["tensors"].items()}
    for name, data in inputs.items():
        component(
            folder,
            name,
            len(data),
            SUPPORT[name],
            lambda fd, b=data: ranges.pwrite(fd, 0, b),
            guard,
        )
    cfg, layout, fields, sizes, *_ = bundle.geometry(folder, desc["recipe"])
    bundle.validate_manifest(desc, sizes)
    heads = control_spans(cfg, inventory, layout)
    pieces = None
    if blocks is not None:
        from nanoquant_mlx.mac.common import limits

        limits()
        pieces = ranges.Pieces(c, blocks)
    finished = 0
    with ExitStack() as stack:
        print("Verifying all seven Community shards", flush=True)
        reader = Inputs(control, c, stack)

        def add(name, writer):
            nonlocal finished
            reader.check()
            status = component(
                folder, name, sizes[name], desc["files"][name]["sha256"], writer, guard
            )
            finished += 1
            print(
                f"{finished}/{len(sizes)} {'Built' if status else 'Rechecked'} {name}",
                flush=True,
            )

        add(
            bundle.STATIC_FILE,
            lambda fd: fixed(fd, reader, fields, source, pieces, guard),
        )
        for i in range(40):
            add(
                bundle.bank_filename(i),
                lambda fd, j=i: interleave(fd, reader, spans_for(source, j), 256, 8),
            )
        for i, head in enumerate(heads):
            columns = [part.at(0) for part in head]
            add(
                bundle.lookup_filename(i),
                lambda fd, j=i, s=columns: interleave(
                    fd, reader, s, layout.sizes[j], 65536
                ),
            )
        reader.check()
    if finished != 57:
        raise ValueError("Expected all 57 payload files")
    guard()
    component(
        folder,
        bundle.INDEX,
        len(blob),
        c["templates"][profile],
        lambda fd: ranges.pwrite(fd, 0, blob),
        guard,
    )
    if bundle.inspect_bundle(folder)[0] != desc:
        raise ValueError("Unexpected final deployment")
    return desc["sha256"]
