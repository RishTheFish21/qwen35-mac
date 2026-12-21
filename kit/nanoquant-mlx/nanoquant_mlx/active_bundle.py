"""Self-contained Qwen4 text bundles with mixed affine experts and a sparse on-disk table.

Only the pinned inventory and well-defined encoding recipes determine strides, file
names and shapes. A bundle never loads repository code or follows arbitrary paths.
"""

from __future__ import annotations

import fcntl
import hashlib
import mmap
import os
import re
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np

from nanoquant_mlx import active_banks as banks
from nanoquant_mlx import active_static as fixed
from nanoquant_mlx import qwen4_hadamard as basis
from nanoquant_mlx.active_archive import scatter_experts, support
from nanoquant_mlx.active_budget import STATIC
from nanoquant_mlx.qwen4_store import (
    DTYPES,
    OPS,
    PARTS,
    PROJECT,
    REVISION,
    Field,
    Store,
    anonymous,
    check_geometry,
    read_exact,
    read_json,
)

FORMAT = "modellab-qwen4-text-v2"
INDEX = "packed.json"
STATIC_FILE = "fixed.bin"
CONTROL = "mlx-community-4bit"
BASE = {"repo": PROJECT, "revision": REVISION}
SOURCE = dict(zip(("repo", "revision"), banks.REPOS["source"], strict=True))
HEX = re.compile("[0-9a-f]{64}")
METHOD = re.compile(
    r"(?:h(?:0|64|128|256|512|1024|2048)x(?:0|64|128|256|512)-)?(?:coupled|feedback|refit)-(?:fixed|pooled|routed)|mlx-affine"
)


def row_size(bits):
    if type(bits) is not int or bits not in (2, 3, 4, 6, 8, 16):
        raise ValueError("Invalid lookup precision")
    return 256 if bits == 16 else bits * 16 + 8


def lookup_filename(i):
    if type(i) is not int or not 0 <= i < 16:
        raise ValueError("Invalid head")
    return f"head-{i:02d}.rows"


def bank_filename(i):
    if type(i) is not int or not 0 <= i < 40:
        raise ValueError("Invalid bank")
    return f"v2-bank-{i:02d}.bin"


def shape_for(item, i):
    if item is None:
        return banks.descriptor(
            i, "444", CONTROL, list(range(256)), banks.fingerprint(BASE)
        )
    if (
        not isinstance(item, dict)
        or set(item) != {"code", "layer", "method", "recipe", "sha256"}
        or type(item["layer"]) is not int
        or item["layer"] != i
        or not isinstance(item["method"], str)
        or not METHOD.fullmatch(item["method"])
        or not isinstance(item["sha256"], str)
        or not HEX.fullmatch(item["sha256"])
    ):
        raise ValueError("Invalid source expert specification")
    return banks.descriptor(
        i, item["code"], item["method"], list(range(256)), item["recipe"]
    )


def geometry(folder, recipe):
    """Recreate the physical text-only model and reject aliases or missing components."""
    support(folder)
    cfg = read_json(folder / "config.json")
    layout = check_geometry(cfg)
    src = {
        k: Field.from_header(v)
        for k, v in read_json(folder / "inventory.json")["tensors"].items()
    }
    if (
        not isinstance(recipe, dict)
        or set(recipe) != {"banks", "static", "lookup", "mask"}
        or recipe["mask"] != basis.ID
    ):
        raise ValueError("Unexpected bundle fields or rotation")
    lex = recipe["lookup"]
    if (
        not isinstance(lex, dict)
        or set(lex) != {"bits", "from"}
        or lex["from"] not in ("control", "source")
        or (lex["from"] == "control" and lex["bits"] != 4)
    ):
        raise ValueError("Unsupported original table")
    width = row_size(lex["bits"])
    sizes = {lookup_filename(h): n * width for h, n in enumerate(layout.sizes)}
    if not isinstance(recipe["banks"], list) or len(recipe["banks"]) != 40:
        raise ValueError("Exactly 40 indexed expert layers are required")
    transforms = []
    codes = []
    fields = {}
    for i, r in enumerate(recipe["banks"]):
        desc = shape_for(r, i)
        transforms.append(basis.descriptor_plan(desc))
        codes.append(desc["code"])
        group = banks.fields_for(desc)
        name = bank_filename(i)
        if {f.file for f in group.values()} != {name} or not set(group) <= set(src):
            raise ValueError("Missing expert tensor")
        sizes[name] = desc["size"]
        fields.update(group)
    static = recipe["static"]
    if not isinstance(static, dict) or set(static) - set(fixed.FAMILIES):
        raise ValueError("Unknown static families")
    ordinary = {
        k: f
        for k, f in src.items()
        if ".switch_mlp." not in k and ".ngram_embedding." not in k
    }
    if sum(f.size for f in ordinary.values()) != STATIC:
        raise ValueError("Unmatched four-bit backbone")
    precision = {}
    extra = 0
    for family, item in sorted(static.items()):
        if not isinstance(item, dict) or set(item) != {"recipe", "bits"}:
            raise ValueError("Invalid static recipe")
        d = fixed.descriptor(src, family, item["bits"], item["recipe"])
        extra += d["sz"] - d["replaces"]
        for name, t in d["tensors"].items():
            if name not in ordinary:
                raise ValueError("Missing static field")
            ordinary[name] = Field(STATIC_FILE, 0, t["dtype"], tuple(t["shape"]))
            if name.endswith(".weight") and family != "router":
                precision[name] = d["bits"]
                if d["bits"] == 16:
                    for p in ("scales", "biases"):
                        del ordinary[name[:-6] + p]
    offset = 0
    for k, f in sorted(ordinary.items()):
        if not 0 < f.size <= 512 << 20 or k in fields:
            raise ValueError("Invalid static block")
        fields[k] = replace(f, file=STATIC_FILE, offset=offset)
        offset += f.size
    if offset != STATIC + extra:
        raise ValueError("Inconsistent backbone size")
    sizes[STATIC_FILE] = offset
    return cfg, layout, fields, sizes, tuple(codes), tuple(transforms), precision


def validate_manifest(record, sizes):
    if (
        not isinstance(record, dict)
        or set(record)
        != {"format", "reference", "original", "recipe", "files", "payload", "sha256"}
        or record["format"] != FORMAT
        or record["reference"] != BASE
        or record["original"] != SOURCE
        or not isinstance(record["files"], dict)
        or set(sizes) != set(record["files"])
        or type(record["payload"]) is not int
        or record["payload"] != sum(sizes.values())
        or record["sha256"]
        != banks.fingerprint({k: v for k, v in record.items() if k != "sha256"})
    ):
        raise ValueError("Different bundle, manifest or payload")
    for name, n in sizes.items():
        f = record["files"][name]
        if (
            not isinstance(f, dict)
            or set(f) != {"bytes", "sha256"}
            or type(f["bytes"]) is not int
            or f["bytes"] != n
            or not isinstance(f["sha256"], str)
            or not HEX.fullmatch(f["sha256"])
        ):
            raise ValueError("Invalid file description")
    for i, spec in enumerate(record["recipe"]["banks"]):
        if (
            spec is not None
            and spec["sha256"] != record["files"][bank_filename(i)]["sha256"]
        ):
            raise ValueError("Changed source bank")


def manifest(recipe, sizes, checksums):
    if set(checksums) != set(sizes):
        raise ValueError("Missing component checksum")
    r = {
        "format": FORMAT,
        "reference": BASE,
        "original": SOURCE,
        "recipe": recipe,
        "files": {
            name: {"bytes": n, "sha256": checksums[name]} for name, n in sizes.items()
        },
        "payload": sum(sizes.values()),
    }
    r["sha256"] = banks.fingerprint(r)
    validate_manifest(r, sizes)
    return r


def inspect_bundle(folder):
    p = Path(folder)
    if p.is_symlink() or not p.is_dir():
        raise ValueError("Missing bundle directory")
    record = banks.read(p / INDEX)
    if (
        not isinstance(record, dict)
        or record.get("format") != FORMAT
        or "recipe" not in record
    ):
        raise ValueError("Unexpected text bundle")
    info = geometry(p, record["recipe"])
    validate_manifest(record, info[3])
    return record, info


def file_hash(fd, size):
    """Read the exact file without retaining an extra cached copy after validation."""
    if os.fstat(fd).st_size != size:
        raise ValueError("Wrong file length")
    if hasattr(fcntl, "F_NOCACHE"):
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    try:
        digest = hashlib.sha256()
        step = 4 << 20
        with mmap.mmap(-1, step) as buf, memoryview(buf) as view:
            for offset in range(0, size, step):
                n = min(step, size - offset)
                read_exact(fd, view[:n], offset)
                digest.update(view[:n])
        if os.fstat(fd).st_size != size:
            raise ValueError("File changed during validation")
        return digest.hexdigest()
    finally:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 0)


class Table:
    """Interleaved lookup with one row per cold head and a bounded cache shared across heads."""

    def __init__(self, layout, read, bits, pool, *, capacity=4096):
        if (
            len(layout.sizes) != 16
            or type(capacity) is not int
            or not 0 <= capacity <= 65536
        ):
            raise ValueError("Invalid lexical cache")
        self.layout = layout
        self.bits = bits
        self.width = row_size(bits)
        if bits == 4:
            from nanoquant_mlx.qwen4_rows import packed_spans

            self.banks = packed_spans(layout)
        self.read = read
        self.pool = pool
        self.capacity = capacity
        self.chunk = 128
        self.cache = OrderedDict()
        self.hits = self.misses = self.requested = self.calls = 0

    def fetch(self, head, indices):
        name = lookup_filename(head)
        w = self.width
        output = []
        for i in sorted(indices):
            raw = self.read(name, i * w, w)
            if len(raw) != w:
                raise OSError("Short packed lookup row")
            output.append(((head, i), raw))
        return output

    def gather(self, ids, history=()):
        if len(ids) > self.chunk:
            raise ValueError("Invalid number of lexical positions")
        matrix, state = self.layout.indices(ids, history)
        keys = [(h, int(k)) for group in matrix for h, k in enumerate(group)]
        missing = [set() for _ in range(16)]
        values = {}
        for key in keys:
            if key in self.cache:
                values[key] = self.cache[key]
            else:
                missing[key[0]].add(key[1])
        jobs = [(h, r) for h, r in enumerate(missing) if r]
        if self.pool is not None and len(jobs) > 1:
            tasks = [self.pool.submit(self.fetch, h, slots) for h, slots in jobs]
            try:
                for future in tasks:
                    values.update(future.result())
            finally:
                for future in tasks:
                    if not future.done():
                        future.exception()
        else:
            for h, slots in jobs:
                values.update(self.fetch(h, slots))
        n = sum(len(v) for v in missing)
        self.requested += n * self.width
        self.calls += n
        self.misses += n
        self.hits += len(keys) - n
        if self.capacity:
            for k in keys:
                self.cache[k] = values[k]
                self.cache.move_to_end(k)
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
        a = b"".join(values[k] for k in keys)
        return np.frombuffer(a, dtype="u1").reshape(len(ids), 16, self.width), state

    def embed(self, ids, history=()):
        import mlx.core as mx

        raw, state = self.gather(ids, history)
        if not len(ids):
            return mx.zeros((1, 0, 2048), dtype=mx.bfloat16), state
        a = mx.array(raw.reshape(-1, self.width))
        if self.bits == 16:
            values = mx.view(a, mx.bfloat16)
        else:
            end = self.width - 8
            data = mx.view(a[:, :end], mx.uint32)
            scales = mx.view(a[:, end : end + 4], mx.bfloat16)
            offsets = mx.view(a[:, end + 4 :], mx.bfloat16)
            values = mx.dequantize(data, scales, offsets, group_size=64, bits=self.bits)
        return values.reshape(1, len(ids), 2048), state


class Bundle(Store):
    """Ready-to-run text checkpoint with no dependency on either upstream model folder."""

    def __init__(
        self, folder, *, workers=3, verify=False, lexical_entries=4096, bulk=True
    ):
        if (
            type(workers) is not int
            or not 1 <= workers <= 8
            or type(verify) is not bool
        ):
            raise ValueError("Invalid bundle arguments")
        self.folder = Path(folder)
        self.pin, info = inspect_bundle(self.folder)
        (
            self.config,
            self.layout,
            self.fields,
            self.sizes,
            self.plan,
            self.transforms,
            self.static_precision,
        ) = info
        self.static_extra = self.sizes[STATIC_FILE] - STATIC
        self.stack = ExitStack()
        self.files = {}
        self.stamps = {}
        self.stats = Counter()
        self.bank_files = {}
        self.scan_once = bool(bulk and hasattr(fcntl, "F_NOCACHE"))
        self.workers = workers
        try:
            for name, n in self.sizes.items():
                path = self.folder / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError("Missing or linked bundle component")
                before = banks.file_stamp(path.stat())
                handle = self.stack.enter_context(path.open("rb", buffering=0))
                fd = handle.fileno()
                if (
                    banks.file_stamp(os.fstat(fd)) != before
                    or os.fstat(fd).st_size != n
                ):
                    raise ValueError("Stale bundle component")
                if verify and file_hash(fd, n) != self.pin["files"][name]["sha256"]:
                    raise ValueError(f"Checksum mismatch for {name}")
                if before != banks.file_stamp(os.fstat(fd)):
                    raise ValueError("Bundle changed during validation")
                self.files[name] = fd
                self.stamps[name] = before
                if name.startswith("v2-bank-"):
                    self.bank_files[name] = (handle, before)
            self.pool = self.stack.enter_context(
                ThreadPoolExecutor(max_workers=workers)
            )
            bits = self.pin["recipe"]["lookup"]["bits"]
            self.lexical = Table(
                self.layout,
                self.read,
                bits,
                self.pool if workers > 1 else None,
                capacity=lexical_entries,
            )
        except BaseException:
            self.stack.close()
            self.files.clear()
            raise

    def fd(self, name):
        if name not in self.files:
            raise ValueError("Closed or unknown component")
        fd = self.files[name]
        if banks.file_stamp(os.fstat(fd)) != self.stamps[name]:
            raise ValueError("Active checkpoint changed on disk")
        return fd

    def tensor(self, key):
        f = self.fields[key]
        if f.file != STATIC_FILE or f.size > 512 << 20:
            raise ValueError("Invalid static tensor")
        if f.size <= 320 << 20:
            return super().tensor(key)
        data = anonymous(f.shape, DTYPES[f.dtype])
        if self.scan_once:
            from nanoquant_mlx.qwen4_stream import tensor_once

            self.stats["static_padding"] += tensor_once(self.fd(f.file), data, f.offset)
        else:
            read_exact(self.fd(f.file), data, f.offset)
        self.stats["static_bytes"] += f.size
        return data, f.dtype

    def expert_fields(self, layer):
        bank_filename(layer)
        prefix = f"model.layers.{layer}.mlp.switch_mlp."
        return tuple(
            self.fields[prefix + op + "." + part] for op in OPS for part in PARTS
        )

    def read_fields(self, fields, buffers, pairs):
        if not pairs:
            return
        name = fields[0].file
        if (
            name not in self.bank_files
            or len(fields) != 9
            or len(buffers) != 9
            or any(f.file != name for f in fields)
        ):
            raise ValueError("Invalid bank fields")
        fd = self.fd(name)
        if self.scan_once and len(pairs) >= 32:
            from nanoquant_mlx.qwen4_stream import canonical

            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            try:
                if canonical(self, fields, buffers, pairs):
                    return
                scatter_experts(fd, fields, buffers, pairs, self.pool, self.workers)
            finally:
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 0)
        else:
            scatter_experts(fd, fields, buffers, pairs, self.pool, self.workers)
        self.stats["expert_bytes"] += len(pairs) * sum(f.width for f in fields)
        self.stats["calls"] += len(pairs)
