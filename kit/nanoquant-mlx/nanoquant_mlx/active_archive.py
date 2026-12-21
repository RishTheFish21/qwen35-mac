"""A standalone, local Qwen4 mixed archive. Each expert is one contiguous row."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np

from .active_glu import ScoredSlots, scatter_read
from .active_mix import bank_bytes, payload
from .qwen4_store import (
    OPS,
    PARTS,
    PROJECT,
    REVISION,
    Field,
    Store,
    check_geometry,
    read_json,
)

FORMAT = "nanoquant-qwen4-text-v1"
SUPPORT = {
    "config.json": "6c98d643d765f5629cde25220040d47a4deced089c567901e10e6a0b3f575f45",
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    "inventory.json": "d1f0664be5c2bb19c51ffd5cca040908db22dc74b440873233e424c19d540c9b",
}


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def support(folder):
    for name, sha in SUPPORT.items():
        path = folder / name
        if path.is_symlink() or path.stat().st_size > (24 << 20) or digest(path) != sha:
            raise ValueError(f"Different Qwen4 metadata in {name}")


def lexical_name(head):
    return f"lexical-{head:02d}.nq"


def fields_for(folder, keys):
    """Regenerate offsets and strides from the pinned control inventory."""
    config = read_json(folder / "config.json")
    layout = check_geometry(config)
    if len(keys) != 40 or any(k not in ("444", "334") for k in keys):
        raise ValueError("Unsupported packed layout")
    fields = {}
    sizes = {}
    offset = 0
    raw = read_json(folder / "inventory.json")["tensors"]
    for key in sorted(raw):
        if ".switch_mlp." not in key and ".ngram_embedding." not in key:
            field = replace(
                Field.from_header(raw[key]), file="static.nq", offset=offset
            )
            offset += field.size
            fields[key] = field
    sizes["static.nq"] = offset
    for i, key in enumerate(keys):
        pos = 0
        path = f"experts-{i:02d}.nq"
        for op, bit in zip(OPS, key, strict=True):
            for part in PARTS:
                name = f"model.layers.{i}.mlp.switch_mlp.{op}.{part}"
                desc = Field.from_header(raw[name])
                shape = desc.shape
                if part == "weight":
                    shape = (*shape[:-1], shape[-1] * int(bit) // 4)
                fields[name] = field = Field(path, pos, desc.dtype, shape)
                pos += field.width
        sizes[path] = pos * 256
        if sizes[path] != bank_bytes(key):
            raise ValueError("Wrong expert stride")
    for i, count in enumerate(layout.sizes):
        name = f"model.layers.1.ple.ple_embedding.ngram_embedding.{i}.packed"
        fields[name] = field = Field(lexical_name(i), 0, "U32", (count, 10))
        sizes[field.file] = field.size
    if sum(sizes.values()) != payload(keys, 2)["payload"]:
        raise ValueError("Wrong archive size")
    return config, layout, fields, sizes


def decode_lexical(raw):
    import mlx.core as mx

    table = mx.array(np.frombuffer(raw, dtype=np.uint8).reshape(-1, 40))
    codes = mx.view(table[:, :32], mx.uint32)
    scale = mx.view(table[:, 32:36], mx.float16)
    bias = mx.view(table[:, 36:40], mx.float16)
    return mx.dequantize(codes, scale, bias, group_size=64, bits=2).astype(mx.bfloat16)


class CompactLexical:
    """One 40-byte read per missed head, with a bounded hot cache."""

    def __init__(self, layout, read, capacity=4096):
        self.layout = layout
        self.read = read
        self.cache = OrderedDict()
        self.capacity = capacity
        self.hits = self.misses = self.requested = 0

    def embed(self, ids, history=()):
        import mlx.core as mx

        if not 0 <= len(ids) <= 128:
            raise ValueError("Lexical chunks must be at most 128 tokens")
        matrix, state = self.layout.indices(ids, history)
        if not len(ids):
            return mx.zeros((1, 0, 2048), dtype=mx.bfloat16), state
        raw = bytearray()
        for token in matrix:
            for head, i in enumerate(token):
                key = (head, int(i))
                row = self.cache.get(key)
                if row is not None:
                    self.hits += 1
                    self.cache.move_to_end(key)
                else:
                    row = self.read(lexical_name(head), key[1] * 40, 40)
                    if len(row) != 40:
                        raise OSError("Short packed lexical row")
                    self.misses += 1
                    self.requested += 40
                    if self.capacity:
                        if len(self.cache) >= self.capacity:
                            self.cache.popitem(last=False)
                        self.cache[key] = row
                raw.extend(row)
        return decode_lexical(raw).reshape(1, len(ids), 2048), state


def scatter_experts(fd, fields, buffers, pairs, pool=None, workers=1):
    """Many adjacent tensor reads become one vectored call per selected expert."""
    if not pairs:
        return
    stride = sum(f.width for f in fields)

    def group(rows):
        for src, dst in rows:
            scatter_read(fd, src * stride, [b[dst] for b in buffers])

    order = sorted(pairs)
    if len(order) == 1 or workers <= 1:
        group(order)
    else:
        tasks = [
            pool.submit(group, order[i::workers])
            for i in range(min(workers, len(order)))
        ]
        try:
            for task in tasks:
                task.result()
        finally:
            for task in tasks:
                if not task.done():
                    task.exception()


class Archive(Store):
    """Load only authenticated configuration and size-checked local files."""

    def __init__(self, folder, *, workers=3, verify=False):
        self.folder = Path(folder)
        if not 1 <= workers <= 8:
            raise ValueError("Unsupported worker count")
        support(self.folder)
        file = self.folder / "packed.json"
        if file.is_symlink() or file.stat().st_size > 65536:
            raise ValueError("Invalid archive manifest")
        self.pin = read_json(file)
        if (
            self.pin["format"] != FORMAT
            or self.pin["revision"] != REVISION
            or self.pin["repo"] != PROJECT
            or self.pin["lexical_bits"] != 2
        ):
            raise ValueError("Unexpected Qwen4 archive")
        self.plan = self.pin["plan"]
        self.config, self.layout, self.fields, sizes = fields_for(
            self.folder, self.plan
        )
        if set(sizes) != set(self.pin["files"]):
            raise ValueError("Unexpected packed file set")
        for name, size in sizes.items():
            meta = self.pin["files"][name]
            path = self.folder / name
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != size
                or meta["size"] != size
                or not re.fullmatch("[0-9a-f]{64}", meta["sha256"])
                or verify
                and digest(path) != meta["sha256"]
            ):
                raise ValueError(f"Wrong packed file or checksum for {name}")
        self.files = {}
        self.stats = Counter()
        self.workers = workers
        self.stack = ExitStack()
        self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        self.lexical = CompactLexical(self.layout, self.read)

    def fd(self, name):
        if name not in self.pin["files"]:
            raise ValueError("Invalid archive file")
        if name not in self.files:
            path = self.folder / name
            if (
                path.is_symlink()
                or path.stat().st_size != self.pin["files"][name]["size"]
            ):
                raise ValueError("Packed file changed")
            self.files[name] = self.stack.enter_context(
                path.open("rb", buffering=0)
            ).fileno()
        return self.files[name]

    def expert_fields(self, layer):
        return tuple(
            self.fields[f"model.layers.{layer}.mlp.switch_mlp.{op}.{part}"]
            for op in OPS
            for part in PARTS
        )

    def read_fields(self, fields, buffers, pairs):
        scatter_experts(
            self.fd(fields[0].file), fields, buffers, pairs, self.pool, self.workers
        )
        self.stats["expert_bytes"] += len(pairs) * sum(f.width for f in fields)
        self.stats["calls"] += len(pairs)


class ArchiveSlots(ScoredSlots):
    def __init__(self, store, i, capacity):
        super().__init__(store, i, capacity)
        self.bits = tuple(map(int, store.plan[i]))
