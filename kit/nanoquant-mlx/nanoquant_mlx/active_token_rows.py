"""Bounded, lossless input embeddings for Qwen v2 on disk.

Only the input table can use this path. The untied output head still needs
every row to score the vocabulary. The bytes for every selected code,
scale and bias match what the ordinary GPU gather would have selected.
"""

from __future__ import annotations

import itertools
import os
from collections import OrderedDict

import numpy as np

from nanoquant_mlx.active_bundle import STATIC_FILE
from nanoquant_mlx.qwen4_store import DTYPES, PARTS

PREFIX = "model.embed_tokens."
CAPACITY = 2048
MAX_ROWS = 128
WIDTH = 2048
OVERHEAD = 4 << 20


def geometry(fields, precision, vocab):
    bits = precision.get(PREFIX + "weight", 4)
    if (
        type(bits) is not int
        or bits not in (4, 5, 6, 8, 16)
        or type(vocab) is not int
        or not 0 < vocab <= 2**31
    ):
        raise ValueError("Wrong embedding format or vocabulary")
    expected = (
        (("BF16", WIDTH),)
        if bits == 16
        else (("U32", WIDTH * bits // 32), ("BF16", 32), ("BF16", 32))
    )
    names = tuple(PREFIX + k for k in PARTS[: len(expected)])
    if {k for k in fields if k.startswith(PREFIX)} != set(names):
        raise ValueError("Unexpected embedding fields")
    selected = tuple(fields[k] for k in names)
    if any(
        f.file != STATIC_FILE
        or f.offset < 0
        or f.dtype != dtype
        or f.shape != (vocab, n)
        for f, (dtype, n) in zip(selected, expected, strict=True)
    ):
        raise ValueError("Unexpected embedding dimensions")
    ordered = sorted((f.offset, f.offset + f.size) for f in selected)
    if any(a[1] > b[0] for a, b in itertools.pairwise(ordered)):
        raise ValueError("Overlapping embedding spans")
    return bits, selected


def price(fields, precision, vocab):
    _, table = geometry(fields, precision, vocab)
    row = sum(f.width for f in table)
    return {
        "full": vocab * row,
        "unit": row,
        "cache": CAPACITY * row,
        "overhead": OVERHEAD,
    }


def blocks(fd, field, indices):
    """Read unique sorted IDs in contiguous runs, leaving duplicate handling to the caller."""
    rows = {}
    p = 0
    while p < len(indices):
        start = indices[p]
        end = p + 1
        while end < len(indices) and indices[end] == start + end - p:
            end += 1
        width = field.width
        raw = os.pread(fd, width * (end - p), field.offset + width * start)
        if len(raw) != (end - p) * width:
            raise OSError("Truncated embedding row")
        for i in range(p, end):
            j = (i - p) * width
            rows[indices[i]] = raw[j : j + width]
        p = end
    return rows


class TokenRows:
    def __init__(self, store):
        self.store = store
        self.vocab = store.layout.vocab
        self.bits, self.table = geometry(
            store.fields, store.static_precision, self.vocab
        )
        self.unit = sum(f.width for f in self.table)
        self.cache_capacity_bytes = CAPACITY * self.unit
        self.cache = OrderedDict()
        self.requested = self.misses = self.tokens = 0
        self.fd = store.fd(STATIC_FILE)
        if any(f.offset + f.size > os.fstat(self.fd).st_size for f in self.table):
            raise ValueError("Truncated embedding block")

    def fetch(self, ids):
        if not 1 <= len(ids) <= MAX_ROWS or any(
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < self.vocab
            for i in ids
        ):
            raise ValueError("Expected one legal prompt chunk")
        if self.store.fd(STATIC_FILE) != self.fd:
            raise ValueError("The embedding file was replaced")
        keys = list(map(int, ids))
        missing = sorted(set(keys) - self.cache.keys())
        new = {}
        if missing:
            if len(missing) < 4 or self.store.workers <= 1 or len(self.table) == 1:
                columns = [blocks(self.fd, f, missing) for f in self.table]
            else:
                tasks = []
                try:
                    for f in self.table:
                        tasks.append(
                            self.store.pool.submit(blocks, self.fd, f, missing)
                        )
                    columns = [t.result() for t in tasks]
                finally:
                    for t in tasks:
                        if not t.done():
                            t.exception()
            if self.store.fd(STATIC_FILE) != self.fd:
                raise ValueError("Changed embedding file")
            new = {k: tuple(t[k] for t in columns) for k in missing}
        # A hit at the end of a chunk can be evicted while processing its
        # beginning. Capture all values before updating recency in token order.
        values = [new[k] if k in new else self.cache[k] for k in keys]
        for k, row in zip(keys, values, strict=True):
            self.cache[k] = row
            self.cache.move_to_end(k)
            if len(self.cache) > CAPACITY:
                self.cache.popitem(last=False)
        self.requested += len(missing) * self.unit
        self.misses += len(missing)
        self.tokens += len(keys)
        return [
            np.frombuffer(
                b"".join(row[col] for row in values), dtype=DTYPES[f.dtype]
            ).reshape(1, len(keys), -1)
            for col, f in enumerate(self.table)
        ]

    def rows(self, ids):
        import mlx.core as mx

        pieces = [mx.array(a) for a in self.fetch(ids)]
        if self.bits == 16:
            return mx.view(pieces[0], mx.bfloat16)
        return mx.dequantize(
            pieces[0],
            mx.view(pieces[1], mx.bfloat16),
            mx.view(pieces[2], mx.bfloat16),
            group_size=64,
            bits=self.bits,
        )
