"""Read a known prompt's hashed n-gram rows once, in file order, across independent heads."""

from __future__ import annotations

import numpy as np
from nanoquant_mlx.qwen4_rows import LexicalRows

MAX_TOKENS = 20000
HEADS = 16


def plan(layout, sequences):
    if (
        not sequences
        or any(not 0 < len(seq) <= MAX_TOKENS for seq in sequences)
        or sum(map(len, sequences)) > MAX_TOKENS
    ):
        raise ValueError("Invalid number of prefill positions")
    all_rows = np.concatenate([layout.indices(seq)[0] for seq in sequences], axis=0)
    if all_rows.shape != (sum(map(len, sequences)), HEADS):
        raise ValueError("Unexpected lexical geometry")
    return [np.unique(all_rows[:, i]) for i in range(HEADS)]


def requests(keys, span, *, merge=8192, limit=131072):
    """Merge nearby reads while preserving exact byte offsets and bounded requests."""
    if (
        keys.ndim != 1
        or keys.dtype.kind not in "iu"
        or not len(keys)
        or keys.min() < 0
        or np.any(keys[1:] <= keys[:-1])
        or not 0 < span.width <= limit
        or not 0 <= merge <= limit
        or limit > 1 << 20
    ):
        raise ValueError("Invalid sorted row keys or merge setting")
    offsets = span.offset + keys.astype(np.int64) * span.width
    first = 0
    for j in range(1, len(keys)):
        if (
            offsets[j] - offsets[j - 1] - span.width > merge
            or offsets[j] - offsets[first] + span.width > limit
        ):
            yield (
                first,
                j,
                int(offsets[first]),
                int(offsets[j - 1] - offsets[first] + span.width),
            )
            first = j
    yield (
        first,
        len(keys),
        int(offsets[first]),
        int(offsets[-1] - offsets[first] + span.width),
    )


def fetch(keys, spans, read):
    data = np.empty((len(keys), 72), dtype=np.uint8)
    total = calls = cursor = 0
    if tuple(s.width for s in spans) not in ((64, 4, 4), (72,)):
        raise ValueError("Unexpected lookup format")
    for span in spans:
        w = span.width
        # Use a smaller gap for the wider data. The narrow metadata arrays are densely touched.
        for begin, end, offset, size in requests(
            keys, span, merge=4096 if w >= 64 else 8192
        ):
            buf = read(span.shard, offset, size)
            if len(buf) != size:
                raise OSError("Short lexical prefetch")
            table = np.frombuffer(buf, dtype=np.uint8).reshape(-1, w)
            if end == begin + 1:
                data[begin, cursor : cursor + w] = table[0]
            else:
                data[begin:end, cursor : cursor + w] = table[
                    keys[begin:end] - keys[begin]
                ]
            calls += 1
            total += size
        cursor += w
    return data, total, calls


class Materialized(LexicalRows):
    """This cache serves only the announced prefill. Unknown rows always raise."""

    def __init__(self, source, keys, arrays, requested=0):
        super().__init__(
            source.layout, source.banks, source.read, capacity=0, chunk=source.chunk
        )
        if len(keys) != HEADS or len(arrays) != HEADS:
            raise ValueError("Missing lexical heads")
        for h, (k, a) in enumerate(zip(keys, arrays, strict=True)):
            if (
                k.ndim != 1
                or k.dtype.kind not in "iu"
                or not 0 < len(k) <= MAX_TOKENS
                or k.min() < 0
                or k.max() >= source.layout.sizes[h]
                or np.any(k[1:] <= k[:-1])
                or a.dtype != np.uint8
                or a.shape != (len(k), 72)
            ):
                raise ValueError("Invalid cached head")
            k.setflags(write=False)
            a.setflags(write=False)
        self.keys = keys
        self.arrays = arrays
        self.requested = requested

    def gather(self, ids, history=()):
        if len(ids) > self.chunk:
            raise ValueError("Split lexical input at the configured chunk size")
        rows, state = self.layout.indices(ids, history)
        data = np.empty((len(ids), HEADS, 72), dtype=np.uint8)
        for h, (keys, bank) in enumerate(zip(self.keys, self.arrays, strict=True)):
            slot = np.searchsorted(keys, rows[:, h])
            if (slot >= len(keys)).any() or not np.array_equal(keys[slot], rows[:, h]):
                raise ValueError("Input outside prefetched prompt")
            data[:, h] = bank[slot]
        self.hits += rows.size
        return data, state


def prefetch(store, sequences):
    base = store.lexical
    keys = plan(base.layout, sequences)
    for name in sorted({s.shard for spans in base.banks for s in spans}):
        store.fd(name)
    tasks = [
        store.pool.submit(fetch, k, spans, base.read)
        for k, spans in zip(keys, base.banks, strict=True)
    ]
    try:
        data = [j.result() for j in tasks]
    finally:
        for j in tasks:
            if not j.done():
                j.exception()
    requested = sum(s for _, s, _ in data)
    stats = {
        "unique_rows": sum(map(len, keys)),
        "requested": requested,
        "read_calls": sum(n for _, _, n in data),
        "payload": sum(a.nbytes for a, _, _ in data),
    }
    return Materialized(base, keys, [a for a, _, _ in data], requested), stats
