"""Stage two expert projections in one Metal matrix without rebuilding hot slots.

The disk layout is still the ordinary MLX control. Gate and up view alternate
halves of each row in the shared allocation. A vectored read spans consecutive
file offsets even when the target slot numbers are unrelated.
"""

from __future__ import annotations

import os

import numpy as np

from .qwen4_store import DTYPES, Slots, Store, anonymous


def scatter_read(fd, offset, rows):
    """Read adjacent source bytes directly into disjoint, writable array views."""
    views = [memoryview(row).cast("B") for row in rows]
    index = 0
    while index < len(views):
        # Darwin permits at least 16 iovecs. Keep system calls bounded.
        n = os.preadv(fd, views[index : index + 16], offset)
        if n <= 0:
            raise OSError("Truncated expert data during scattered read")
        offset += n
        while n:
            view = views[index]
            if n < len(view):
                views[index] = view[n:]
                break
            n -= len(view)
            index += 1


class FusedBank(list):
    """Nine ordinary row views backed by six packed contiguous allocations."""

    def __init__(self, fields, count):
        if len(fields) != 9 or any(
            (a.dtype, a.shape) != (b.dtype, b.shape)
            for a, b in zip(fields[:3], fields[3:6], strict=True)
        ):
            raise ValueError(
                "Fused gate and up matrices must have equal dimensions and precision"
            )
        self.arrays = []
        views = []
        for f in fields[:3]:
            h, width = f.shape[1:]
            self.arrays.append(anonymous((count, 2 * h, width), DTYPES[f.dtype]))
        for side in range(2):
            for array in self.arrays:
                half = array.shape[1] // 2
                views.append(array[:, side * half : (side + 1) * half])
        for f in fields[6:]:
            array = anonymous((count, *f.shape[1:]), DTYPES[f.dtype])
            self.arrays.append(array)
            views.append(array)
        super().__init__(views)
        if sum(a.nbytes for a in self.arrays) != count * sum(f.width for f in fields):
            raise ArithmeticError("Unexpected staging payload")


class FusedSlots(Slots):
    def allocate(self, n):
        return FusedBank(self.fields, n)


class ScatterStore(Store):
    def read_fields(self, fields, buffers, pairs):
        if not pairs:
            return
        order = sorted(pairs)
        runs = []
        for src, dst in order:
            if runs and src == runs[-1][0] + len(runs[-1][1]):
                runs[-1][1].append(dst)
            else:
                runs.append((src, [dst]))
        fds = [self.fd(f.file) for f in fields]

        def fill(j):
            f = fields[j]
            target, stride = buffers[j], f.width
            for first, slots in runs:
                scatter_read(
                    fds[j], f.offset + stride * first, (target[k] for k in slots)
                )

        if len(order) >= 4 and self.workers > 1:
            futures = [self.pool.submit(fill, j) for j in range(len(fields))]
            try:
                for future in futures:
                    future.result()
            finally:
                for future in futures:
                    if not future.done():
                        future.exception()
        else:
            for j in range(len(fields)):
                fill(j)
        self.stats["expert_bytes"] += len(order) * sum(f.width for f in fields)
        self.stats["calls"] += len(fields) * sum(
            (len(ids) + 15) // 16 for _, ids in runs
        )


def merged_views(bank, fields):
    from .qwen4_model import wrap

    return [
        wrap(value, field.dtype)
        for value, field in zip(bank.arrays, fields[:3] + fields[6:], strict=True)
    ]


def merged_glu(x, probabilities, indices, bank, bits):
    import mlx.core as mx
    from mlx import nn

    positions = mx.array(indices)
    gu = mx.gather_qmm(
        x[..., None, None, :],
        *bank[:3],
        rhs_indices=positions,
        transpose=True,
        group_size=64,
        bits=bits[0],
    )
    gate, up = mx.split(gu, 2, axis=-1)
    y = mx.gather_qmm(
        nn.silu(gate) * up,
        *bank[3:],
        rhs_indices=positions,
        transpose=True,
        group_size=64,
        bits=bits[-1],
    )
    return mx.sum(y.squeeze(-2) * probabilities[..., None], axis=-2).astype(x.dtype)


class DirectUpdate:
    """Cache every decoded request once, with explicit control of recency."""

    gain = 4
    decay = 31 / 32

    def take(self, routes):
        ids = np.asarray(routes)
        if ids.size != 8 or self.capacity < 8:
            return super().take(ids)
        sequence = ids.reshape(-1).tolist()
        active = set(sequence)
        if (
            ids.dtype.kind not in "iu"
            or len(active) != 8
            or min(active) < 0
            or max(active) >= self.count
        ):
            raise ValueError("Invalid top-eight request")
        miss = sorted(active.difference(self.order))
        self.scores *= self.decay
        self.scores[sequence] += self.gain
        self.store.stats["unique"] += 8
        self.store.stats["hits"] += 8 - len(miss)
        if miss:
            unused = self.capacity - len(self.order)
            slots = list(
                range(len(self.order), min(self.capacity, len(self.order) + len(miss)))
            )
            evict = []
            if unused < len(miss):
                evict = sorted(
                    (k for k in self.order if k not in active),
                    key=self.scores.__getitem__,
                )[: len(miss) - unused]
                slots.extend(self.order[k] for k in evict)
            pairs = list(zip(miss, slots, strict=True))
            try:
                self.store.read_fields(self.fields, self.data, pairs)
            except BaseException:
                self.order.clear()
                raise
            for k in evict:
                del self.order[k]
            self.order.update(pairs)
        return self.data, np.array(
            [self.order[k] for k in sequence], dtype=np.int32
        ).reshape(ids.shape)


class ScoredSlots(DirectUpdate, Slots):
    pass


class FusedScoredSlots(DirectUpdate, FusedSlots):
    pass


def direct_layout(path, *, expanded=False):
    import json

    from .qwen4_store import REVISION

    doc = json.loads(path.read_bytes())
    choice = doc["selected"]
    config = choice["expanded" if expanded else "plan"]
    rows = config["rows"]
    if (
        doc["revision"] != REVISION
        or choice["rule"] != {"gain": 4, "decay": 31 / 32}
        or len(rows) != 40
        or any(type(r) is not int or not 8 <= r <= 256 for r in rows)
        or sum(rows) != (82 if expanded else 66) * 40
        or sum(rows) * 1769472 != config["expert_bytes"]
    ):
        raise ValueError("Unexpected calibrated Qwen4 plan")
    return rows
