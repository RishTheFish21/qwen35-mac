"""A resident bank may accept the router indices directly only for an identity layout."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np

from .qwen4_store import DTYPES, Slots


class Canonical(Slots):
    """Frozen all-row bank. Authority comes from the verified store and load order."""

    def __init__(self, store, layer, capacity):
        super().__init__(store, layer, capacity)
        if capacity != self.count or len(self.fields) != 9:
            raise ValueError("Direct indexing requires all projections and rows")
        if hasattr(store, "plan"):
            self.bits = tuple(map(int, store.plan[layer]))
        self.layer = layer
        self.fields = tuple(self.fields)
        self.data = tuple(self.data)
        self.order = MappingProxyType({i: i for i in range(self.count)})
        self._source = (store, layer, self.fields, self.bits)
        store.read_fields(self.fields, self.data, list(self.order.items()))
        for a in self.data:
            a.setflags(write=False)
        self._bank = self.data
        self._layout = self.order
        self._identity = tuple(
            self.descriptor(f, a) for f, a in zip(self.fields, self.data, strict=True)
        )
        self.validated()

    @staticmethod
    def descriptor(f, a):
        if (
            a.shape != tuple(f.shape)
            or a.dtype != np.dtype(DTYPES[f.dtype])
            or not a.flags.c_contiguous
            or a.flags.writeable
            or not a.flags.aligned
        ):
            raise ValueError("Incompatible resident storage")
        return (a.ctypes.data, a.strides, a.nbytes)

    def validated(self):
        if (
            not self.current()
            or tuple(self.store.expert_fields(self.layer)) != self.fields
        ):
            raise ValueError("Stale resident bank")
        if (
            tuple(
                self.descriptor(f, a)
                for f, a in zip(self.fields, self.data, strict=True)
            )
            != self._identity
        ):
            raise ValueError("Moved resident storage")
        return True

    def current(self):
        return (
            self.capacity == self.count == len(self._layout)
            and self.data is self._bank
            and self.order is self._layout
            and self.store is self._source[0]
            and self.layer == self._source[1]
            and self.fields is self._source[2]
            and self.bits == self._source[3]
        )

    @property
    def full(self):
        return self.current()

    def take(self, routes):
        """Synchronized reference used for tracing. No score updates or cache mutation."""
        self.validated()
        ids = np.asarray(routes)
        if (
            ids.size == 0
            or ids.dtype.kind not in "ui"
            or ids.min() < 0
            or ids.max() >= self.count
        ):
            raise ValueError("Out of bounds resident route")
        return self.data, ids.astype(np.int32, copy=False)


def fast_span(block, hidden, chunks, state, pos, long_context, trace=None):
    """Preserve token, top-k and reduction order. No CPU selection in the resident branch."""
    import mlx.core as mx

    from .qwen4_model import Block

    slots = block.slots
    if trace is not None or not isinstance(slots, Canonical):
        return Block.host_span(block, hidden, chunks, state, pos, long_context, trace)
    slots.validated()
    if len(hidden) != len(chunks) or not chunks:
        raise ValueError("Unexpected chunk list")
    bank = block.weights(slots.data)
    for i, (h, ids) in enumerate(zip(hidden, chunks, strict=True)):
        work = block.prepare(h, ids, state, pos, long_context, None, direct=True)
        hidden[i] = block.finish(work, bank, work[-1])
        pos += len(ids)
    mx.eval(hidden, state.arrays())
