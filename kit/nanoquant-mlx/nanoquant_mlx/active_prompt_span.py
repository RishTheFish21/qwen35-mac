"""Reuse expert rows across causal prompt windows without changing cache admission.

At a fixed layer, later prompt chunks need prior recurrent and attention
state from that layer but never the next layer's outputs. Keep the earlier
layer's outputs for the whole group and a single scratch bank for the current
layer. Admission decisions still see exactly the old windows. Only the
physical source of an immutable row is allowed to change.
"""

from __future__ import annotations

from copy import copy

import numpy as np

from nanoquant_mlx.active_canonical import Canonical
from nanoquant_mlx.active_glu import ScoredSlots
from nanoquant_mlx.qwen4_store import Slots

MAX_SPAN = 8192
MAX_WORK = 1024


def partition(n, chunk, limit):
    """Group existing windows. Never create a different matrix multiply boundary."""
    if (
        any(type(x) is not int for x in (n, chunk, limit))
        or not 1 <= n <= 16384
        or not 1 <= chunk <= 128
        or not MAX_WORK <= limit <= MAX_SPAN
    ):
        raise ValueError("Unsupported prompt, original chunk size or prefill span")
    stride = chunk * (MAX_WORK // chunk)
    groups = []
    for begin in range(0, n, stride):
        end = min(begin + stride, n)
        if not groups or end - groups[-1][0][0] > limit:
            groups.append([])
        groups[-1].append((begin, end))
    return groups


def extra_bytes(length):
    # Retain the additional 8192-wide BF16 residuals. Charge twice their
    # footprint for staging plus a small reserve for identifiers and wrappers.
    if type(length) is not int or not MAX_WORK <= length <= MAX_SPAN:
        raise ValueError("Unsupported prompt workspace")
    return 2 * 8192 * 2 * length + 32 * (1 << 20)


class Recorder:
    """Execute real cache transitions using zero-sized buffers."""

    def __init__(self):
        self.stats = {"hits": 0, "unique": 0, "overflow": 0}
        self.misses = 0

    def read_fields(self, fields, buffers, pairs):
        if buffers:
            raise ValueError("The history simulator cannot store weights")
        self.misses += len(pairs)


def supported(slots):
    # Reject custom eviction, fused banks and non-identity fully resident banks.
    return (
        getattr(type(slots), "take", None) in (Slots.take, ScoredSlots.take)
        and "take" not in vars(slots)
        and slots.count == 256
        and len(slots.fields) == 9
        and len(slots.data) == (9 if slots.capacity else 0)
        and 0 <= slots.capacity < slots.count
    )


class Reuse:
    """A temporary identity-indexed bank populated only when routes are known."""

    def __init__(self, slots):
        if not supported(slots):
            raise ValueError("Unsupported cache policy")
        self.source = slots
        self.store = slots.store
        self.bits = slots.bits
        self.fields = slots.fields
        self.unit = slots.unit
        self.data = slots.allocate(slots.count)
        self.ready = set()
        self.disc = 0
        self.copied = 0
        self.closed = False
        self.logical = copy(slots)
        self.logical.data = []
        self.logical.store = Recorder()
        self.logical.order = slots.order.copy()
        self.logical.scores = slots.scores.copy()
        self.logical.allocate = lambda n: []

    def take(self, routes):
        if self.closed:
            raise ValueError("Reuse outside the prompt group")
        try:
            return self._stage(routes)
        except BaseException:
            self.closed = True
            raise

    def _stage(self, routes):
        r = np.asarray(routes)
        if (
            r.ndim != 3
            or r.shape[0] != 1
            or r.shape[2] != 8
            or not 1 <= r.shape[1] <= MAX_WORK
        ):
            raise ValueError("Invalid routing window")
        # The existing policy checks IDs, updates the score vector and assigns
        # the exact slots that should survive this window.
        self.logical.take(r)
        active = set(map(int, np.unique(r)))
        new = active - self.ready
        misses = sorted(new - self.source.order.keys())
        if misses:
            self.store.read_fields(self.fields, self.data, [(k, k) for k in misses])
        for k in new.intersection(self.source.order):
            for a, b in zip(self.data, self.source.data, strict=True):
                a[k] = b[self.source.order[k]]
        self.ready.update(new)
        self.disc += len(misses)
        self.copied += len(new) - len(misses)
        self.store.stats["unique"] += len(active)
        self.store.stats["hits"] += len(active) - len(misses)
        return self.data, r.astype(np.int32, copy=False)

    def commit(self):
        if self.closed:
            raise ValueError("Prompt cache is already committed")
        self.closed = True
        if self.disc > self.logical.store.misses:
            raise ArithmeticError("A physical request had no logical source")
        # A surviving initial row that was never requested can only stay
        # where it was. Every other row must have been loaded on this visit.
        updates = [
            (k, i)
            for k, i in self.logical.order.items()
            if self.source.order.get(k) != i
        ]
        if any(k not in self.ready for k, i in updates):
            raise ArithmeticError("Missing surviving expert")
        try:
            for k, i in updates:
                for a, b in zip(self.source.data, self.data, strict=True):
                    a[i] = b[k]
            self.source.order = self.logical.order.copy()
            self.source.scores[:] = self.logical.scores
        except BaseException:
            self.source.order.clear()
            raise
        self.store.stats["overflow"] += self.logical.store.stats["overflow"]
        return {
            "loaded": self.disc,
            "virtual": self.logical.store.misses,
            "from_live": self.copied,
            "to_live": len(updates),
            "row_bytes": self.unit,
        }


def layer(block, state, groups, offset, long_context):
    import mlx.core as mx

    from nanoquant_mlx.qwen4_model import Block

    if isinstance(block.slots, Canonical):
        for indices, values in groups:
            block.span(values, indices, state, offset, long_context, None)
            offset += sum(map(len, indices))
        return None
    # The caller has verified an ordinary block with no custom prefill path.
    temporary = copy(block)
    temporary.live = None
    temporary.slots = Reuse(block.slots)
    for indices, values in groups:
        # Wait for all outputs before populating new rows. Re-wrap the updated
        # zero-copy buffer for the next window. No in-flight row is overwritten.
        Block.host_span(temporary, values, indices, state, offset, long_context, None)
        mx.eval(values, state.arrays())
        temporary.live = None
        offset += sum(map(len, indices))
    summary = temporary.slots.commit()
    block.calls = temporary.calls
    block.read_seconds = temporary.read_seconds
    return summary


def eligible(model):
    return all(
        "span" not in vars(block)
        and (isinstance(block.slots, Canonical) or supported(block.slots))
        for block in model.layers
    )


def prefill(net, ids, *, limit=4096, chunk=96, stats=None, trace=None, hidden=False):
    """Use original prefill for instrumentation, short inputs and unknown policies."""
    groups = partition(len(ids), chunk, limit)
    if (
        trace is not None
        or hidden
        or len(net.layers) != 40
        or not eligible(net)
        or all(len(g) == 1 for g in groups)
    ):
        # The production entry point delegates here. Fall back to the
        # bounded implementation directly so a short prompt cannot recurse.
        fallback = getattr(net, "_bounded_prefill", net.prefill)
        return fallback(ids, chunk=chunk, trace=trace, hidden=hidden)
    if (
        net.offset + len(ids) > net.context
        or min(ids) < 0
        or max(ids) >= net.store.layout.vocab
    ):
        raise ValueError("Invalid prompt or context")
    import mlx.core as mx

    from nanoquant_mlx.qwen4_model import mix

    try:
        for group in groups:
            scopes = []
            for a, b in group:
                indices = [ids[j : min(j + chunk, b)] for j in range(a, b, chunk)]
                scopes.append((indices, [net.embed(x) for x in indices]))
            mx.eval([values for _, values in scopes])
            for block, state in zip(net.layers, net.states, strict=True):
                info = layer(block, state, scopes, net.offset, net.context > 2048)
                if stats is not None and info is not None:
                    stats.append(dict(info, layer=block.i, start=net.offset))
            net.offset += group[-1][1] - group[0][0]
        reduced, _ = mix(net.final, "", scopes[-1][1][-1][:, -1:])
        out = net.lm.dot("", reduced)
        mx.eval(out)
        return out
    except BaseException:
        mx.synchronize()
        net.reset()
        raise
