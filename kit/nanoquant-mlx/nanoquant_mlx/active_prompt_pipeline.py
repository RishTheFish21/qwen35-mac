"""Explicitly overlap the next immutable expert bank with the current prompt layer.

The experiment trades one bounded scratch bank for overlap. It buys no cache
capacity. Speculative reads and genuinely used bytes are reported separately.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from . import active_prompt_span as spans
from .active_canonical import Canonical

MINIMUM = 1920


class Staged:
    """Read only from the frozen source cache. Never mutate it on the I/O thread."""

    def __init__(self, slots):
        start = perf_counter()
        frame = spans.Reuse(slots)
        self.frame = frame
        self.source_order = list(slots.order.items())
        self.source_scores = slots.scores.copy()
        if (
            any(k not in range(slots.count) for k in slots.order)
            or sorted(slots.order.values()) != list(range(len(slots.order)))
            or len(slots.order) > slots.capacity
        ):
            raise ValueError("Malformed cache")
        pairs = [(k, k) for k in range(slots.count) if k not in slots.order]
        if pairs:
            frame.store.read_fields(frame.fields, frame.data, pairs)
        for k, idx in self.source_order:
            for dst, src in zip(frame.data, slots.data, strict=True):
                dst[k] = src[idx]
        for a in frame.data:
            a.setflags(write=False)
        self.prepared = len(pairs)
        self.read_s = perf_counter() - start
        self.used = set()
        self.active = 0
        self.windows = 0
        self.terminal = False

    def observe(self, ids):
        if self.terminal:
            raise ValueError("Finished bank")
        try:
            a = np.asarray(ids)
            if (
                a.dtype.kind not in "iu"
                or a.ndim != 3
                or a.shape[0] != 1
                or a.shape[2] != 8
                or not 1 <= a.shape[1] <= spans.MAX_WORK
                or a.min() < 0
                or a.max() >= self.frame.source.count
            ):
                raise ValueError("Wrong expert IDs")
            self.frame.logical.take(a)
            group = set(map(int, np.unique(a)))
            self.used.update(group)
            self.active += len(group)
            self.windows += 1
        except BaseException:
            self.terminal = True
            raise

    def finish(self):
        if self.terminal or not self.windows:
            raise ValueError("Missing or repeated completed window")
        self.terminal = True
        f = self.frame
        if (
            list(f.source.order.items()) != self.source_order
            or not np.array_equal(f.source.scores, self.source_scores)
            or any(a.flags.writeable for a in f.data)
        ):
            raise ValueError("Cache mutated during the transfer")
        # Only consumed rows are eligible for admission. Charge every disk read,
        # including unused rows that must never become cache hits.
        f.ready = self.used.copy()
        f.disc = len(self.used - f.source.order.keys())
        f.copied = len(self.used) - f.disc
        if not 0 <= f.disc <= self.prepared or f.copied > len(f.source.order):
            raise ArithmeticError("Inconsistent expert accounting")
        record = f.commit()
        f.store.stats["hits"] += self.active - f.disc
        f.store.stats["unique"] += self.active
        return record | {
            "loaded": self.prepared,
            "unused": self.prepared - f.disc,
            "read_s": self.read_s,
            "windows": self.windows,
        }


def consume(t, block, state, scopes, pos, long_context):
    import mlx.core as mx

    if t.frame.source is not block.slots or t.terminal:
        raise ValueError("Mismatched staged bank")
    # A full identity-ordered bank can be addressed by device indices.
    # Reconstruct the ordinary eviction policy only after the GPU finishes
    # a window, so no route round trip is on that window's critical path.
    bank = block.weights(t.frame.data)
    for chunks, hidden in scopes:
        routes = []
        for j, (ids, h) in enumerate(zip(chunks, hidden, strict=True)):
            work = block.prepare(h, ids, state, pos, long_context, None, direct=True)
            routes.append(work[-1])
            hidden[j] = block.finish(work, bank, work[-1])
            pos += len(ids)
        mx.eval(hidden, state.arrays(), routes)
        t.observe(np.concatenate([np.asarray(r) for r in routes], axis=1))
    return t.finish()


def execute(layers, loader, forward, *, overlap=True):
    """At most one pending load and one bank in use. Always join on failure."""
    if not layers:
        raise ValueError("No layers")
    if not overlap:
        for i, layer in enumerate(layers):
            start = perf_counter()
            current = loader(layer)
            forward(i, current, perf_counter() - start)
            del current
        return
    with ThreadPoolExecutor(max_workers=1) as worker:
        task = worker.submit(loader, layers[0])
        for i in range(len(layers)):
            t = perf_counter()
            current = task.result()
            wait = perf_counter() - t
            if i + 1 < len(layers):
                task = worker.submit(loader, layers[i + 1])
            forward(i, current, wait)
            del current


def prefill(net, ids, *, chunk=96, limit=8192, overlap=True, stats=None, minimum=0):
    """One file per v2 layer. Skip speculation for short final groups."""
    import mlx.core as mx

    from nanoquant_mlx.active_bundle import Bundle, bank_filename
    from nanoquant_mlx.qwen4_model import mix

    groups = spans.partition(len(ids), chunk, limit)
    if (
        not isinstance(net.store, Bundle)
        or len(net.layers) != 40
        or len(net.states) != 40
        or not spans.eligible(net)
        or any(
            not (spans.supported(b.slots) or isinstance(b.slots, Canonical))
            or b.slots.store is not net.store
            or tuple(b.slots.fields) != net.store.expert_fields(i)
            or any(f.file != bank_filename(i) for f in b.slots.fields)
            or b.i != i
            for i, b in enumerate(net.layers)
        )
        or len({net.store.fd(bank_filename(i)) for i in range(40)}) != 40
        or net.offset + len(ids) > net.context
        or min(ids) < 0
        or max(ids) >= net.store.layout.vocab
    ):
        raise ValueError("Unsupported model, slot policy, prompt or context")
    try:
        for number, group in enumerate(groups):
            if number == len(groups) - 1 and group[-1][1] - group[0][0] < minimum:
                return spans.prefill(
                    net, ids[group[0][0] :], limit=limit, chunk=chunk, stats=stats
                )
            windows = []
            for a, b in group:
                chunks = [ids[j : min(j + chunk, b)] for j in range(a, b, chunk)]
                windows.append((chunks, [net.embed(x) for x in chunks]))
            mx.eval([hidden for _, hidden in windows])

            def forward(i, staged, wait, scopes=windows):
                if staged is None:
                    spans.layer(
                        net.layers[i],
                        net.states[i],
                        scopes,
                        net.offset,
                        net.context > 2048,
                    )
                    return
                start = perf_counter()
                row = consume(
                    staged,
                    net.layers[i],
                    net.states[i],
                    scopes,
                    net.offset,
                    net.context > 2048,
                )
                if stats is not None:
                    stats.append(
                        row
                        | {
                            "wait_s": wait,
                            "compute_s": perf_counter() - start,
                            "layer": i,
                            "start": net.offset,
                        }
                    )

            execute(
                net.layers,
                lambda block: (
                    None if isinstance(block.slots, Canonical) else Staged(block.slots)
                ),
                forward,
                overlap=overlap,
            )
            net.offset += group[-1][1] - group[0][0]
        reduced, _ = mix(net.final, "", windows[-1][1][-1][:, -1:])
        out = net.lm.dot("", reduced)
        mx.eval(out)
        return out
    except BaseException:
        mx.synchronize()
        net.reset()
        raise
