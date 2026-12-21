"""Overlap demand reads with exact, frequency-ordered prompt products.

One complete prompt window per call. All scratch banks are disjoint and
immutable from the time of submission through the final GPU barrier.
"""

from __future__ import annotations

from copy import copy
from time import perf_counter

import numpy as np

from . import active_prompt_span as spans

# Boundaries in fractions of the missing experts, after ranking by route count.
CUTS = {"two": (8,), "three": (4, 20)}
DENOM = 64


def layout(ids, resident, mode):
    """Return groups of expert IDs and invertible maps between call layouts."""
    r = np.asarray(ids)
    if (
        mode not in CUTS
        or r.ndim != 3
        or r.shape[0] != 1
        or r.shape[-1] != 8
        or not 2 <= r.shape[1] <= spans.MAX_WORK
        or r.dtype.kind not in "iu"
        or r.min() < 0
        or r.max() >= 256
    ):
        raise ValueError("Invalid prompt routes")
    flat = r.ravel().astype(np.int32, copy=False)
    counts = np.bincount(flat, minlength=256)
    active = np.flatnonzero(counts).tolist()
    present = [k for k in active if k in resident]
    missing = sorted(
        (k for k in active if k not in resident), key=lambda k: -int(counts[k])
    )
    ends = [(len(missing) * x + DENOM - 1) // DENOM for x in CUTS[mode]] + [
        len(missing)
    ]
    groups = []
    start = 0
    for end in ends:
        group = sorted(present + missing[start:end])
        if group:
            groups.append(group)
        present, start = [], end
    keys = [k for part in groups for k in part]
    # A single stable counting order within experts. Global remap is a permutation.
    if sorted(keys) != active:
        raise ArithmeticError("Demand partition error")
    lookup = np.full(256, -1, dtype=np.int32)
    lookup[keys] = np.arange(len(keys), dtype=np.int32)
    destinations = lookup[flat]
    order = np.argsort(destinations, kind="stable").astype(np.int32)
    undo = np.empty_like(order)
    undo[order] = np.arange(order.size, dtype=np.int32)
    batches = []
    cursor = base = 0
    for group in groups:
        stop = cursor + int(counts[group].sum())
        calls = order[cursor:stop]
        local = destinations[calls] - base
        if local.min() < 0 or local.max() >= len(group):
            raise ArithmeticError("Invalid expert remap")
        batches.append((group, calls // 8, local))
        base += len(group)
        cursor = stop
    if cursor != len(flat):
        raise ArithmeticError("Lost prompt positions")
    return batches, undo


def issue(slots, ids, mode, submit, finish):
    """The persistent cache changes only after all products and the final barrier."""
    if not spans.supported(slots):
        raise ValueError("Unsupported cache")
    batches, undo = layout(ids, slots.order, mode)
    shadow = copy(slots)
    shadow.data = []
    shadow.store = spans.Recorder()
    shadow.order = slots.order.copy()
    shadow.scores = slots.scores.copy()
    shadow.allocate = lambda n: []
    shadow.take(ids)
    ready = {}
    chunks = []
    loaded = 0
    times = []
    start = perf_counter()
    for keys, rows, local in batches:
        before = perf_counter()
        bank = slots.allocate(len(keys))
        pairs = []
        for i, k in enumerate(keys):
            if k in slots.order:
                for dst, src in zip(bank, slots.data, strict=True):
                    dst[i] = src[slots.order[k]]
            else:
                pairs.append((k, i))
        if pairs:
            slots.store.read_fields(slots.fields, bank, pairs)
        loaded += len(pairs)
        for a in bank:
            a.setflags(write=False)
        for i, k in enumerate(keys):
            ready[k] = (bank, i)
        read_s = perf_counter() - before
        chunks.append(submit(bank, rows, local))
        times.append(
            {
                "experts": len(keys),
                "misses": len(pairs),
                "calls": len(rows),
                "read_s": read_s,
            }
        )
    if loaded != shadow.store.misses:
        raise ArithmeticError("Different cache misses")
    value = finish(chunks, undo)
    wait = perf_counter() - start
    updates = [
        (k, slot) for k, slot in shadow.order.items() if slots.order.get(k) != slot
    ]
    if any(k not in ready for k, _ in updates):
        raise ArithmeticError("Saving an unused expert")
    try:
        for k, slot in updates:
            bank, i = ready[k]
            for dst, src in zip(slots.data, bank, strict=True):
                dst[slot] = src[i]
        slots.order = shadow.order
        slots.scores[:] = shadow.scores
    except BaseException:
        slots.order.clear()
        raise
    for k in ("unique", "hits", "overflow"):
        slots.store.stats[k] += shadow.store.stats[k]
    return value, {
        "waves": times,
        "loaded": loaded,
        "row_bytes": slots.unit,
        "elapsed_s": wait,
    }


def layer(
    block,
    hidden,
    pieces,
    state,
    pos,
    long_context,
    trace,
    *,
    mode="three",
    records=None,
):
    import mlx.core as mx
    from mlx import nn

    from .qwen4_hadamard import device
    from .qwen4_model import inject

    if trace is not None:
        raise ValueError("No traced execution in this study")
    jobs = []
    for h, ids in zip(hidden, pieces, strict=True):
        jobs.append(block.prepare(h, ids, state, pos, long_context, None, direct=True))
        pos += len(ids)
    route = mx.concatenate([w[-1] for w in jobs], axis=1)
    x = mx.concatenate([w[1] for w in jobs], axis=1)
    p = mx.concatenate([w[3] for w in jobs], axis=1)
    rx = device(x, block.rotation[0]).reshape(-1, x.shape[-1])
    mx.async_eval(route, rx, p, [w[4] for w in jobs])
    ids = np.asarray(route)

    def submit(bank, rows, local):
        operands = block.weights(bank)
        indices = mx.array(local)

        def project(i, values):
            return mx.gather_qmm(
                values,
                *operands[i],
                rhs_indices=indices,
                transpose=True,
                group_size=64,
                bits=block.slots.bits[i],
                sorted_indices=False,
            )

        batch = rx[mx.array(rows)][:, None, :]
        mid = nn.silu(project(0, batch)) * project(1, batch)
        out = project(2, device(mid, block.rotation[1]))
        mx.async_eval(out)
        return out

    def finish(parts, undo):
        # Restore every original (token, top-k place) before the weighted sum.
        calls = mx.concatenate(parts, axis=0)[mx.array(undo)].reshape(*ids.shape, -1)
        v = mx.sum(calls * p[..., None], axis=-2).astype(x.dtype)
        results = []
        cursor = 0
        for h, _, gain, _, base, selected in jobs:
            end = cursor + selected.shape[1]
            results.append(inject(h, v[:, cursor:end] + base, gain))
            cursor = end
        mx.eval(results, state.arrays())
        return results

    out, entry = issue(block.slots, ids, mode, submit, finish)
    hidden[:] = out
    if records is not None:
        records.append(entry)


def eligible(length, chunk, trace, hidden):
    """The measured path covers a single, bounded window, without instrumentation."""
    return trace is None and not hidden and chunk == 96 and 256 <= length <= 960
