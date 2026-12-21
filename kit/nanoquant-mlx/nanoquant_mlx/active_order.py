"""Group prompt routes by expert and restore their original order before weighting."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from mlx import nn

from .qwen4_hadamard import device
from .qwen4_model import inject, routed


def ordered(
    x, probabilities, positions, triples, bits, *, native=False, rotation=(0, 0)
):
    """Adjacent work items share an expert. Keep the original top-k reduction order."""
    k = positions.shape[-1]
    if positions.shape != probabilities.shape or x.shape[:-1] != positions.shape[:-1]:
        raise ValueError("Mismatched expert batch")
    if positions.size < 64:
        return routed(
            x, probabilities, mx.array(positions), triples, bits, rotation=rotation
        )
    ids = np.asarray(positions).ravel()
    order = np.argsort(ids, kind="stable").astype(np.int32)
    undo = np.empty_like(order)
    undo[order] = np.arange(len(order), dtype=np.int32)
    banks = mx.array(ids[order])
    input_rows = mx.array(order // k)
    x = device(x, rotation[0])
    batch = x.reshape(-1, x.shape[-1])[input_rows][:, None, :]

    def project(i, inputs):
        return mx.gather_qmm(
            inputs,
            *triples[i],
            rhs_indices=banks,
            transpose=True,
            group_size=64,
            bits=bits[i],
            sorted_indices=native,
        )

    hidden = nn.silu(project(0, batch)) * project(1, batch)
    hidden = device(hidden, rotation[1])
    output = project(2, hidden)[mx.array(undo)].reshape(*positions.shape, -1)
    return mx.sum(output * probabilities[..., None], axis=-2).astype(x.dtype)


def finish_batch(block, work, bank, remap, *, native=False, limit=768):
    """Only the routed projections share a batch. Sequence state remains independent."""
    if not 128 <= limit <= 2048:
        raise ValueError("Use a batch limit between 128 and 2048")
    cursor = 0
    i = 0
    result = []
    while i < len(work):
        j = i
        length = 0
        while j < len(work) and length + work[j][-1].shape[1] <= limit:
            length += work[j][-1].shape[1]
            j += 1
        if i == j:
            raise ValueError("A single prompt fragment exceeds the batch limit")
        x = mx.concatenate([item[1] for item in work[i:j]], axis=1)
        weights = mx.concatenate([item[3] for item in work[i:j]], axis=1)
        y = ordered(
            x,
            weights,
            remap[:, cursor : cursor + length],
            bank,
            block.slots.bits,
            native=native,
            rotation=getattr(block, "rotation", (0, 0)),
        )
        start = 0
        group = []
        for h, _, gain, _, base, selection in work[i:j]:
            stop = start + selection.shape[1]
            group.append(inject(h, y[:, start:stop] + base, gain))
            start = stop
        mx.eval(group)
        result.extend(group)
        cursor += length
        i = j
    if cursor != remap.shape[1]:
        raise ValueError("Invalid route count after regrouping")
    return result


def span(block, hidden, chunks, state, pos, long_context, trace, *, native=False):
    """Finish the union of active expert calls once per layer, keeping causal state order."""
    if trace is not None:
        # Retain the original calibration boundaries on instrumented runs.
        from .qwen4_model import Block

        return Block.span(block, hidden, chunks, state, pos, long_context, trace)
    jobs = []
    for h, ids in zip(hidden, chunks, strict=True):
        work = block.prepare(h, ids, state, pos, long_context, None, direct=True)
        jobs.append(work)
        pos += len(ids)
    # Wait for one small ID transfer instead of a host synchronization per chunk.
    choices = mx.concatenate([item[-1] for item in jobs], axis=1)
    mx.async_eval(choices, [item[3:5] for item in jobs])
    bank, local = block.fetch(np.asarray(choices))
    hidden[:] = finish_batch(block, jobs, bank, local, native=native, limit=1024)
    mx.eval(state.arrays())


def configure(model, mode):
    """Reorder only multi-chunk prompts. Decoding uses the original implementation."""
    from functools import partial

    if mode not in ("standard", "locality", "native"):
        raise ValueError("Unknown routing mode")
    for block in model.layers:
        if len(block.slots.fields) != 9:
            raise ValueError("Regrouping requires complete routed slots")
    for block in model.layers:
        if mode == "standard":
            vars(block).pop("span", None)
        else:
            block.span = partial(span, block, native=mode == "native")
