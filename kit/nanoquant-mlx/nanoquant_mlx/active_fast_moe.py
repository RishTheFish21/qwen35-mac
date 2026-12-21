"""Experimental prompt-only MLX arithmetic, with the production top-eight routing.

Weight identifiers are always mapped to their *actual* physical rows before
sorting. The inverse permutation restores the router's within-token order.
"""

from __future__ import annotations

import numpy as np

from nanoquant_mlx import active_prompt_pipeline as pipeline
from nanoquant_mlx import active_prompt_span as spans

MODES = ("grouped", "native", "half")
MINIMUM = 256
WINDOW = 960
MAX_LENGTH = 8192


def eligible(length, chunk=96):
    return (
        type(length) is int
        and chunk == 96
        and (MINIMUM <= length <= WINDOW or pipeline.MINIMUM <= length <= MAX_LENGTH)
    )


def prepare(block, parts, hidden, state, pos, long_context):
    import mlx.core as mx

    if (
        not parts
        or any(not 0 < len(x) <= 96 for x in parts)
        or sum(map(len, parts)) > WINDOW
    ):
        raise ValueError("Invalid causal window")
    jobs = []
    for ids, h in zip(parts, hidden, strict=True):
        jobs.append(block.prepare(h, ids, state, pos, long_context, None, direct=True))
        pos += len(ids)
    raw = mx.concatenate([job[-1] for job in jobs], axis=1)
    mx.async_eval(raw, [job[3:5] for job in jobs])
    return jobs, np.asarray(raw)


def finish(block, jobs, bank, physical, state, mode):
    import mlx.core as mx

    from nanoquant_mlx.active_order import finish_batch, ordered
    from nanoquant_mlx.qwen4_model import inject

    n = sum(r[-1].shape[1] for r in jobs)
    if (
        mode not in MODES
        or not 0 < n <= WINDOW
        or physical.shape != (1, n, 8)
        or physical.dtype.kind not in "iu"
        or physical.min() < 0
        or len(bank) != 3
        or any(triple[0].shape[0] <= physical.max() for triple in bank)
    ):
        raise ValueError("Bad mode or physical expert map")
    if mode == "grouped" or n < MINIMUM:
        values = finish_batch(block, jobs, bank, physical, limit=WINDOW)
        mx.eval(state.arrays())
        return values
    x = mx.concatenate([v[1] for v in jobs], axis=1)
    p = mx.concatenate([v[3] for v in jobs], axis=1)
    if x.dtype != mx.bfloat16 or p.dtype != mx.float32:
        raise ValueError("Unexpected routed activation precision")
    if mode == "half":
        x = x.astype(mx.float16)
        bank = [(w, s.astype(mx.float16), b.astype(mx.float16)) for w, s, b in bank]
    corrections = ordered(
        x, p, physical, bank, block.slots.bits, native=True, rotation=block.rotation
    ).astype(mx.bfloat16)
    valid = mx.all(mx.isfinite(corrections))
    pos = 0
    out = []
    for h, _, gain, _, shared, selected in jobs:
        end = pos + selected.shape[1]
        out.append(inject(h, corrections[:, pos:end] + shared, gain))
        pos = end
    mx.eval(out, state.arrays(), valid)
    if not valid.item():
        raise ArithmeticError("Nonfinite sorted expert result")
    return out


def resident(block, parts, hidden, state, mode, *, long_context=True):
    """Offline, single-utterance replay against a verified identity bank."""
    from nanoquant_mlx.active_canonical import Canonical

    if not isinstance(block.slots, Canonical) or not block.slots.current():
        raise ValueError("Expected full identity layout")
    if not eligible(sum(map(len, parts))):
        mode = "grouped"
    bank = block.weights(block.slots.data)
    pos = 0
    for j in range(0, len(parts), 10):
        chunks = parts[j : j + 10]
        jobs, choices = prepare(
            block, chunks, hidden[j : j + 10], state, pos, long_context
        )
        hidden[j : j + 10] = finish(block, jobs, bank, choices, state, mode)
        pos += sum(map(len, chunks))


def prefill(net, ids, *, chunk, mode):
    """One prompt and 96-token chunks, with no changes to token-by-token decode."""
    import mlx.core as mx

    from nanoquant_mlx.active_bundle import Bundle, bank_filename
    from nanoquant_mlx.qwen4_model import mix

    if mode not in MODES:
        raise ValueError("Unknown prefill arithmetic")
    if not eligible(len(ids), chunk):
        return net.prefill(ids, chunk=chunk)
    groups = spans.partition(len(ids), chunk, MAX_LENGTH)
    if (
        not isinstance(net.store, Bundle)
        or len(net.layers) != 40
        or len(net.states) != 40
        or net.offset + len(ids) > net.context
        or not spans.eligible(net)
        or min(ids) < 0
        or max(ids) >= net.store.layout.vocab
        or len(groups) != 1
        or any(
            block.i != i
            or not spans.supported(block.slots)
            or block.slots.store is not net.store
            or tuple(block.slots.fields) != net.store.expert_fields(i)
            or any(f.file != bank_filename(i) for f in block.slots.fields)
            for i, block in enumerate(net.layers)
        )
        or len({net.store.fd(bank_filename(i)) for i in range(40)}) != 40
    ):
        raise ValueError("Invalid model, cache or input")
    long = net.context > 2048
    try:
        windows = []
        for a, b in groups[0]:
            chunks = [ids[k : min(k + chunk, b)] for k in range(a, b, chunk)]
            windows.append((chunks, [net.embed(v) for v in chunks]))
        mx.eval([h for _, h in windows])
        if len(ids) <= WINDOW:
            [(parts, hidden)] = windows
            for block, state in zip(net.layers, net.states, strict=True):
                work, choices = prepare(block, parts, hidden, state, net.offset, long)
                bank, physical = block.fetch(choices)
                hidden[:] = finish(block, work, bank, physical, state, mode)
                del bank, work
        else:
            if not net.prefetch_prompt or net.prompt_span < len(ids):
                raise ValueError("Missing overlap memory reservation")

            def forward(i, stage, wait):
                block, state = net.layers[i], net.states[i]
                if stage.frame.source is not block.slots:
                    raise ValueError("Mismatched overlapped bank")
                bank = block.weights(stage.frame.data)
                pos = net.offset
                for parts, hidden in windows:
                    work, choices = prepare(block, parts, hidden, state, pos, long)
                    stage.observe(choices)
                    hidden[:] = finish(block, work, bank, choices, state, mode)
                    pos += sum(map(len, parts))
                stage.finish()

            pipeline.execute(net.layers, lambda b: pipeline.Staged(b.slots), forward)
        net.offset += len(ids)
        reduced, _ = mix(net.final, "", windows[-1][1][-1][:, -1:])
        out = net.lm.dot("", reduced)
        mx.eval(out)
        return out
    except BaseException:
        mx.synchronize()
        net.reset()
        raise
