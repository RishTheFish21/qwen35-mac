"""Run a small packed expert bank inside a streamed Qwen4 block.

This opt-in experiment excludes the replaced experts from the ordinary
slot reader. Each remaining expert uses the checkpoint's original format.
The default decoder and prompt ordering do not depend on this module.
"""

from __future__ import annotations

from collections import Counter

import mlx.core as mx
import numpy as np

from .expert_codec import run_expert
from .hybrid_experts import FACTORS
from .qwen4_model import Block, inject, routed


def split_routes(ids, overrides, fetch):
    """Use negative positions for replacements, retaining the original top-k order."""
    ids = np.asarray(ids)
    if (
        ids.ndim != 3
        or ids.shape[0] != 1
        or ids.dtype.kind not in "iu"
        or not ids.size
        or ids.min() < 0
        or ids.max() >= 256
    ):
        raise ValueError("Expected a single batch of valid router IDs")
    selected = np.isin(ids, tuple(overrides))
    if not selected.any():
        return fetch(ids)
    # A negative position stores the original expert ID, including expert zero.
    positions = -(ids.astype(np.int32) + 1)
    other = ids[~selected]
    if not other.size:
        return None, positions
    triples, indices = fetch(other.reshape(1, -1, 1))
    positions[~selected] = indices.ravel()
    return triples, positions


def combine(x, probabilities, positions, triples, bits, custom):
    """Execute each replacement once per group of matching tokens, then restore router order."""
    if (
        x.ndim != 3
        or x.shape[0] != 1
        or positions.shape != probabilities.shape
        or positions.shape[:2] != x.shape[:2]
    ):
        raise ValueError("Unexpected hybrid batch")
    if np.min(positions) >= 0:
        return routed(x, probabilities, mx.array(positions), triples, bits)
    k = positions.shape[-1]
    locations = positions.ravel()
    original = np.flatnonzero(locations >= 0)
    parts = []
    groups = []

    def inputs(indices):
        return x[0, mx.array((indices // k).astype(np.int32))]

    if len(original):
        local = mx.array(locations[original].reshape(1, -1, 1))
        raw = routed(
            inputs(original)[None],
            mx.ones(local.shape, dtype=probabilities.dtype),
            local,
            triples,
            bits,
        )
        parts.append(raw[0])
        groups.append(original)
    for key in np.unique(locations[locations < 0]):
        idx = np.flatnonzero(locations == key)
        expert = -1 - int(key)
        if expert not in custom:
            raise ValueError("No operator for a replaced expert")
        out = custom[expert](inputs(idx).astype(mx.float32))
        if out.shape != (len(idx), x.shape[-1]):
            raise ValueError("Wrong output shape for a replacement")
        parts.append(out.astype(x.dtype))
        groups.append(idx)
    order = np.concatenate(groups)
    restore = np.empty(len(order), np.int32)
    restore[order] = np.arange(len(order), dtype=np.int32)
    values = mx.concatenate(parts, axis=0)[mx.array(restore)].reshape(
        *positions.shape, -1
    )
    return mx.sum(values * probabilities[..., None], axis=-2).astype(x.dtype)


class HybridBlock(Block):
    def __init__(self, store, layer, capacity, bank):
        if not bank or any(type(e) is not int or not 0 <= e < 256 for e in bank):
            raise ValueError("Invalid replacement expert IDs")
        super().__init__(store, layer, capacity)
        self.bank = bank
        self.operators = {e: (lambda x, e=e: run_expert(bank, e, x)) for e in bank}
        self.matches = Counter()
        self.total = 0
        self.factor_calls = 0

    def fetch(self, choices):
        return split_routes(choices, self.operators, super().fetch)

    def finish(self, work, bank, positions):
        h, x, gain, probs, base, _ids = work
        self.total += positions.size
        for value, count in zip(
            *np.unique(positions[positions < 0], return_counts=True), strict=True
        ):
            e = -1 - int(value)
            self.matches[e] += int(count)
            if any(k in FACTORS for k in self.bank[e][1]):
                self.factor_calls += int(count)
        value = combine(x, probs, positions, bank, self.slots.bits, self.operators)
        return inject(h, value + base, gain)
