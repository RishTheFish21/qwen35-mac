"""Deterministic fitting inputs, with per-expert specialization only on supported routes."""

from __future__ import annotations

import numpy as np
from .q35_calibration import supports
from .q35_generalize import representatives


class Design:
    def __init__(self, data, per_doc=10, seed=0):
        x, ids, p, lengths = data
        self.support, self.count, self.mass = supports(ids, p, lengths)
        if (
            x.ndim != 2
            or len(x) != len(ids)
            or not np.isfinite(x).all()
            or type(per_doc) is not int
            or not 1 <= per_doc <= min(lengths)
            or len(lengths) * per_doc > 8192
            or type(seed) is not int
            or not 0 <= seed < 2**32
        ):
            raise ValueError("Invalid calibration geometry")
        self.per_doc = per_doc
        self.x = x
        self.ids = ids
        self.p = p
        self.seed = seed
        self.lengths = lengths
        self.fixed = representatives(lengths, per_doc)
        # Sample once per stratum. Sampling the same relative endpoints in every
        # document would overrepresent the first header token in a chat template.
        rng = np.random.default_rng(seed)
        strata = []
        start = 0
        for length in lengths:
            edges = np.linspace(0, length, per_doc + 1, dtype=int)
            strata.append(start + rng.integers(edges[:-1], edges[1:]))
            start += length
        self.random = np.concatenate(strata)
        self.pooled = x[self.random]

    def routed(self, expert):
        if type(expert) is not int or not 0 <= expert <= 255:
            raise ValueError("Expected expert in [0,255]")
        if self.support[expert] < 8 or self.count[expert] < 64:
            return self.random, 0
        weight = np.where(self.ids == expert, self.p, 0).sum(axis=1, dtype=np.float64)
        live = np.flatnonzero(weight > 0)
        if len(live) < 64:
            return self.random, 0
        rng = np.random.default_rng(self.seed + 1000 + expert)
        # Reserve at least one half of the sample for general coverage. The rest
        # uses probability-weighted sampling without repeating the same position.
        quota = min(len(self.random) // 2, len(live))
        weights = weight[live]
        selected = rng.choice(
            live, size=quota, p=weights / weights.sum(), replace=False
        )
        available = np.setdiff1d(self.random, selected)
        general = rng.choice(available, size=len(self.random) - quota, replace=False)
        return np.sort(np.concatenate((selected, general))), quota

    def take(self, expert, policy):
        if policy == "fixed":
            return self.x[self.fixed], 0
        if policy == "pooled":
            return self.pooled, 0
        if policy != "routed":
            raise ValueError("Unsupported sampling strategy")
        ids, n = self.routed(expert)
        return self.x[ids], n


def representatives_by_mass(design, n):
    """Four equal strata by total probability, determined entirely from fitting inputs."""
    if type(n) is not int or n % 4 or not 4 <= n <= 256:
        raise ValueError("Request a multiple of four experts")
    eligible = np.flatnonzero(design.support >= 8)
    if len(eligible) < n:
        raise ValueError("Too few independently supported experts")
    order = eligible[np.lexsort((eligible, -design.mass[eligible]))]
    result = [
        part[np.linspace(0, len(part) - 1, n // 4, dtype=int)]
        for part in np.array_split(order, 4)
    ]
    return list(map(int, np.concatenate(result)))
