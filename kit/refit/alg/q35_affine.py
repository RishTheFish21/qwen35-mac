"""Fixed-byte affine expert experiments. Portable little-endian codes and BF16 grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .q35_source_replay import bf16, floats

GROUP = 64
BITS = (2, 3, 4, 8)


def pack(codes, bits):
    codes = np.asarray(codes)
    if (
        bits not in BITS
        or codes.dtype.kind not in "iu"
        or codes.ndim != 2
        or codes.shape[1] % 32
        or not codes.size
        or codes.min() < 0
        or codes.max() >= (1 << bits)
    ):
        raise ValueError("Invalid affine code matrix")
    if bits == 3:
        # Eight 3-bit codes form three bytes. Work directly in byte lanes.
        a, b, c, d, e, f, g, h = codes.astype(np.uint8, copy=False).reshape(-1, 8).T
        out = np.empty((len(a), 3), np.uint8)
        out[:, 0] = a | (b << 3) | (c << 6)
        out[:, 1] = (c >> 2) | (d << 1) | (e << 4) | (f << 7)
        out[:, 2] = (f >> 1) | (g << 2) | (h << 5)
        return out.reshape(len(codes), -1).view("<u4")
    g = codes.reshape(len(codes), -1, 32 // bits).astype("<u4")
    return np.bitwise_or.reduce(g << np.arange(0, 32, bits, dtype="<u4"), axis=-1)


def unpack(words, bits):
    if (
        bits not in BITS
        or words.dtype != np.dtype("<u4")
        or words.ndim != 2
        or not words.size
        or words.shape[1] % bits
    ):
        raise ValueError("Invalid packed words")
    if bits == 3:
        a, b, c = np.ascontiguousarray(words).view(np.uint8).reshape(-1, 3).T
        out = np.empty((len(a), 8), np.uint8)
        out[:, 0] = a & 7
        out[:, 1] = (a >> 3) & 7
        out[:, 2] = (a >> 6) | ((b & 1) << 2)
        out[:, 3] = (b >> 1) & 7
        out[:, 4] = (b >> 4) & 7
        out[:, 5] = (b >> 7) | ((c & 3) << 1)
        out[:, 6] = (c >> 2) & 7
        out[:, 7] = c >> 5
        return out.reshape(len(words), -1)
    else:
        groups = words
        shifts = np.arange(0, 32, bits, dtype="<u4")
    return (
        ((groups[..., None] >> shifts) & ((1 << bits) - 1))
        .astype(np.uint8)
        .reshape(len(words), -1)
    )


@dataclass(frozen=True)
class Grid:
    bits: int
    codes: np.ndarray
    scales: np.ndarray
    offsets: np.ndarray

    def __post_init__(self):
        if (
            self.bits not in BITS
            or self.codes.ndim != 2
            or self.codes.dtype != np.dtype("<u4")
            or not self.codes.size
            or self.scales.ndim != 2
            or self.offsets.shape != self.scales.shape
            or self.codes.shape
            != (len(self.scales), self.scales.shape[1] * 2 * self.bits)
            or self.scales.dtype != np.dtype("<u2")
            or self.offsets.dtype != np.dtype("<u2")
            or not np.isfinite(floats(self.scales)).all()
            or not np.isfinite(floats(self.offsets)).all()
        ):
            raise ValueError("Malformed affine row")

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scales.nbytes + self.offsets.nbytes

    def decode(self):
        q = unpack(self.codes, self.bits).reshape(*self.scales.shape, GROUP)
        return (
            q * floats(self.scales)[..., None] + floats(self.offsets)[..., None]
        ).reshape(len(q), -1)

    def gain(self, gains):
        if (
            gains.shape != (len(self.codes),)
            or not np.isfinite(gains).all()
            or np.any(gains <= 0)
        ):
            raise ValueError("Invalid positive per-row multiplier")
        return Grid(
            self.bits,
            self.codes,
            bf16(floats(self.scales) * gains[:, None]),
            bf16(floats(self.offsets) * gains[:, None]),
        )

    def permute(self, order):
        if order.dtype.kind not in "iu" or not np.array_equal(
            np.sort(order), np.arange(len(self.codes))
        ):
            raise ValueError("Expected a bijective row permutation")
        return Grid(
            self.bits, self.codes[order], self.scales[order], self.offsets[order]
        )


def solve_groups(w, importance, bits, rounds):
    """Compare fitted grids after casting both parameters to their actual stored precision."""
    bins = (1 << bits) - 1
    lo = w.min(axis=-1, keepdims=True)
    hi = w.max(axis=-1, keepdims=True)
    center = (lo + hi) * 0.5
    weight = importance / importance.sum(axis=-1, keepdims=True)
    mean = np.sum(w * weight, axis=-1, keepdims=True)
    best = np.full_like(mean, np.inf)
    best_s = np.zeros_like(mean)
    best_b = np.zeros_like(mean)
    for width in (1.0, 0.84, 0.69) if rounds else (1.0,):
        s = np.maximum((hi - lo) * (width / bins), 1e-12)
        b = center - (bins / 2) * s
        for step in range(rounds + 1):
            a, c = floats(bf16(s)), floats(bf16(b))
            code = np.clip(np.rint((w - c) / a), 0, bins)
            loss = np.sum(np.square(code * a + c - w) * weight, axis=-1, keepdims=True)
            use = loss < best
            best_s = np.where(use, a, best_s)
            best_b = np.where(use, c, best_b)
            best = np.minimum(loss, best)
            if step == rounds:
                break
            qbar = np.sum(weight * code, axis=-1, keepdims=True)
            centered = code - qbar
            var = np.sum(weight * np.square(centered), axis=-1, keepdims=True)
            cov = np.sum(weight * centered * (w - mean), axis=-1, keepdims=True)
            s = np.where(var > 1e-7, np.maximum(cov / np.maximum(var, 1e-7), 1e-12), s)
            b = mean - s * qbar
    return (
        np.clip(np.rint((w - best_b) / best_s), 0, bins).astype(np.uint8),
        best_s,
        best_b,
    )


def quantize(matrix, bits, *, energy=None, rounds=3, tile=128):
    w = np.asarray(matrix, dtype=np.float32)
    if (
        bits not in BITS
        or w.ndim != 2
        or w.shape[1] % GROUP
        or not w.size
        or not np.isfinite(w).all()
        or type(tile) is not int
        or not 1 <= tile <= 1024
        or type(rounds) is not int
        or not 0 <= rounds <= 10
    ):
        raise ValueError("Invalid affine matrix or settings")
    rows, width = w.shape
    e = (
        np.ones(width, dtype=np.float32)
        if energy is None
        else np.asarray(energy, dtype=np.float32)
    )
    if (
        e.shape != (width,)
        or not np.isfinite(e).all()
        or np.any(e < 0)
        or not e.max() > 0
    ):
        raise ValueError("Invalid calibration energy")
    # Positive damping protects channels not observed in the fitting documents.
    e = (e + np.float32(max(np.mean(e) * 0.05, 1e-12))).reshape(1, -1, GROUP)
    codes = np.empty((rows, width * bits // 32), dtype="<u4")
    scales = np.empty((rows, width // GROUP), dtype="<u2")
    offsets = np.empty_like(scales)
    for i in range(0, rows, tile):
        a = w[i : i + tile]
        q, s, b = solve_groups(a.reshape(len(a), -1, GROUP), e, bits, rounds)
        codes[i : i + len(a)] = pack(q.reshape(len(a), width), bits)
        scales[i : i + len(a)] = bf16(s[..., 0])
        offsets[i : i + len(a)] = bf16(b[..., 0])
    return Grid(bits, codes, scales, offsets)


def activate(x, g, u):
    a = x @ g.T
    return (a / (1 + np.exp(-np.clip(a, -80.0, 80.0)))) * (x @ u.T)


def intermediate_gain(h, d, target, *, ridge=1.0, clip=0.35):
    """Fit gains after the gate/up product with a 512x512 system, no token Jacobian."""
    if (
        h.ndim != 2
        or d.ndim != 2
        or target.shape != (len(h), len(d))
        or h.shape[1] != d.shape[1]
        or not 0 < ridge <= 100
        or not 0 < clip < 1
        or not len(h)
    ):
        raise ValueError("Invalid gain objective")
    h, d, target = [a.astype(np.float64) for a in (h, d, target)]
    if not all(np.isfinite(a).all() for a in (h, d, target)):
        raise ValueError("Non-finite activation")
    # The column for channel k is vec(h[:, k] outer d[:, k]).
    gram = (h.T @ h) * (d.T @ d)
    energy = np.diag(gram).copy()
    support = energy > max(1e-22, energy.mean() * 1e-10)
    grad = np.sum(h * ((target - h @ d.T) @ d), axis=0)
    gram[np.diag_indices_from(gram)] += ridge * np.maximum(
        energy, max(1e-16, energy.mean() * 0.05)
    )
    v = np.linalg.solve(gram, grad)
    return np.where(support, 1 + np.clip(v, -clip, clip), 1.0).astype(np.float32)


def smoothed_order(h, d, alpha):
    """Permute gate/up rows and matching down columns, moving gains into up grids."""
    if not 0 <= alpha <= 1 or h.ndim != 2 or d.ndim != 2 or h.shape[1] != d.shape[1]:
        raise ValueError("Invalid expert channel shape")
    energy = np.sqrt(np.mean(np.square(h), axis=0))
    amplitude = np.sqrt(np.mean(np.square(d), axis=0))
    if not np.isfinite(energy + amplitude).all():
        raise ValueError("Invalid channel statistics")
    # d' = d/s and h' = h*s. Sorting groups similar activation-weighted magnitudes.
    strength = np.maximum(amplitude * energy, 1e-12)
    order = np.argsort(strength, kind="stable")
    ratio = np.maximum(amplitude, 1e-12) / np.maximum(energy, 1e-12)
    factor = np.clip((ratio / np.median(ratio)) ** alpha, 0.25, 4).astype(np.float32)
    return order, factor
