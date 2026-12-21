"""Fit low-bit affine groups with fixed storage and channel-weighted error."""

import mlx.core as mx


def pack_codes(q, bits):
    """Little-endian concatenation of integer codes, including 3-bit word boundaries."""
    if bits not in (2, 3, 4) or q.shape[-1] % 32:
        raise ValueError("Expected groups of 32 codes at 2, 3 or 4 bits")
    if bits == 3:
        v = q.astype(mx.uint32).reshape(*q.shape[:-1], -1, 8)
        word = mx.sum(v << mx.arange(0, 24, 3, dtype=mx.uint32), axis=-1)
        octets = (word[..., None] >> mx.arange(0, 24, 8, dtype=mx.uint32)).astype(mx.uint8)
        return mx.view(octets.flatten(-2), mx.uint32)
    v = q.astype(mx.uint32).reshape(*q.shape[:-1], -1, 32 // bits)
    return mx.sum(v << mx.arange(0, 32, bits, dtype=mx.uint32), axis=-1)


def _grid(w, weights, bins, rounds):
    lo = mx.min(w, axis=-1, keepdims=True)
    hi = mx.max(w, axis=-1, keepdims=True)
    center = (lo + hi) * 0.5
    weights = weights / mx.sum(weights, axis=-1, keepdims=True)
    mean = mx.sum(w * weights, axis=-1, keepdims=True)
    best_loss = mx.full(lo.shape, float("inf"))
    best_s, best_b = mx.ones_like(lo), mx.zeros_like(lo)
    for span in (1.0, 0.84, 0.69):
        s = mx.maximum((hi - lo) * (span / bins), 1.0e-7)
        b = center - (bins / 2) * s
        for _ in range(rounds):
            q = mx.clip(mx.round((w - b) / s), 0, bins)
            qbar = mx.sum(weights * q, axis=-1, keepdims=True)
            var = mx.sum(weights * mx.square(q - qbar), axis=-1, keepdims=True)
            cov = mx.sum(weights * (w - mean) * (q - qbar), axis=-1, keepdims=True)
            s = mx.where(var > 1.0e-7, mx.maximum(cov / mx.maximum(var, 1.0e-7), 1.0e-7), s)
            b = mean - s * qbar
        # Rank the actual FP16 grids that will be stored on disk.
        s, b = (a.astype(mx.float16).astype(mx.float32) for a in (s, b))
        q = mx.clip(mx.round((w - b) / s), 0, bins)
        loss = mx.sum(weights * mx.square(q * s + b - w), axis=-1, keepdims=True)
        keep = loss < best_loss
        best_s = mx.where(keep, s, best_s)
        best_b = mx.where(keep, b, best_b)
        best_loss = mx.minimum(loss, best_loss)
    return best_s, best_b


def fit(weight, energy, bits, group, rounds=3):
    if (
        group not in (32, 64, 128)
        or weight.shape[-1] % group
        or weight.ndim != 2
        or bits not in (2, 3, 4)
        or energy.shape != (weight.shape[1],)
        or rounds < 1
    ):
        raise ValueError("Unsupported weight dimensions or grid")
    rows, cols = weight.shape
    e = energy.astype(mx.float32)
    e = mx.maximum(e, 0.02 * mx.mean(e) + 1.0e-14).reshape(1, -1, group)
    bins = (1 << bits) - 1
    parts = []
    step = min(rows, max(32, (2**21) // cols))
    for i in range(0, rows, step):
        w = weight[i : i + step].astype(mx.float32).reshape(-1, cols // group, group)
        s, b = _grid(w, e, bins, rounds)
        # An exactly constant group needs no span. Avoid cancellation of a
        # subnormal FP16 scale against the intercept, especially for all-zero
        # groups. Use a nonzero scale so the stored codes stay well-defined.
        flat = mx.all(w == w[..., :1], axis=-1, keepdims=True)
        s = mx.where(flat, 1.0, s)
        b = mx.where(flat, w[..., :1], b)
        codes = mx.clip(mx.round((w - b) / s), 0, bins).flatten(-2)
        triple = (
            pack_codes(codes, bits),
            s[..., 0].astype(mx.float16),
            b[..., 0].astype(mx.float16),
        )
        mx.eval(*triple)
        parts.append(triple)
    values = tuple(mx.concatenate(v, axis=0) for v in zip(*parts))
    mx.eval(*values)
    return values
