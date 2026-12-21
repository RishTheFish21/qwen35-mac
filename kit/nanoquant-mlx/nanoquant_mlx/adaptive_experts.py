"""Choose per-expert precision from BF16 under byte and routed work constraints."""

from __future__ import annotations

import math
from itertools import product

from .joint import Frontier, Option

BITS = (3, 4, 5)
CANDIDATES = tuple("".join(map(str, values)) for values in product(BITS, repeat=3))


def byte_units(key):
    """In half bits times one projection, including two 16-bit values per 64 weights."""
    if key not in CANDIDATES:
        raise ValueError("Expected three bit widths between 3 and 5")
    return sum(map(int, key)) * 2 + 3


def choose(costs, calls, cap, *, bound_reads=True):
    """Minimize calibration error at a fixed size. Assume equal-sized projections.

    One work unit is half a bit per weight of one projection per active call.
    This is an uncached byte proxy. It does not predict kernel latency.
    """
    if (
        not costs
        or len(costs) != len(calls)
        or any(type(v) is not int or v < 0 for v in calls)
    ):
        raise ValueError("Invalid expert counts")
    units = byte_units(cap)
    budget = len(costs) * units
    reads = sum(calls) * units if bound_reads else 0
    menus = []
    for costs_i, n in zip(costs, calls, strict=True):
        if set(costs_i) != set(CANDIDATES):
            raise ValueError("Incomplete expert choices")
        menu = []
        for key in CANDIDATES:
            c = costs_i[key]
            if not math.isfinite(c) or c < 0:
                raise ValueError("Expected a nonnegative estimated loss")
            b = byte_units(key)
            menu.append(Option(key, b, b * n if bound_reads else 0, c))
        menus.append(menu)
    best = Frontier(menus, budget, reads).best(budget, reads)
    if best is None:
        raise ArithmeticError("No feasible precision plan")
    return [item.key for item in best.options]


def pack_five(codes):
    """Pack 8 five-bit codes into 5 bytes. Assemble paired 20-bit words."""
    import mlx.core as mx

    if codes.shape[-1] % 32:
        raise ValueError("A packed row must contain a multiple of 32 codes")
    parts = codes.astype(mx.uint32).reshape(*codes.shape[:-1], -1, 2, 4)
    words = mx.sum(parts << mx.arange(0, 20, 5, dtype=mx.uint32), axis=-1)
    a, b = words[..., 0], words[..., 1]
    octets = mx.stack(
        [a, a >> 8, (a >> 16) | (b << 4), b >> 4, b >> 12], axis=-1
    ).astype(mx.uint8)
    return mx.view(octets.flatten(-2), mx.uint32)


def fitted(weight, energy, bits):
    """Calibrate the same 64-weight affine format for all 3 to 5 bit options."""
    import mlx.core as mx

    from .grids import _grid, fit

    if bits not in BITS:
        raise ValueError("Use 3, 4 or 5 bits")
    if bits != 5:
        return fit(weight, energy, bits, 64)
    if weight.ndim != 2 or weight.shape[1] % 64 or energy.shape != (weight.shape[1],):
        raise ValueError("Invalid shape for 5-bit affine fitting")
    rows, cols = weight.shape
    values = weight.astype(mx.float32).reshape(rows, cols // 64, 64)
    e = energy.astype(mx.float32)
    e = mx.maximum(e, 0.02 * mx.mean(e) + 1e-14).reshape(1, -1, 64)
    s, b = _grid(values, e, 31, 3)
    flat = mx.all(values == values[..., :1], axis=-1, keepdims=True)
    s, b = mx.where(flat, 1.0, s), mx.where(flat, values[..., :1], b)
    codes = mx.clip(mx.round((values - b) / s), 0, 31).flatten(-2)
    result = (
        pack_five(codes),
        s[..., 0].astype(mx.float16),
        b[..., 0].astype(mx.float16),
    )
    mx.eval(*result)
    return result
