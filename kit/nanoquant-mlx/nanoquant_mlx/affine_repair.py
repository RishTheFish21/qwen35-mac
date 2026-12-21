"""Refit the stored affine grid to the output of a full precision layer.

Integer codes and group size stay fixed. The inputs may come from previously
quantized layers. The regression can then compensate for their errors too.
"""

from __future__ import annotations

import numpy as np


def grid_correction(
    inputs, targets, codes, scales, biases, bits, *, ridge=0.25, chunk=64
):
    """Return corrected affine scales and offsets before storage rounding.

    Given X with shape (positions, channels) and Y (positions, outputs), solve
    one small regularized least squares problem per output. The two features
    per group are sum(x * centered_code) and sum(x). Regularization penalizes
    changing each coefficient in proportion to its observed feature energy.
    No residual weights or additional inference operations are required.
    """
    if (
        type(bits) is not int
        or not 1 <= bits <= 8
        or type(chunk) is not int
        or chunk < 1
        or not np.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Invalid code width, row chunk or regularization")
    x, y, q, s, b = (
        np.asarray(a, dtype=np.float32)
        for a in (inputs, targets, codes, scales, biases)
    )
    if any(
        a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all()
        for a in (x, y, q, s, b)
    ):
        raise ValueError("Expected finite nonempty matrices")
    rows, groups = s.shape
    n, width = x.shape
    if (
        q.shape != (rows, width)
        or b.shape != s.shape
        or y.shape != (n, rows)
        or width % groups
        or q.min() < 0
        or q.max() >= 1 << bits
        or not np.equal(q, np.rint(q)).all()
    ):
        raise ValueError("Incompatible grid matrices or integer codes")
    middle = ((1 << bits) - 1) / 2
    grouped = np.ascontiguousarray(x.reshape(n, groups, -1).transpose(1, 0, 2))
    ones = grouped.sum(axis=2).T
    new_s, new_b = s.copy(), b.copy()
    for i in range(0, rows, chunk):
        sl = slice(i, min(rows, i + chunk))
        count = q[sl].shape[0]
        centered = (q[sl] - middle).reshape(count, groups, -1)
        prod = grouped @ np.ascontiguousarray(centered.transpose(1, 2, 0))
        z = np.empty((count, n, 2 * groups), dtype=np.float32)
        z[:, :, :groups] = prod.transpose(2, 1, 0)
        z[:, :, groups:] = ones
        base = np.concatenate([s[sl], b[sl] + s[sl] * middle], axis=1)
        residual = y[:, sl].T - (z @ base[:, :, None])[:, :, 0]
        t = z.transpose(0, 2, 1)
        gram = (t @ z).astype(np.float64)
        diag = np.arange(groups * 2)
        energy = gram[:, diag, diag]
        floor = np.maximum(energy.mean(axis=1, keepdims=True) * 1e-7, 1e-16)
        gram[:, diag, diag] += ridge * np.maximum(energy, floor)
        grad = (t @ residual[:, :, None]).astype(np.float64)
        update = np.linalg.solve(gram, grad)[:, :, 0]
        new_s[sl] += update[:, :groups]
        new_b[sl] += update[:, groups:] - middle * update[:, :groups]
    if not np.isfinite(new_s).all() or not np.isfinite(new_b).all():
        raise ArithmeticError("Non-finite grid correction")
    return new_s, new_b
