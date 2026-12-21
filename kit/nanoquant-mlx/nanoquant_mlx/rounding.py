"""Offline conditional rounding on fixed affine grids, inspired by GPTQ.

Only the integer codes change. The matrix stays compatible with the existing
packed MLX kernels. A regularized calibration covariance defines which errors
can be compensated by still-unrounded columns.
"""

from __future__ import annotations

import numpy as np


def inverse_factor(activations, *, damping=0.01):
    from scipy.linalg import cho_solve, cholesky

    x = np.asarray(activations, dtype=np.float32)
    if (
        x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or not np.isfinite(damping)
        or damping <= 0
    ):
        raise ValueError("Expected nonempty finite features and positive damping")
    gram = x.T @ x / len(x)
    ii = np.diag_indices_from(gram)
    energy = float(gram[ii].mean())
    if not np.isfinite(energy):
        raise ValueError("Input energy overflow")
    if energy <= 1e-18:
        return np.eye(x.shape[1], dtype=np.float32)
    gram[ii] += energy * damping
    l = cholesky(gram, lower=True)
    inverse = cho_solve((l, True), np.eye(x.shape[1], dtype=np.float32))
    return np.ascontiguousarray(cholesky(inverse, lower=False))


def pack_rows(codes, bits):
    """Little-endian MLX code layout, including groups that span 32-bit words."""
    q = np.asarray(codes)
    if (
        bits not in (2, 3, 4, 5)
        or q.ndim != 2
        or not q.size
        or q.shape[1] % 32
        or q.dtype.kind not in "iu"
        or q.min() < 0
        or q.max() >= 1 << bits
    ):
        raise ValueError("Invalid code count, value or width")
    stripes = (q.astype(np.uint8)[..., None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(stripes.reshape(q.shape[0], -1), axis=1, bitorder="little").view(
        "<u4"
    )


def conditional_codes(weight, scales, offsets, factor, bits, *, group=64):
    """Process in affine group order. Update trailing groups with one product.

    The inverse Cholesky row gives the local least-squares compensation for
    fixing the current column. Full-precision work buffers are short-lived.
    """
    w, s, b, u = (
        np.asarray(a, dtype=np.float32) for a in (weight, scales, offsets, factor)
    )
    if (
        w.ndim != 2
        or not w.size
        or type(group) is not int
        or group < 1
        or w.shape[1] % group
        or bits not in (2, 3, 4, 5)
        or s.shape != (w.shape[0], w.shape[1] // group)
        or b.shape != s.shape
        or u.shape != (w.shape[1], w.shape[1])
        or min(np.diag(u)) <= 0
        or np.any(s == 0)
        or not all(np.isfinite(a).all() for a in (w, s, b, u))
    ):
        raise ValueError("Invalid conditional rounding source")
    rows, cols = w.shape
    pending = w.T.copy(order="C")
    output = np.empty((cols, rows), dtype=np.uint8)
    errors = np.empty((group, rows), dtype=np.float32)
    for start in range(0, cols, group):
        end = start + group
        scale, bias = s[:, start // group], b[:, start // group]
        for j in range(start, end):
            v = pending[j]
            q = np.clip(np.rint((v - bias) / scale), 0, (1 << bits) - 1)
            output[j] = q
            err = (v - (q * scale + bias)) / u[j, j]
            errors[j - start] = err
            if j + 1 < end:
                pending[j + 1 : end] -= u[j, j + 1 : end, None] * err[None, :]
        if end < cols:
            pending[end:] -= u[start:end, end:].T @ errors
    if not np.isfinite(pending).all():
        raise ArithmeticError("Unstable compensation")
    return output.T.copy(order="C")
