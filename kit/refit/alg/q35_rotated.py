"""Feedback rounding in an orthogonal basis, both before and after the SiLU product."""

from __future__ import annotations

import numpy as np
from nanoquant_mlx.qwen4_hadamard import parse, rotate
from .q35_affine import activate, intermediate_gain, quantize
from .q35_refit import refit
from .q35_rounding import Covariance


def apply(grids, x, plan):
    incoming, hidden = plan
    g, u, d = (op.decode() for op in grids)
    return rotate(activate(rotate(x, incoming), g, u), hidden) @ d.T


def fit(kernel, matrix, x, code, rotation, *, reg=1.0, passes=2):
    if not isinstance(code, str) or len(code) != 3 or set(code) - set("234"):
        raise ValueError("Unsupported precision")
    incoming, hidden = parse(rotation)
    g, u, d = matrix
    # The source targets are computed in the source basis to isolate the fit.
    gate = x @ g.T
    up = x @ u.T
    full = activate(x, g, u)
    target = full @ d.T
    a, b, c = map(int, code)
    xx = rotate(x, incoming)
    energy = np.mean(xx * xx, axis=0)
    cov = Covariance.prepare(xx, reg)

    def projection(w, rate, target):
        basis = rotate(w, incoming)
        op = quantize(basis, rate, energy=energy)
        op = cov.update(kernel, op, basis, passes=passes)[0]
        return refit(op, xx, target)

    qg = projection(g, a, gate)
    qu = projection(u, b, up)
    down = rotate(d, hidden)
    base = rotate(full, hidden)
    qd = quantize(down, c, energy=np.mean(base * base, axis=0))
    h = activate(xx, qg.decode(), qu.decode())
    # Apply gains BEFORE the transform. This absorbs all learned gains into the
    # up projection no matter which orthogonal basis the down projection uses.
    qu = qu.gain(
        intermediate_gain(
            h, rotate(qd.decode(), hidden, inverse=True), target, ridge=0.5
        )
    )
    live = rotate(activate(xx, qg.decode(), qu.decode()), hidden)
    down_cov = Covariance.prepare(live, reg)
    qd = down_cov.update(kernel, qd, down, x=live, target=target, passes=passes)[0]
    return qg, qu, refit(qd, live, target)
