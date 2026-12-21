"""Refit the existing affine parameters against layer outputs without changing any code bits."""

from __future__ import annotations

import numpy as np
from .q35_affine import GROUP, Grid, activate, intermediate_gain, quantize
from .q35_source_replay import bf16, floats


def refit(grid, x, target, *, ridge=0.25, clip=0.5, tile=64):
    """Ridge regression in the two affine directions of each packed group.

    The two columns are each group's centered contribution and sum of inputs.
    Their coefficients are changes to the gain and mean respectively. All
    groups in a row are solved jointly. Retain the old row if BF16 rounding
    increases the squared prediction error on the calibration set.
    """
    if not isinstance(grid, Grid) or not 0 < ridge <= 100 or not 0 < clip < 1:
        raise ValueError("Invalid refit settings")
    rows, groups = grid.scales.shape
    x, target = (np.ascontiguousarray(v, dtype=np.float32) for v in (x, target))
    if (
        x.ndim != 2
        or not 1 <= len(x) <= 8192
        or x.shape[1] != groups * GROUP
        or not 1 <= groups <= 64
        or target.shape != (len(x), rows)
        or type(tile) is not int
        or not 1 <= tile <= 128
        or not np.isfinite(x).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid affine refit problem")
    weights = grid.decode()
    scales, offsets = floats(grid.scales), floats(grid.offsets)
    sx, bx = grid.scales.copy(), grid.offsets.copy()
    split = np.ascontiguousarray(x.reshape(len(x), groups, GROUP).transpose(1, 0, 2))
    summed = split.sum(axis=2).T.copy()
    diag = np.arange(groups * 2)
    base = x @ weights.T
    error = target - base
    old = np.sum(error**2, axis=0, dtype=np.float64)
    for i in range(0, rows, tile):
        sl = slice(i, min(i + tile, rows))
        w = weights[sl].reshape(-1, groups, GROUP)
        mu = w.mean(axis=2)
        centered = w - mu[..., None]
        stdev = np.sqrt(np.mean(centered**2, axis=2))
        # (group, token, 64) times (group, 64, row), bounded in row tiles.
        act = np.matmul(split, centered.transpose(1, 2, 0)).transpose(2, 1, 0)
        design = np.empty((len(w), len(x), groups * 2), dtype=np.float32)
        design[:, :, :groups] = act
        design[:, :, groups:] = summed
        gram = design.swapaxes(1, 2) @ design
        grad = design.swapaxes(1, 2) @ error[:, sl].T[:, :, None]
        energy = np.diagonal(gram, axis1=1, axis2=2).copy()
        # A separate floor for gains and means, whose units differ.
        floor = np.repeat(
            energy.reshape(len(w), 2, groups).mean(axis=2), groups, axis=1
        )
        gram[:, diag, diag] += ridge * np.maximum(
            energy, np.maximum(floor * 0.02, 1e-12)
        )
        coeff = np.linalg.solve(gram, grad)[..., 0]
        if not np.isfinite(coeff).all():
            raise ArithmeticError("Non-finite gain correction")
        delta = np.clip(coeff[:, :groups], -clip, clip)
        shift = np.clip(coeff[:, groups:], -clip * stdev, clip * stdev)
        sx[sl] = bf16(scales[sl] * (1 + delta))
        bx[sl] = bf16(offsets[sl] + (offsets[sl] - mu) * delta + shift)
    candidate = Grid(grid.bits, grid.codes, sx, bx)
    actual = np.sum((target - x @ candidate.decode().T) ** 2, axis=0, dtype=np.float64)
    if not np.isfinite(actual + old).all():
        raise ArithmeticError("Non-finite refit energy")
    reject = actual >= old
    sx[reject], bx[reject] = grid.scales[reject], grid.offsets[reject]
    return Grid(grid.bits, grid.codes, sx, bx)


def activation_grids(matrix, x, code):
    gate, up, down = matrix
    hidden = activate(x, gate, up)
    energy = np.mean(x * x, axis=0)
    a, b, c = map(int, code)
    return (
        quantize(gate, a, energy=energy),
        quantize(up, b, energy=energy),
        quantize(down, c, energy=np.mean(hidden * hidden, axis=0)),
    )


def gain_step(ops, x, target, *, ridge=0.5):
    g, u, d = ops
    live = activate(x, g.decode(), u.decode())
    coeff = intermediate_gain(live, d.decode(), target, ridge=ridge)
    return g, u.gain(coeff), d


def refine_inputs(ops, x, matrix, *, ridge=0.25):
    g, u, d = ops
    return (
        refit(g, x, x @ matrix[0].T, ridge=ridge),
        refit(u, x, x @ matrix[1].T, ridge=ridge),
        d,
    )


def refine_output(ops, x, target, *, ridge=0.25):
    g, u, d = ops
    live = activate(x, g.decode(), u.decode())
    return g, u, refit(d, live, target, ridge=ridge)


def sequence(matrix, x, code, *, native=None):
    """Nested ablation. The fitting stage has no access to a validation activation."""
    g, u, d = matrix
    target = activate(x, g, u) @ d.T
    ops = activation_grids(matrix, x, code)
    yield "activation", ops
    channels = gain_step(ops, x, target)
    yield "channels", channels
    yield "down", refine_output(ops, x, target)
    yield "channels-down", refine_output(channels, x, target)
    gu = refine_inputs(ops, x, matrix)
    yield "inputs", gu
    all_ops = refine_output(gu, x, target)
    yield "all", all_ops
    yield "all-channels", gain_step(all_ops, x, target)
    yield "inputs-channels-down", refine_output(gain_step(gu, x, target), x, target)
    if native is not None:
        yield "mlx", native
        yield "mlx-channels", gain_step(native, x, target)
        yield "mlx-all", refine_output(refine_inputs(native, x, matrix), x, target)
