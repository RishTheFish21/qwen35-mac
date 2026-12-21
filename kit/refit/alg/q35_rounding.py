"""Feedback rounding for a fixed affine grid. Joint residual correction across all input groups."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from .q35_affine import Grid, activate, intermediate_gain, pack, unpack
from .q35_refit import activation_grids, refit
from .q35_source_replay import floats

SOURCE = Path(__file__).with_suffix(".c")


@contextmanager
def compiled(root):
    """Compile the checked-in C loop in a process-private directory, never reuse a binary."""
    with tempfile.TemporaryDirectory(dir=root, prefix=".coordinate-") as work:
        file = Path(work) / (
            "update.dylib" if sys.platform == "darwin" else "update.so"
        )
        subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c11",
                "-fPIC",
                "-ffp-contract=off",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(SOURCE),
                "-o",
                str(file),
                "-lm",
            ],
            check=True,
            timeout=90,
        )
        lib = ctypes.CDLL(str(file.resolve()))
        fn = lib.refine_codes
        fn.restype = ctypes.c_int64

        def array(dtype, ndim):
            return np.ctypeslib.ndpointer(
                dtype=dtype, ndim=ndim, flags=("C_CONTIGUOUS", "ALIGNED")
            )

        fn.argtypes = [ctypes.c_int] * 4 + [
            array(np.int32, 1),
            array(np.float32, 2),
            array(np.float32, 2),
            array(np.float32, 2),
            array(np.uint8, 2),
        ]
        yield fn


@dataclass(frozen=True)
class Covariance:
    gram: np.ndarray
    prior: np.ndarray
    order: np.ndarray

    @classmethod
    def prepare(cls, x, regularization=1.0):
        if (
            x.ndim != 2
            or not 1 <= len(x) <= 16384
            or not 64 <= x.shape[1] <= 4096
            or x.shape[1] % 64
            or not np.isfinite(x).all()
            or not 0 < regularization <= 100
        ):
            raise ValueError("Invalid activation covariance")
        x = np.ascontiguousarray(x, dtype=np.float32)
        h = np.ascontiguousarray(x.T @ x)
        energy = h.diagonal().copy()
        if not np.isfinite(h).all() or not energy.max() > 0:
            raise ArithmeticError("Zero or non-finite calibration inputs")
        prior = regularization * np.maximum(
            energy, max(1e-10, float(energy.mean()) * 0.02)
        )
        h[np.diag_indices_from(h)] += prior
        order = np.argsort(-energy, kind="stable").astype(np.int32)
        return cls(h, prior, order)

    def update(self, kernel, grid, original, *, x=None, target=None, passes=2):
        """Minimize prediction SSE plus diagonally damped distance to the BF16 weights.

        For a coordinate step d, the exact reduction is d*(2*g[j]-H[j,j]*d).
        Subtract d*H[j,:] from g after acceptance. The grid parameters stay fixed.
        """
        if (
            type(passes) is not int
            or not 1 <= passes <= 6
            or grid.bits not in (2, 3, 4)
        ):
            raise ValueError("Invalid rounding schedule")
        codes = np.ascontiguousarray(unpack(grid.codes, grid.bits))
        rows, width = codes.shape
        h = self.gram
        if (
            h.shape != (width, width)
            or self.order.shape != (width,)
            or self.prior.shape != (width,)
            or not 1 <= rows <= 8192
            or width > 4096
            or not codes.flags.writeable
            or not np.array_equal(np.sort(self.order), np.arange(width))
            or original.shape != codes.shape
            or not np.isfinite(original).all()
            or grid.scales.shape != (rows, width // 64)
            or not np.isfinite(h).all()
            or not np.isfinite(self.prior).all()
            or np.min(self.prior) <= 0
        ):
            raise ValueError("Geometry or activation statistics mismatch")
        approx = grid.decode()
        residual = original - approx
        if x is None and target is None:
            g = residual @ h
        elif (
            x is not None
            and target is not None
            and x.shape == (len(x), width)
            and target.shape == (len(x), rows)
            and len(x) > 0
        ):
            g = (target - x @ approx.T).T @ x + residual * self.prior
        else:
            raise ValueError("Incompatible fixed activation targets")
        g = np.require(g, dtype=np.float32, requirements=["C", "A", "W"])
        scales = np.ascontiguousarray(floats(grid.scales))
        count = kernel(
            rows, width, passes, (1 << grid.bits) - 1, self.order, h, g, scales, codes
        )
        if count < 0 or not np.isfinite(g).all():
            raise ArithmeticError(f"Invalid coordinate pass ({count})")
        return Grid(grid.bits, pack(codes, grid.bits), grid.scales, grid.offsets), int(
            count
        )


def feedback(
    kernel,
    matrix,
    x,
    code,
    *,
    covariance=None,
    regularization=1.0,
    passes=2,
    initial=None,
):
    """Update assignments on both input projections, then the live output projection."""
    g, u, d = matrix
    target = activate(x, g, u) @ d.T
    cov = covariance or Covariance.prepare(x, regularization)
    qg, qu, qd = initial or activation_grids(matrix, x, code)
    qg, cg = cov.update(kernel, qg, g, passes=passes)
    qu, cu = cov.update(kernel, qu, u, passes=passes)
    qg = refit(qg, x, x @ g.T)
    qu = refit(qu, x, x @ u.T)
    live = activate(x, qg.decode(), qu.decode())
    qu = qu.gain(intermediate_gain(live, qd.decode(), target, ridge=0.5))
    live = activate(x, qg.decode(), qu.decode())
    down_cov = Covariance.prepare(live, regularization)
    qd, cd = down_cov.update(kernel, qd, d, x=live, target=target, passes=passes)
    qd = refit(qd, live, target)
    return (qg, qu, qd), (cg, cu, cd)
