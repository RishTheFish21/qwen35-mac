"""CPU multiple-choice allocation under exact byte and integer work budgets.

The caller specifies a menu for each group. Penalty is a *proxy* for quality
loss. Work units must use a common scale across menus. No model I/O or MLX.
"""

from dataclasses import dataclass
from math import gcd, isfinite

import numpy as np


@dataclass(frozen=True)
class Option:
    key: str
    size: int
    work: int
    penalty: float

    def __post_init__(self):
        if (
            not isinstance(self.key, str)
            or not self.key
            or any(type(x) is not int or x < 0 for x in (self.size, self.work))
            or not isfinite(self.penalty)
            or self.penalty < 0
        ):
            raise ValueError("Invalid resource option")


@dataclass(frozen=True)
class Selection:
    options: tuple[Option, ...]
    size: int
    work: int
    penalty: float


class Frontier:
    """Minimize additive loss under two ceilings, breaking ties by work and bytes.

    Subtract each group's mandatory allocation, then divide byte increments by
    their GCD. States represent exact (work, extra bytes) totals. Predecessors
    occupy one byte per group per state. Oversized grids fail before allocation.
    """

    def __init__(self, menus, max_bytes, max_work, *, scratch_bytes=96 << 20):
        self.menus = tuple(tuple(row) for row in menus)
        if not self.menus or any(
            not 0 < len(row) <= 255 or len({o.key for o in row}) != len(row) for row in self.menus
        ):
            raise ValueError("Each group needs 1–255 distinct options")
        self.limit = max_bytes, max_work
        self._check(max_bytes, max_work)
        self.base = tuple(min(o.size for o in row) for row in self.menus)
        self.fixed = sum(self.base)
        if self.fixed > max_bytes:
            raise ValueError("The mandatory bytes alone exceed the budget")
        self.unit = gcd(*(o.size - b for b, row in zip(self.base, self.menus) for o in row)) or 1
        # A dense workload can have no streaming cost. Avoid an unused work axis.
        w = min(max_work, sum(max(o.work for o in row) for row in self.menus))
        b = min(max_bytes, sum(max(o.size for o in row) for row in self.menus))
        shape = (w + 1, (b - self.fixed) // self.unit + 1)
        # Two score planes, temporary sums, mask and predecessor planes.
        # Allow space for alignment and for a non-contiguous lookup in best().
        self.grid_bytes = shape[0] * shape[1] * (32 + len(self.menus))
        if not 0 < scratch_bytes <= 128 << 20 or self.grid_bytes > scratch_bytes:
            raise ValueError("Allocation grid too large. Use coarser work units or smaller menus")
        # Reuse every temporary over all choices. Allocating differently shaped
        # scratch arrays per row can leave hundreds of MiB in a platform allocator.
        self.paths = np.empty((len(self.menus), *shape), dtype=np.uint8)
        costs = np.full(shape, np.inf)
        current = np.empty_like(costs)
        scratch = np.empty_like(costs)
        mask = np.empty(shape, dtype=np.bool_)
        costs[0, 0] = 0.0
        max_x = max_y = 0
        for base, row, how in zip(self.base, self.menus, self.paths, strict=True):
            current.fill(np.inf)
            how.fill(255)
            for k, o in enumerate(row):
                x, y = (o.size - base) // self.unit, o.work
                nx, ny = min(max_x + 1, shape[1] - x), min(max_y + 1, shape[0] - y)
                if nx <= 0 or ny <= 0:
                    continue
                score = scratch[:ny, :nx]
                np.add(costs[:ny, :nx], o.penalty, out=score)
                target = current[y : y + ny, x : x + nx]
                lower = mask[:ny, :nx]
                np.less(score, target, out=lower)
                np.copyto(target, score, where=lower)
                np.copyto(how[y : y + ny, x : x + nx], k, where=lower)
            costs, current = current, costs
            max_x = min(max_x + (max(o.size for o in row) - base) // self.unit, shape[1] - 1)
            max_y = min(max_y + max(o.work for o in row), shape[0] - 1)
        self.costs = costs

    def _check(self, size, work):
        if any(
            type(x) is not int or x < 0 or x > bound for x, bound in zip((size, work), self.limit)
        ):
            raise ValueError("Budget must be an integer within the planning grid")

    def best(self, size, work):
        """Return None when no combination meets the requested ceilings."""
        self._check(size, work)
        if size < self.fixed:
            return None
        costs = self.costs[: work + 1, : (size - self.fixed) // self.unit + 1]
        y, x = map(int, np.unravel_index(costs.argmin(), costs.shape))
        loss = float(costs[y, x])
        if not isfinite(loss):
            return None
        used, charge = self.fixed + x * self.unit, y
        out = []
        for row, how, base in zip(reversed(self.menus), reversed(self.paths), reversed(self.base)):
            o = row[int(how[y, x])]
            x -= (o.size - base) // self.unit
            y -= o.work
            out.append(o)
        if x or y or sum(o.size for o in out) != used or sum(o.work for o in out) != charge:
            raise ArithmeticError("Corrupt allocation path")
        return Selection(tuple(reversed(out)), used, charge, loss)
