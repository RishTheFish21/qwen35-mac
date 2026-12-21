"""Select packed expert projections under an exact storage ceiling.

One decision is a complete gate/up/down triplet. Its measured error includes
interactions across all three operators. Prune inferior triplets before the
shared byte-budget optimizer sees them. No evaluation input is required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .joint import Frontier, Option

AFFINE = ("sign", "a1", "a2", "a3", "a4", "a5")
FACTORS = ("n_sub", "n_binary", "n_two", "n_three")
CHOICES = AFFINE + FACTORS


@dataclass(frozen=True)
class Triplet:
    kinds: tuple[str, str, str]
    nbytes: int
    error: float

    def __post_init__(self):
        if (
            len(self.kinds) != 3
            or any(k not in CHOICES for k in self.kinds)
            or type(self.nbytes) is not int
            or self.nbytes <= 0
            or not math.isfinite(self.error)
            or self.error < 0
        ):
            raise ValueError("Invalid expert candidate")

    @property
    def factors(self):
        return sum(k in FACTORS for k in self.kinds)

    @property
    def key(self):
        return "/".join(self.kinds)


def efficient(menu, method):
    """Drop dominated candidates. Break exact ties in favor of fewer factorizations."""
    if method not in ("direct", "hybrid", "factors"):
        raise ValueError("Unknown method")
    by_bytes = {}
    for opt in menu:
        if (method == "direct" and opt.factors) or (
            method == "factors" and opt.factors != 3
        ):
            continue
        old = by_bytes.get(opt.nbytes)
        if old is None or (opt.error, opt.factors, opt.key) < (
            old.error,
            old.factors,
            old.key,
        ):
            by_bytes[opt.nbytes] = opt
    kept = []
    best = math.inf
    for _, item in sorted(by_bytes.items()):
        if item.error < best:
            kept.append(Option(item.key, item.nbytes, 0, item.error))
            best = item.error
    return kept


def allocate(rows, ceilings, method):
    """Return the minimum aggregate calibration cost at each feasible byte limit."""
    if (
        not rows
        or not ceilings
        or any(type(cap) is not int or cap <= 0 for cap in ceilings)
    ):
        raise ValueError("Provide expert options and positive integer byte limits")
    menus = [efficient(menu, method) for menu in rows]
    if any(not menu for menu in menus):
        return {}
    minimum = sum(menu[0].size for menu in menus)
    if max(ceilings) < minimum:
        return {}
    frontier = Frontier(menus, max(ceilings), 0)
    result = {}
    for cap in ceilings:
        answer = frontier.best(cap, 0)
        if answer is not None:
            plan = [item.key.split("/") for item in answer.options]
            result[cap] = {
                "plan": plan,
                "bytes": answer.size,
                "fit_error": answer.penalty,
                "factor_projections": sum(k in FACTORS for p in plan for k in p),
            }
    return result


def forward(x, operators, plan):
    """Execute the selected triplet directly on its packed tensors."""
    from mlx import nn

    if len(operators) != 3 or len(plan) != 3:
        raise ValueError("An expert needs three projections")
    g, u, d = (options[key] for options, key in zip(operators, plan, strict=True))
    return d(nn.silu(g(x)) * u(x))


def bounded(rows, ceilings, max_factors):
    """Exact cost at byte and extra product ceilings, using separate per-count fronts.

    A binary factor pair requires one more matrix multiplication than the
    corresponding direct format. This count is a proxy to screen timings.
    """
    if not rows or not ceilings or any(type(v) is not int or v <= 0 for v in ceilings):
        raise ValueError("Empty expert menu or invalid byte cap")
    if type(max_factors) is not int or not 0 <= max_factors <= 3 * len(rows):
        raise ValueError("Bad extra product limit")
    menus = []
    for row in rows:
        options = []
        for count in range(min(3, max_factors) + 1):
            # A candidate dominated in size and error can still win at lower work.
            section = [t for t in row if t.factors == count]
            for opt in efficient(section, "hybrid"):
                options.append(Option(opt.key, opt.size, count, opt.penalty))
        if not options:
            return {}
        menus.append(options)
    if sum(min(o.size for o in opts) for opts in menus) > max(ceilings):
        return {}
    frontier = Frontier(menus, max(ceilings), max_factors)
    answers = {}
    for cap in ceilings:
        points = []
        previous = math.inf
        for limit in range(max_factors + 1):
            best = frontier.best(cap, limit)
            if best is not None and best.penalty < previous:
                previous = best.penalty
                points.append(
                    {
                        "plan": [opt.key.split("/") for opt in best.options],
                        "bytes": best.size,
                        "fit_error": best.penalty,
                        "factor_projections": best.work,
                    }
                )
        if points:
            answers[cap] = points
    return answers


def compromise(points, fraction=0.75):
    """Fewest extra products capturing a given fraction of the fitted benefit."""
    if not points or not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Expected options and a fraction between 0 and 1")
    direct = points[0]["fit_error"]
    benefit = direct - points[-1]["fit_error"]
    required = fraction * benefit
    for p in points:
        if direct - p["fit_error"] >= required:
            return p
    raise ValueError("Nonfinite cost frontier")
