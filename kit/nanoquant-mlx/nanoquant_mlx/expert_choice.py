"""Use calibration route frequencies to choose a bounded set of resident experts."""

import hashlib
import json
import math

import numpy as np


def choose(counts, top_k, release, penalty=1.5):
    """Minimize estimated disk requests, including a per-layer access cost.

    A ticket is one expert's three code matrices. All experts use the same
    number of bytes. Within a layer keep the most frequent experts first.
    The dynamic program chooses how many to keep in each layer. The penalty
    is expressed in equivalent additional expert reads per streamed layer.
    """
    a = np.asarray(counts)
    if (
        a.ndim != 2
        or min(a.shape) < 1
        or a.dtype.kind not in "iu"
        or np.any(a < 0)
        or np.any(a > 2**31 - 1)
        or not 1 <= top_k <= a.shape[1]
        or not 0 <= release <= a.size
        or not math.isfinite(penalty)
        or penalty < 0
    ):
        raise ValueError("Invalid routing counts or budget")
    layers, n = a.shape
    totals = a.sum(axis=1, dtype=np.int64)
    if (
        np.any(totals != totals[0])
        or totals[0] == 0
        or totals[0] % top_k
        or a.max() > totals[0] // top_k
    ):
        raise ValueError("Inconsistent number of routed examples")
    if release == 0:
        return {}
    positions = totals[0] // top_k
    width = 8 if n % 8 == 0 and n >= 64 else 1
    need = math.ceil(release / width)
    unit = n // width
    costs = np.full(need + 1, np.inf)
    costs[0] = 0.0
    choices = []
    for row in a:
        mass = np.sort(row).reshape(unit, width).sum(axis=1)
        rate = np.cumsum(mass) / positions
        best = costs.copy()
        pick = np.zeros(need + 1, dtype=np.int32)
        for k in range(1, min(unit, need) + 1):
            score = costs[:-k] + rate[k - 1] + penalty
            improves = score < best[k:]
            best[k:][improves] = score[improves]
            pick[k:][improves] = k
        costs = best
        choices.append(pick)
    kept = {}
    remain = need
    for i in reversed(range(layers)):
        k = int(choices[i][remain])
        if k:
            kept[i] = sorted(np.argsort(a[i], kind="stable")[k * width :].tolist())
            remain -= k
    if remain != 0 or sum(n - len(v) for v in kept.values()) != need * width:
        raise ArithmeticError("Budget backtracking failed")
    return dict(sorted(kept.items()))


def counts_for(path, config):
    with (path / "expert-usage.json").open() as f:
        profile = json.load(f)
    with (path / "build.json").open("rb") as f:
        if profile["source"] != hashlib.file_digest(f, "sha256").hexdigest():
            raise ValueError("Expert counts belong to a different checkpoint")
    counts = profile["counts"]
    if len(counts) != config.num_hidden_layers or any(len(v) != config.num_experts for v in counts):
        raise ValueError("Routing table and model geometry differ")
    return counts


def plan(path, config, release, penalty=1.5):
    return choose(counts_for(path, config), config.top_k_experts, release, penalty)


def resolve_rows(rows, counts, *, experts=128):
    """Pin the initial row IDs for a whole-row capacity vector."""
    if len(counts) != len(rows) or any(len(c) != experts for c in counts):
        raise ValueError("Cache geometry differs from routing metadata")
    choose(counts, 8, 0)
    plan = {}
    for i, k in enumerate(rows):
        if type(k) is not int or not 0 <= k <= experts:
            raise ValueError("Invalid row capacity")
        if k < experts:
            plan[i] = sorted(np.argsort(counts[i], kind="stable")[experts - k :].tolist())
    return plan


def mixed_placement(config, size, rows, counts, budget, *, tile=8):
    """Resolve a mixed-bank allocation, keeping all two-bit banks resident.

    A full bank uses the native projection. Only partially retained three-bit
    banks need an ActiveExperts reader. Ties match the development trace replay.
    """
    n = config["num_hidden_layers"]
    experts = config["num_experts"]
    high = config["nq_high_layers"]
    if (
        not config.get("nq_nested")
        or config.get("nq_high_experts") is not None
        or experts != 128
        or config["top_k_experts"] != 8
        or len(rows) != n
        or len(counts) != n
        or not 0 < len(high) < n
        or any(type(i) is not int or not 0 <= i < n for i in high)
        or sorted(set(high)) != high
        or type(budget) is not int
        or budget <= 0
    ):
        raise ValueError("Invalid mixed-bank settings")
    bits = 3 * config["hidden_size"] * config["moe_intermediate_size"] * 3
    if bits <= 0 or bits % 8:
        raise ValueError("Invalid three-bit row size")
    if tile not in (1, 8):
        raise ValueError("Expected whole rows or eight-row tiles")
    table = resolve_rows(rows, counts, experts=experts)
    for i, k in enumerate(rows):
        if k % tile or (i not in high and k != experts):
            raise ValueError("Invalid resident count for mixed bank")
    released = sum(experts - k for k in rows) * (bits // 8)
    if not 0 < size - released <= budget:
        raise ValueError("Mixed allocation exceeds its retained budget")
    return table, size - released


def compact_bank(count, resident, indices, refresh=(), *, slots=False):
    """Pack prefill rows in hot-then-cold order, with a complete inverse.

    Slot caches can keep an untouched hot row without copying it into the
    temporary bank. A contiguous cache needs every row of the next hot set.
    Both paths read exactly the cold union of requests and new admissions.
    """
    ids = np.asarray(indices)
    hot = set(resident)
    if (
        type(count) is not int
        or not 0 < count <= 65536
        or len(hot) != len(resident)
        or ids.ndim < 2
        or not ids.size
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= count
        or len(set(refresh)) != len(refresh)
        or len(refresh) not in (0, len(hot))
        or any(type(i) is not int or not 0 <= i < count for i in (*resident, *refresh))
    ):
        raise ValueError("Invalid prefill routes or cache")
    used = set(ids.ravel().tolist())
    needed = used.union(refresh)
    kept = [i for i in resident if i in (used if slots else needed)]
    cold = sorted(needed - hot)
    order = kept + cold
    inverse = np.full(count, -1, dtype=np.int32)
    inverse[order] = np.arange(len(order), dtype=np.int32)
    return kept, cold, inverse[ids]


def from_prompt(prior, position_ids, keep, strength):
    """Combine the fixed calibration distribution with just this prefill chunk."""
    a = np.asarray(prior)
    routes = np.asarray(position_ids)
    if (
        a.ndim != 1
        or a.dtype.kind not in "iu"
        or not 0 < keep < len(a)
        or np.any(a < 0)
        or np.any(a > 2**31 - 1)
        or a.sum() <= 0
        or routes.ndim < 2
        or routes.size == 0
        or routes.dtype.kind not in "iu"
        or np.any(routes < 0)
        or np.any(routes >= len(a))
        or routes.shape[-1] > len(a)
        or not math.isfinite(strength)
        or strength < 0
    ):
        raise ValueError("Invalid expert routing observations")
    observations = np.bincount(routes.astype(np.int64).ravel(), minlength=len(a))
    expected = a * (float(strength) * routes.shape[-1] / a.sum())
    order = np.argsort(expected + observations, kind="stable")
    return tuple(sorted(order[-keep:].tolist()))


def precision_cost(rows, count, keep):
    """Savings from each expert kept at two bits, after paying for the route map."""
    if (
        type(count) is not int
        or count <= 0
        or not isinstance(keep, list)
        or len(keep) != len(rows)
        or not rows
    ):
        raise ValueError("Invalid expert allocation dimensions")
    savings = 0
    for index, (meta, ids) in enumerate(zip(rows, keep)):
        if (
            meta["index"] != index
            or type(meta["savings"]) is not int
            or meta["savings"] <= 0
            or meta["savings"] % count
            or not isinstance(ids, list)
            or any(type(k) is not int or not 0 <= k < count for k in ids)
            or sorted(set(ids)) != ids
        ):
            raise ValueError(f"Invalid precision allocation in layer {index}")
        savings += (count - len(ids)) * (meta["savings"] // count)
    return savings - len(rows) * count * 4


class Reuse:
    """Choose which just-read rows can profitably replace retained rows.

    Every admission uses a completed request. No look-ahead or extra weight
    reads are needed. A positive margin avoids spending copies on ties.
    """

    def __init__(self, prior, keep, strength, gain, margin, decay=1.0, *, decay_prompt=False):
        a = np.asarray(prior, dtype=np.float64)
        if (
            a.ndim != 1
            or not np.isfinite(a).all()
            or np.any(a < 0)
            or a.sum() <= 0
            or not 0 < len(keep) < len(a)
            or len(set(keep)) != len(keep)
            or any(type(i) is not int or not 0 <= i < len(a) for i in keep)
            or not 0 < gain <= 64
            or not 0 <= margin <= 128
            or not 0 < decay <= 1
            or not math.isfinite(strength)
            or strength < 0
        ):
            raise ValueError("Invalid online expert policy")
        self.prior = a / a.sum() * strength
        self.gain = gain
        self.margin = margin
        self.decay = decay
        self.decay_prompt = decay_prompt
        self.begin(None, keep)

    def begin(self, indices, keep):
        self.resident = set(keep)
        self.recent = np.zeros_like(self.prior)
        if indices is None:
            self.fixed = self.prior * 8
        else:
            routes = np.asarray(indices, dtype=np.int64)
            if (
                routes.ndim < 2
                or routes.size < 1
                or routes.min() < 0
                or routes.max() >= len(self.prior)
            ):
                raise ValueError("Invalid prefill routes")
            self.fixed = self.prior * routes.shape[-1] + np.bincount(
                routes.ravel(), minlength=len(self.prior)
            )

    def observe(self, request, cold):
        if self.decay != 1.0:
            self.recent *= self.decay
            if self.decay_prompt:
                self.fixed *= self.decay
        for i in request:
            self.recent[i] += self.gain
        if not cold:
            return []
        scores = self.fixed + self.recent
        # Small sets of available slots. Break ties by the original ID.
        victims = sorted(self.resident, key=lambda k: (scores[k], k))
        available = sorted(cold, key=lambda k: (scores[k], k), reverse=True)
        result = []
        for old, new in zip(victims, available):
            if scores[new] <= scores[old] + self.margin:
                break
            self.resident.remove(old)
            self.resident.add(new)
            result.append((old, new))
        return result


def choose_curve(counts, scores, release, penalty=0.75):
    """Allocate eight-row tiles using prompt-conditioned miss curves.

    Each score is the learned number of missed rows per generated step for
    a given layer and tile count. An entirely resident layer has no charge.
    The initial expert IDs within each layer still come from calibration.
    """
    a = np.asarray(counts)
    profile = np.asarray(scores, dtype=np.float64)
    if (
        a.ndim != 2
        or a.shape[1] % 8
        or min(a.shape) < 1
        or a.dtype.kind not in "iu"
        or profile.shape != (a.shape[0], 1 + a.shape[1] // 8)
        or not np.isfinite(profile).all()
        or np.any(profile < 0)
        or np.any(profile > 32)
        or np.any(profile[:, -1] != 0)
        or not math.isfinite(penalty)
        or penalty < 0
        or type(release) is not int
        or not 0 <= release <= a.size
    ):
        raise ValueError("Invalid learned expert cost table")
    choose(a, 8, 0)
    tiles = a.shape[1] // 8
    budget = (a.size - release) // 8
    costs = np.full(budget + 1, np.inf)
    costs[0] = 0
    paths = []
    for row in profile:
        current = np.full_like(costs, np.inf)
        selection = np.zeros_like(costs, dtype=np.int32)
        for count in range(min(tiles, budget) + 1):
            score = costs[: budget + 1 - count] + row[count] + (0 if count == tiles else penalty)
            better = score < current[count:]
            current[count:][better] = score[better]
            selection[count:][better] = count
        paths.append(selection)
        costs = current
    left = budget
    plan = {}
    for i in reversed(range(len(a))):
        n = int(paths[i][left])
        if n != tiles:
            plan[i] = sorted(np.argsort(a[i], kind="stable")[a.shape[1] - n * 8 :].tolist())
        left -= n
    if left or sum(a.shape[1] - len(v) for v in plan.values()) != a.size - budget * 8:
        raise ArithmeticError("Invalid resident budget reconstruction")
    return dict(sorted(plan.items()))


def curve_file(path):
    """Reject metadata from another checkpoint, trace layout or policy."""
    meta = json.loads((path / "expert-curve.json").read_text())
    if (
        meta["version"] != 1
        or meta["strength"] != 4
        or meta["gain"] != 4
        or meta["margin"] != 0
        or meta["decay"] != 1.0
    ):
        raise ValueError("Unrecognized placement settings")
    for name in ("build.json", "expert-usage.json"):
        with (path / name).open("rb") as f:
            if meta["source"][name] != hashlib.file_digest(f, "sha256").hexdigest():
                raise ValueError("Different expert usage or checkpoint")
    return meta["costs"]
