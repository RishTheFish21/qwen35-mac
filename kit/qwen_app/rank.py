"""Shared deployment scoring and live plan checks. No system access."""

from __future__ import annotations

import math
from statistics import median

GIB = 1 << 30

BUILDS = ("community", "balanced", "dense6", "c6", "mixed6", "fitted6")

BUDGETS = {"long": 2048, "short": 512}

DEADLINES = ("15", "30", "60", "180", "300")

POINTS = (*DEADLINES, "cap")

TOTAL = 672

N = 116

RUNTIME = "v2g"

SMALL_STUDY = "v2g-low-memory-v1"

WORKSPACES = ("standard", "small")

SCOPE = (
    "Development comparison of 116 tasks on one 24 GB M5 Air. Each domain has equal weight. "
    "Timing starts with a loaded model. A time target does not interrupt a reply."
)


def workspace(result):
    if result.get("study") == SMALL_STUDY:
        return "small"
    if "study" not in result:
        return "standard"
    raise ValueError("Unrecognized service study")


def verified(result):
    workspace(result)
    if (
        set(result["models"]) != set(BUILDS)
        or set(result["fixed"]) != set(POINTS)
        or any(set(o) != set(BUILDS) for o in result["fixed"].values())
        or len({v["model"] for v in result["models"].values()}) != len(BUILDS)
    ):
        raise ValueError("Need the complete six-model service comparison")
    seen = set()
    for name, model in result["models"].items():
        if (
            len(model["visits"]) != 4
            or not 0 < model["temporary"] < model["payload"]
            or len(model["startup_s"]) != 4
            or not all(math.isfinite(t) and t > 0 for t in model["startup_s"])
            or not 0
            < max(model["peak_footprint"], model["peak_resident"])
            <= model["limit"]
            < model["min_headroom"]
            or any(set(result["fixed"][pt][name]) != set(BUDGETS) for pt in POINTS)
        ):
            raise ValueError("Mismatched service profile or limits")
        seen.update(model["visits"])
        for mode in BUDGETS:
            previous = raw = 0
            full = result["fixed"]["cap"][name][mode]
            for pt in POINTS:
                row = result["fixed"][pt][name][mode]
                w, t = row["weighted_hits"], row["correct"]
                if (
                    type(w) is not int
                    or type(t) is not int
                    or not previous <= w <= TOTAL
                    or not raw <= t <= N
                    or row["weight"] != TOTAL
                    or not 4 * t <= w <= 8 * t
                    or not 4 * (N - t) <= TOTAL - w <= 8 * (N - t)
                    or row["weighted_elapsed"] != full["weighted_elapsed"]
                    or not math.isfinite(row["weighted_elapsed"])
                    or row["weighted_elapsed"] <= 0
                ):
                    raise ValueError("Incomplete or inconsistent paired counts")
                previous, raw = w, t
    if len(seen) != 24:
        raise ValueError("Missing or repeated service visit")
    return result


def options(result, state, point="cap", maximum=None):
    verified(result)
    if (
        point not in POINTS
        or maximum is not None
        and (type(maximum) is not int or maximum <= 0)
    ):
        raise ValueError("Invalid time or storage target")
    out = []
    for name, meta in result["models"].items():
        blocked = []
        if name not in state["available"]:
            blocked.append("missing or different bundle")
        if not state["powered"]:
            blocked.append("connect power")
        if state["pressure"] != 1:
            blocked.append("memory pressure")
        if state["ram"] * 7 // 10 < meta["limit"]:
            blocked.append("physical memory")
        if state["headroom"] < meta["min_headroom"]:
            blocked.append("memory headroom")
        if state["internal_free"] < meta["temporary"] + 64 * GIB:
            blocked.append("internal staging space")
        if maximum is not None and meta["payload"] > maximum:
            blocked.append("model size")
        for mode, tokens in BUDGETS.items():
            row = result["fixed"][point][name][mode]
            out.append(
                {
                    "profile": name,
                    "workspace": workspace(result),
                    "thinking": tokens,
                    "payload": meta["payload"],
                    "temporary": meta["temporary"],
                    "launch_headroom": meta["min_headroom"],
                    "peak_footprint": meta["peak_footprint"],
                    "peak_resident": meta["peak_resident"],
                    "startup_s": median(meta["startup_s"]),
                    "correct": row["correct"],
                    "out_of": N,
                    "score": row["weighted_hits"] / TOTAL,
                    "mean_s": row["weighted_elapsed"] / TOTAL,
                    "blocked": blocked,
                }
            )
    return sorted(
        out,
        key=lambda x: (
            bool(x["blocked"]),
            -x["score"],
            x["mean_s"],
            x["payload"],
            x["profile"],
            -x["thinking"],
        ),
    )


def validate_plan(row, model, plan):
    if row["workspace"] not in WORKSPACES:
        raise ValueError("Unknown workspace")
    small = row["workspace"] == "small"
    expected = {
        "context": 16384,
        "model_sha256": model["model"],
        "payload": row["payload"],
        "temporary_expert_bytes": row["temporary"],
        "reasoning_effort": "low",
        "reasoning_tokens": row["thinking"],
        "prefill_order": "sorted-fp16",
        "prompt_span": 2048 if small else 8192,
        "prefetch_prompt": not small,
        "stream_embedding": True,
        "layer_slots": [8] * 40,
        "storage": "bundle-v2",
        "min_headroom": row["launch_headroom"],
        "guard": model["limit"],
    }
    if any(
        type(plan.get(k)) is not type(v) or plan[k] != v for k, v in expected.items()
    ):
        raise ValueError("The live launch no longer matches its measured settings")
