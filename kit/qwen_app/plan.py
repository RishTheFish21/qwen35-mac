"""Portable chat choices, evaluated without loading any weight matrices."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

from . import rank

GIB = 1 << 30
KIT = Path(__file__).resolve().parents[1]
PROFILES = (*rank.BUILDS, "widegdn")
MODES = ("staged", "in-place")


def available(path):
    from convert import pack
    from nanoquant_mlx import active_bundle_policy as policy
    from refit import common
    from variants import PINS

    if path.is_symlink() or not path.is_dir():
        raise ValueError("Use the directory of the finished model")
    folder = path.resolve(strict=True)
    index = folder / "packed.json"
    if (
        any(
            os.path.lexists(folder / k)
            for k in (".qwen-conversion-pending", ".qwen-fit-pending")
        )
        or index.is_symlink()
        or not index.is_file()
        or not 0 < index.stat().st_size <= 1 << 20
    ):
        raise ValueError("A complete v2 text bundle with packed.json is required")
    expected = {**pack.catalog()["templates"], **PINS}
    expected.update({Path(k).stem: v for k, v in common.catalog()["templates"].items()})
    if set(expected) != set(PROFILES) or len(set(expected.values())) != len(PROFILES):
        raise ValueError("Different model catalog")
    raw = index.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    name = next((key for key, value in expected.items() if value == sha), None)
    if name is None:
        raise ValueError("Unrecognized model. Use a matching kit and model build.")
    data = json.loads(raw)
    for k, record in data["files"].items():
        f = folder / k
        if f.is_symlink() or not f.is_file() or f.stat().st_size != record["bytes"]:
            raise ValueError(f"Missing or incomplete model file {k}")
    shape = policy.Shape.from_folder(folder)
    if shape.key != data["sha256"] or shape.payload != data["payload"]:
        raise ValueError("Unmatched model manifest")
    return name, folder, shape


def forecasts(shape):
    from nanoquant_mlx import active_budget

    for mode in MODES:
        for kind in rank.WORKSPACES:
            standard = kind == "standard"
            current = replace(
                shape,
                temporary_local=mode == "staged",
                stream_embedding=True,
                prompt_order="sorted-fp16",
                prompt_span=8192 if standard else 2048,
                prefetch_prompt=standard,
            )
            estimate = current.estimate([8] * 40, 16384)
            yield {
                "workspace": kind,
                "storage": mode,
                "payload": shape.payload,
                "model": shape.key,
                "temporary": estimate["temporary_expert_bytes"],
                **active_budget.study_estimate(estimate["estimated_peak"]),
            }


def obstacles(row, state, stage_issue):
    out = []
    if not state["powered"]:
        out.append("connect power")
    if state["pressure"] != 1:
        out.append("memory pressure")
    if row["limit"] > min(state["ram"] * 7 // 10, 10 * GIB):
        out.append("physical memory")
    if state["headroom"] < row["min_headroom"]:
        out.append("memory headroom")
    if row["storage"] == "staged":
        if stage_issue:
            out.append("staging unavailable on this volume")
        if state["internal_free"] < row["temporary"] + 64 * GIB:
            out.append("internal staging space")
    return out


def layouts(profile, shape, folder, state):
    from nanoquant_mlx import active_local

    estimates = list(forecasts(shape))
    stage_issue = False
    size = estimates[0]["temporary"]
    if state["internal_free"] >= size + 64 * GIB:
        try:
            active_local.destination(folder, size)
        except (OSError, ValueError):
            stage_issue = True
    return [
        row | {"profile": profile, "blocked": obstacles(row, state, stage_issue)}
        for row in estimates
    ]


def choose(options, storage, kind, thinking):
    if (
        storage not in ("auto", *MODES)
        or kind not in ("auto", *rank.WORKSPACES)
        or thinking not in rank.BUDGETS.values()
    ):
        raise ValueError("Unknown launch settings")
    candidates = [
        r
        for r in options
        if not r["blocked"]
        and storage in ("auto", r["storage"])
        and kind in ("auto", r["workspace"])
    ]
    if not candidates:
        return None
    if len({row["model"] for row in candidates}) != 1:
        raise ValueError("Supply one model or choose a verified scorecard")
    best = min(
        candidates,
        key=lambda v: (
            MODES.index(v["storage"]),
            rank.WORKSPACES.index(v["workspace"]),
        ),
    )
    return best | {"thinking": thinking}


def measured(options, state, report, point):
    kind = rank.workspace(report)
    staged = {
        r["profile"]: r
        for r in options
        if r["workspace"] == kind and r["storage"] == "staged"
    }
    if not staged.keys() <= report["models"].keys():
        raise ValueError("A selected model has no measured results for this workspace")
    for profile, r in staged.items():
        m = report["models"][profile]
        if any(
            m[k] != r[k]
            for k in ("payload", "model", "limit", "temporary", "min_headroom")
        ):
            raise ValueError("Different model or deployment budget in scorecard")
    valid = [k for k, v in staged.items() if not v["blocked"]]
    ranked = rank.options(report, state | {"available": valid}, point)
    for row in ranked:
        if not row["blocked"]:
            return staged[row["profile"]] | {
                "thinking": row["thinking"],
                "correct": row["correct"],
                "out_of": row["out_of"],
                "weighted_score": row["score"],
                "mean_s": row["mean_s"],
            }
    return None


def arguments(folder, row):
    if (
        row["blocked"]
        or row["profile"] not in PROFILES
        or row["workspace"] not in rank.WORKSPACES
        or row["storage"] not in MODES
        or row["thinking"] not in rank.BUDGETS.values()
    ):
        raise ValueError("Unavailable selection")
    args = ["--folder", str(folder), "--stream-embedding"]
    if row["storage"] == "staged":
        args.append("--temporary-local")
    args += ["--prefill-order", "sorted-fp16"]
    if row["workspace"] == "standard":
        args += ["--prefetch-prompt", "--prompt-span", "8192"]
    else:
        args += ["--prompt-span", "2048"]
    return args + [
        "--slots",
        "8",
        "--context",
        "16384",
        "--max-tokens",
        "2048",
        "--think-tokens",
        str(row["thinking"]),
        "--effort",
        "low",
    ]


def validate(row, plan):
    rank.validate_plan(row | {"launch_headroom": row["min_headroom"]}, row, plan)
    if (
        plan["estimated_peak"] != row["forecast"]
        or plan["headroom"] < row["min_headroom"]
    ):
        raise ValueError("The live guard changed the memory plan")
