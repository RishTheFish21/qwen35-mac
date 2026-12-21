"""Strict, text-free public report fields for a 16K chat service check."""

from __future__ import annotations

import json
import math
from pathlib import Path

import q35_device as device
from qwen_app import plan, rank

VERSION = "q35-chat-check-v1"
OUTCOMES = ("ok", "memory", "storage", "pressure", "power", "timeout", "incomplete")
ROOT = (
    "version",
    "kit",
    "profile",
    "machine",
    "workspace",
    "storage",
    "outcome",
    "metrics",
)
METRICS = (
    "startup_s",
    "idle_s",
    "footprint",
    "resident",
    "pressure",
    "swap_growth",
    "reset",
    "reasoning",
    "direct",
)
PAIR = ("reused", "reasoning_tokens", "first_s", "correct")


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Duplicate result fields")
    return d


def duration(value):
    return type(value) in (float, int) and 0 < value <= 1800 and math.isfinite(value)


def check_pair(pair, thinking):
    device.exact(pair, PAIR)
    if any(type(v) is not list or len(v) != 2 for v in pair.values()):
        raise ValueError("A conversation must have two turns")
    if (
        not all(type(v) is int and 0 <= v <= 16384 for v in pair["reused"])
        or pair["reused"][0] != 0
        or (pair["reused"][1] == 0) is not thinking
        or not all(
            type(v) is int and 0 <= v <= (2048 if thinking else 0)
            for v in pair["reasoning_tokens"]
        )
        or not all(type(v) is bool for v in pair["correct"])
        or not all(duration(v) for v in pair["first_s"])
    ):
        raise ValueError("Unexpected prefix, output or latency data")


def validate(record, kit):
    device.exact(record, ROOT)
    if (
        record["version"] != VERSION
        or not device.hash64(kit)
        or record["kit"] != kit
        or record["profile"] not in plan.PROFILES
        or record["workspace"] not in rank.WORKSPACES
        or record["storage"] not in plan.MODES
        or record["outcome"] not in OUTCOMES
    ):
        raise ValueError("Unknown kit, profile or session status")
    m = record["machine"]
    device.validate(
        {
            "format": device.FORMAT,
            "mode": "smoke",
            "outcome": "unavailable",
            "machine": m,
            "profile": None,
            "sensors": None,
            "load_s": None,
            "session_s": None,
            "turns": [],
        }
    )
    result = record["metrics"]
    if record["outcome"] != "ok":
        if result is not None:
            raise ValueError("No scores on incomplete sessions")
        return record
    device.exact(result, METRICS)
    if (
        not m["ac"]
        or result["reset"] is not True
        or not duration(result["startup_s"])
        or not duration(result["idle_s"])
        or not 58 <= result["idle_s"] <= 105
        or type(result["pressure"]) is not int
        or result["pressure"] != 1
        or type(result["swap_growth"]) is not int
        or result["swap_growth"]
        or not all(
            type(v) is int and 0 < v <= min(m["memory_bytes"] * 7 // 10, 10 << 30)
            for v in (result["footprint"], result["resident"])
        )
    ):
        raise ValueError("Unhealthy or inconsistent chat observation")
    check_pair(result["reasoning"], True)
    check_pair(result["direct"], False)
    return record


def load(path, kit):
    if (
        not isinstance(path, Path)
        or path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= 16384
    ):
        raise ValueError("Use a small, regular JSON report")
    return validate(json.loads(path.read_bytes(), object_pairs_hook=unique), kit)


def view(record, kit):
    validate(record, kit)
    columns = ("profile", "outcome", "workspace", "storage", "machine")
    out = {k: record[k] for k in columns}
    if record["outcome"] == "ok":
        result = record["metrics"]
        out.update(
            startup_s=round(result["startup_s"], 2),
            idle_s=round(result["idle_s"], 2),
            observed_footprint_gib=round(result["footprint"] / rank.GIB, 3),
            observed_resident_gib=round(result["resident"] / rank.GIB, 3),
            checks_passed=sum(
                sum(result[k]["correct"]) for k in ("reasoning", "direct")
            ),
            checks_attempted=4,
            direct_reuse=result["direct"]["reused"][1],
        )
    return out


def compare(a, b, kit):
    validate(a, kit)
    validate(b, kit)
    if any(a[k] != b[k] for k in ("workspace", "storage", "machine")):
        raise ValueError(
            "Use the same device conditions, storage policy and prompt workspace"
        )
    if a["outcome"] != "ok" or b["outcome"] != "ok":
        raise ValueError("Retain unsuccessful reports separately")
    result = {
        "ordered_profiles": [a["profile"], b["profile"]],
        "scope": "Second minus first on the same fixed workload. Check that both reports come from the same physical machine. Four arithmetic checks are a smoke test only.",
    }
    for k in ("footprint", "resident", "startup_s"):
        result[k] = b["metrics"][k] - a["metrics"][k]
    return result
