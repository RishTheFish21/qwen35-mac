"""Check 16K local chat with four built-in turns. Save no paths or conversation text."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT), str(KIT / "evals"), str(KIT / "nanoquant-mlx")]

import q35_community as hardware
from q35_trials import atomic
from qwen_app import plan, rank
from volunteer import client, report


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preview", action="store_true", help="List shareable fields")
    actions.add_argument(
        "--inspect",
        nargs="+",
        type=Path,
        help="Read or compare one or two existing reports",
    )
    actions.add_argument(
        "--folder",
        action="append",
        type=Path,
        help="Select one or two finished bundles in visit order",
    )
    p.add_argument("--out", type=Path, help="Fresh report directory")
    p.add_argument("--load", choices=("desktop", "dedicated"), default="desktop")
    p.add_argument("--workspace", choices=rank.WORKSPACES, default="small")
    p.add_argument("--storage", choices=plan.MODES, default="staged")
    a = p.parse_args(argv)
    if bool(a.folder) != bool(a.out) or len(a.folder or a.inspect or []) > 2:
        p.error(
            "Supply one or two model folders and a fresh --out, or inspect one or two reports"
        )
    return a


def run(a, folder, name, kit_id):
    m = hardware.machine(folder, a.load)
    r = {
        "version": report.VERSION,
        "kit": kit_id,
        "profile": name,
        "machine": m,
        "workspace": a.workspace,
        "storage": a.storage,
        "outcome": "incomplete",
        "metrics": None,
    }
    try:
        cmd = [
            str(KIT / "qwen35-chat"),
            "--folder",
            str(folder),
            "--storage",
            a.storage,
            "--workspace",
            a.workspace,
        ]
        data = client.plan(cmd)
        if not data["selected"]:
            reasons = data["options"][0]["blocked"]
            state = data["conditions"]
            if not m["ac"] or not state["powered"]:
                r["outcome"] = "power"
            elif state["pressure"] != 1:
                r["outcome"] = "pressure"
            elif any(k in reasons for k in ("physical memory", "memory headroom")):
                r["outcome"] = "memory"
            else:
                r["outcome"] = "storage"
        else:
            result = client.session(KIT, folder, a.workspace, a.storage)
            if (
                result["profile"] != name
                or result["model"] != data["selected"]["model"]
                or result["workspace"] != a.workspace
                or result["storage"] != a.storage
            ):
                raise ValueError("Different live configuration")
            r["metrics"] = {k: result[k] for k in report.METRICS}
            r["outcome"] = "ok"
            report.validate(r, kit_id)
    except (TimeoutError, subprocess.TimeoutExpired):
        r.update(outcome="timeout", metrics=None)
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        RuntimeError,
        OSError,
        subprocess.SubprocessError,
    ):
        r.update(outcome="incomplete", metrics=None)
    return report.validate(r, kit_id)


def main(argv):
    os.umask(0o077)
    a = parse(argv)
    if a.preview:
        print(
            json.dumps(
                {
                    "summary": __doc__,
                    "fields": report.ROOT,
                    "machine": hardware.device.HOST,
                    "metrics": report.METRICS,
                    "per_pair": report.PAIR,
                    "outcomes": report.OUTCOMES,
                },
                indent=2,
            )
        )
        return
    kit_id = hashlib.sha256((KIT / "SHA256SUMS").read_bytes()).hexdigest()
    if a.inspect:
        reports = [report.load(p, kit_id) for p in a.inspect]
    else:
        entries = [plan.available(p.expanduser())[:2] for p in a.folder]
        out = a.out.expanduser()
        if os.path.lexists(out) or out.name in ("", ".", ".."):
            raise FileExistsError("Choose a fresh report directory")
        out = out.parent.resolve(strict=True) / out.name
        if any(out.is_relative_to(d) for _, d in entries):
            raise ValueError("Keep reports outside model bundles")
        out.mkdir(mode=0o700)
        reports = []
        for i, (name, folder) in enumerate(entries, 1):
            print(
                f"Checking {name} in the {a.workspace} workspace with {a.storage} expert reads. Wait for the 60-second idle exit.",
                flush=True,
            )
            record = run(a, folder, name, kit_id)
            path = out / f"visit-{i}.json"
            atomic(path, record)
            reports.append(report.load(path, kit_id))
            print(f"Saved {path.name} locally. Nothing is uploaded.", flush=True)
            if record["outcome"] != "ok":
                break
    for r in reports:
        print(json.dumps(report.view(r, kit_id), indent=2))
    if len(reports) == 2 and all(r["outcome"] == "ok" for r in reports):
        print(json.dumps(report.compare(*reports, kit_id), indent=2))
    if not a.inspect and any(r["outcome"] != "ok" for r in reports):
        raise RuntimeError(
            "A session failed. Keep the report. No further model will be started."
        )


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, ImportError) as e:
        raise SystemExit(f"Chat check unavailable. {e}") from e
