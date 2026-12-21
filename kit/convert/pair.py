"""Run the same direct-chat device workload on two separately verified bundles.

Defaults to one short smoke request per model. No user inputs, history or upload.
Use --temporary-local only with both weights on the same external drive.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT / "evals"), str(KIT / "nanoquant-mlx")]


def settings(args):
    flags = [
        "--load",
        args.load,
        "--mode",
        args.mode,
        "--context",
        "4096",
        "--slots",
        str(args.slots),
        "--prefill-order",
        "sorted-fp16",
        "--stream-embedding",
    ]
    if args.temporary_local:
        flags.append("--temporary-local")
    return flags


def execute(args):
    import q35_device as device
    from nanoquant_mlx.active_bundle import inspect_bundle

    if args.preview:
        print(json.dumps(device.preview(), indent=2))
        return
    if not args.baseline or not args.candidate or not args.out:
        raise ValueError("Supply --baseline, --candidate and a fresh --out folder")
    bundles = {
        "baseline": args.baseline.resolve(strict=True),
        "candidate": args.candidate.resolve(strict=True),
    }
    if len({p.stat().st_dev for p in bundles.values()}) != 1 or any(
        (p / ".qwen-conversion-pending").exists() for p in bundles.values()
    ):
        raise ValueError("Need both complete models on one volume")
    hashes = {k: inspect_bundle(v)[0]["sha256"] for k, v in bundles.items()}
    if len(set(hashes.values())) != 2:
        raise ValueError("Choose two different bundles")
    out = args.out.resolve()
    if (
        os.path.lexists(out)
        or args.out.is_symlink()
        or any(out.is_relative_to(p) for p in bundles.values())
    ):
        raise ValueError("Use a new report directory outside the model folders")
    out.mkdir(mode=0o700)
    reports = {}
    names = list(bundles)
    if args.reverse:
        names.reverse()
    for k in names:
        to = out / f"{k}.json"
        print(f"Running {k} · {args.mode}, {args.slots} slots per layer", flush=True)
        status = subprocess.run(
            [
                str(KIT / "qwen35-bench"),
                "--folder",
                str(bundles[k]),
                *settings(args),
                "--report",
                str(to),
            ],
            cwd=KIT,
            check=False,
        )
        if status.returncode:
            raise RuntimeError(
                "Stopped. Retain any saved failure reports. The next visit was not started."
            )
        r = device.validate(json.loads(to.read_bytes()))
        p = r["profile"]
        if (
            r["outcome"] != "ok"
            or r["mode"] != args.mode
            or r["machine"]["load"] != args.load
            or p["model_sha256"] != hashes[k]
            or p["slot_counts"] != [args.slots] * 40
            or p["context"] != 4096
            or not p["embedding_cache_bytes"]
            or p["prefill_order"] != "sorted-fp16"
            or bool(p["temporary_expert_bytes"]) != args.temporary_local
        ):
            raise ValueError("Observed settings or guard differed from request")
        reports[k] = r
    print(
        json.dumps(device.compare(reports["baseline"], reports["candidate"]), indent=2)
    )
    print(
        "Review baseline.json and candidate.json in the selected directory. No report was uploaded."
    )


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--preview",
        action="store_true",
        help="Show shareable fields without loading a model",
    )
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--mode", choices=("smoke", "standard", "sustained"), default="smoke"
    )
    p.add_argument("--load", choices=("desktop", "dedicated"), default="desktop")
    p.add_argument("--temporary-local", action="store_true")
    p.add_argument("--slots", type=int, choices=(8, 32, 56), default=8)
    p.add_argument("--reverse", action="store_true", help="Visit the candidate first")
    return p.parse_args(argv)


if __name__ == "__main__":
    try:
        os.umask(0o077)
        execute(parse(sys.argv[1:]))
    except (OSError, RuntimeError, ValueError) as e:
        raise SystemExit(f"Pair did not complete. {e}") from e
