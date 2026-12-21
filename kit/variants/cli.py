"""Build a verified 3/3/4 Qwen profile from local data on an APFS volume."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
LIB = KIT if (KIT / "nanoquant-mlx").is_dir() else KIT.parent
sys.path[:0] = [str(KIT), str(LIB / "nanoquant-mlx")]

from variants import PINS, assembly

GIB = 1 << 30
LIMIT = 3 * GIB
HEADROOM = 6 * GIB
TIMEOUT = 43200


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = p.add_subparsers(dest="profile", required=True)
    actions.add_parser("plan", help="Show storage and layer counts")
    for name in PINS:
        sub = actions.add_parser(name, allow_abbrev=False)
        for k in ("community", "blocks", "out", "original", "trace", "reuse"):
            sub.add_argument(
                "--" + k, type=Path, required=k in ("community", "blocks", "out")
            )
        sub.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
        sub.add_argument("--resume", action="store_true")
        sub.add_argument(
            "--preview",
            action="store_true",
            help="Validate inputs before any generation",
        )
    a = p.parse_args(argv)
    if a.profile != "plan":
        for k, v in vars(a).items():
            if isinstance(v, Path):
                loc = v.expanduser()
                if loc.is_symlink() or k == "out" and loc.name in ("", ".", ".."):
                    p.error("Use explicit paths outside symlinks")
                setattr(a, k, loc.absolute())
        if bool(a.original) != bool(a.trace):
            p.error("Use --original and --trace together")
    return a


def worker(a):
    if int(os.environ.get("NQ_LIMIT_BYTES", "0")) != LIMIT:
        raise ValueError("Missing build memory guard")
    spec, key = assembly.preflight(a)
    mark = a.out / assembly.MARKER
    if not a.resume:
        a.out.mkdir(mode=0o700)
        with mark.open("x") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
    assembly.pending(mark, key)
    root = a.out.stat()
    with mark.open("rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        def guard():
            if (
                a.out.is_symlink()
                or not os.path.samestat(root, a.out.stat())
                or mark.is_symlink()
                or not os.path.samestat(os.fstat(lock.fileno()), mark.stat())
                or a.community.stat().st_dev != root.st_dev
                or shutil.disk_usage(a.out).free < assembly.RESERVE
            ):
                raise OSError("Output moved or reserve reached")

        guard()
        assembly.materialize(a, spec, guard)
        assembly.pending(mark, key)


def validate(g, rc, token):
    if (
        rc
        or g["exit"] != 0
        or g["stop_reason"] is not None
        or g["request"] != token
        or g["limit"] != LIMIT
        or g["min_headroom"] != HEADROOM
        or g["require_ac"] is not True
        or g["peak_swap_growth"] != 0
        or g["max_pressure"] != 1
        or not 0 < g["elapsed"] <= TIMEOUT
        or not 0 < max(g["peak_footprint"], g["peak_resident"]) <= LIMIT
    ):
        raise RuntimeError(
            "Guarded build stopped. Keep completed files and use --resume if the output exists."
        )
    return {
        k: g[k]
        for k in (
            "elapsed",
            "peak_footprint",
            "peak_resident",
            "max_pressure",
            "peak_swap_growth",
        )
    }


def execute(a):
    spec, key = assembly.preflight(a)
    if a.preview:
        print(json.dumps(spec, sort_keys=True))
        return
    opts = [a.profile]
    for k, v in vars(a).items():
        if k != "profile" and v is not None and v is not False:
            opts.append("--" + k)
            if v is not True:
                opts.append(str(v))
    env = dict(
        os.environ,
        PYTHONPATH=str(LIB / "nanoquant-mlx"),
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    env.pop("PYTHONHOME", None)
    device = a.out.parent.stat()
    start = perf_counter()
    free = shutil.disk_usage(a.out.parent).free
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".variants-") as tmp:
        env["NQ_RUN_DIR"] = tmp
        token = hashlib.sha256(os.urandom(32)).hexdigest()
        cmd = [
            "caffeinate",
            "-i",
            sys.executable,
            "-B",
            "-m",
            "nanoquant_mlx.mac.guard",
            "--name",
            "banks",
            "--study",
            "--gib",
            str(LIMIT // GIB),
            "--require-ac",
            "--min-headroom",
            str(HEADROOM),
            "--swap-mib",
            "192",
            "--timeout-s",
            str(TIMEOUT),
            "--quiet",
            "--request-sha256",
            token,
            str(HERE / "cli.py"),
            "--worker",
            *opts,
        ]
        rc = subprocess.run(cmd, env=env, cwd=LIB, check=False)
        p = Path(tmp) / "banks-guard.json"
        if not p.is_file():
            raise RuntimeError(
                "Missing resource record. Check free memory, AC power and storage."
            )
        g = json.loads(p.read_bytes())
        stats = validate(g, rc.returncode, token)
    if (
        not os.path.samestat(device, a.out.parent.stat())
        or a.out.is_symlink()
        or a.out.stat().st_dev != device.st_dev
    ):
        raise ValueError("Output volume changed")
    mark = a.out / assembly.MARKER
    assembly.pending(mark, key)
    if assembly.bundle.inspect_bundle(a.out)[0] != assembly.target(a.profile)[1]:
        raise ValueError("Mismatched output")
    mark.unlink()
    print(
        json.dumps(
            {
                "build": spec,
                "resumed": a.resume,
                "workers": a.workers,
                "resources": stats,
                "seconds": perf_counter() - start,
                "free_change": free - shutil.disk_usage(a.out.parent).free,
            },
            sort_keys=True,
        )
    )


def main(argv):
    os.umask(0o077)
    child = argv[:1] == ["--worker"]
    a = parse(argv[1:] if child else argv)
    if a.profile == "plan":
        print(
            json.dumps(
                [
                    assembly.plan(name, base)
                    for name in PINS
                    for base in (None, "mixed6", *PINS)
                    if base != name
                ],
                indent=2,
                sort_keys=True,
            )
        )
    elif child:
        worker(a)
    else:
        execute(a)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, RuntimeError, ImportError) as err:
        raise SystemExit(f"Cannot build variant. {err}") from err
