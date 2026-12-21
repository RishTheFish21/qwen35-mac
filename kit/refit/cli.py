"""Fit rotated four-bit or mixed expert banks from local training and model files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
sys.path[:0] = [str(KIT), str(KIT / "nanoquant-mlx")]

from convert import pack
from refit import CATALOG, experts
from refit.common import GIB, MARKER, PROFILES, catalog, deployment, pin, target


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    groups = p.add_subparsers(dest="action", required=True)
    groups.add_parser("plan", help="Show source revisions, hashes and expected output")
    trace = groups.add_parser(
        "trace", help="Recreate and verify 40 per-layer calibration files"
    )
    for k in ("community", "smol", "aya", "wiki"):
        trace.add_argument("--" + k, type=Path, required=True)
    model = groups.add_parser("model", help="Fit a complete model or one selected bank")
    model.add_argument("--profile", choices=PROFILES, required=True)
    model.add_argument("--workers", choices=(1, 2, 3), type=int, default=2)
    model.add_argument("--original", type=Path, required=True)
    model.add_argument("--trace", type=Path, required=True)
    choice = model.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--layer",
        type=int,
        choices=range(40),
        help="Build just this fitted bank without a runnable model",
    )
    choice.add_argument(
        "--c6", type=Path, help="C6 bundle for a complete runnable build"
    )
    for g in (trace, model):
        g.add_argument("--out", type=Path, required=True)
        g.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def describe(c):
    profiles = {}
    for name in PROFILES:
        _, d = target(c, name)
        fitted = experts.layers(d)
        sources = sorted({x[0] for i in fitted for x in c["weights"][i]})
        profiles[name] = {
            "model": d["sha256"],
            "payload": d["payload"],
            "fitted_layers": fitted,
            "required_shards": sources,
            "original_bytes": sum(c["shards"][k]["size"] for k in sources),
        }
    return {
        "calibration": CATALOG,
        "trace_bytes": sum(d["bytes"] for d in c["traces"]),
        "training": c["training"],
        "original": c["source"],
        "shards": c["shards"],
        "builds": profiles,
        "base_models": pack.catalog()["templates"],
        "assumptions": "First use qwen35-build to prepare Community and C6. Offline, local files only. A single-layer output cannot run chat.",
    }


def requirements(c, a):
    if a.action == "trace":
        deployment(a.community, "community")
        for k, spec in c["training"].items():
            path = getattr(a, k)
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != spec["size"]
            ):
                raise ValueError(f"Expected the pinned {k} training shard")
        return {v["file"]: v["bytes"] for v in c["traces"]}, pin([CATALOG, "trace"])
    blob, desc = target(c, a.profile)
    chosen = experts.layers(desc, a.layer)
    if (a.trace / MARKER).exists():
        raise ValueError("Calibration is incomplete")
    for i in chosen:
        t = c["traces"][i]
        trace = a.trace / t["file"]
        if (
            trace.is_symlink()
            or not trace.is_file()
            or trace.stat().st_size != t["bytes"]
        ):
            raise ValueError("Missing or incomplete layer trace")
        for name, _, _ in c["weights"][i]:
            f = a.original / name
            if (
                f.is_symlink()
                or not f.is_file()
                or f.stat().st_size != c["shards"][name]["size"]
            ):
                raise ValueError(f"Incorrect size or file type for {name}")
    if a.layer is not None:
        k = pack.bundle.bank_filename(a.layer)
        return {k: desc["files"][k]["bytes"]}, pin(
            [CATALOG, a.profile, a.layer, desc["files"][k]]
        )
    base = deployment(a.c6, "c6")
    replace = {pack.bundle.bank_filename(i) for i in chosen}
    if any(v != base["files"][k] for k, v in desc["files"].items() if k not in replace):
        raise ValueError("Base files cannot supply the requested model")
    files = {k: v["bytes"] for k, v in desc["files"].items()}
    files[pack.bundle.INDEX] = len(blob)
    files.update({key: (a.c6 / key).stat().st_size for key in pack.SUPPORT})
    return files, desc["sha256"]


def preflight(c, a):
    if a.out.is_symlink() or a.out.name in ("", ".", ".."):
        raise ValueError("Choose a new output directory")
    parent = a.out.parent.resolve(strict=True)
    if not parent.is_dir():
        raise ValueError("No destination volume")
    a.out = parent / a.out.name
    for k, v in vars(a).items():
        if isinstance(v, Path) and k != "out":
            if v.is_symlink():
                raise ValueError("Use the actual input path")
            p = v.resolve(strict=True)
            if a.out == p or a.out in p.parents or p in a.out.parents:
                raise ValueError("Keep input and output directories separate")
            setattr(a, k, p)
    inventory, key = requirements(c, a)
    mark = a.out / MARKER
    if a.resume:
        if (
            not a.out.is_dir()
            or a.out.stat().st_dev != parent.stat().st_dev
            or mark.is_symlink()
            or not mark.is_file()
            or mark.stat().st_nlink != 1
            or mark.stat().st_size != len(key)
            or mark.read_text() != key
        ):
            raise ValueError("Resume requires the corresponding pending output")
    elif os.path.lexists(a.out):
        raise FileExistsError(
            "Choose a fresh output or explicitly resume an interrupted fit"
        )
    required = sum(n for k, n in inventory.items() if not (a.out / k).is_file())
    if shutil.disk_usage(parent).free < required + 12 * GIB + (64 << 20):
        raise ValueError(
            f"Need {required / GIB:.2f} GiB for outstanding files plus reserve"
        )
    return key


def budget(a):
    return (
        (4 * GIB, 7 * GIB, 7200) if a.action == "trace" else (3 * GIB, 6 * GIB, 43200)
    )


def worker(c, a):
    limit, _, _ = budget(a)
    if int(os.environ.get("NQ_LIMIT_BYTES", "0")) != limit:
        raise ValueError("Missing fit memory guard")
    key = preflight(c, a)
    if not a.resume:
        a.out.mkdir(mode=0o700)
        with (a.out / MARKER).open("x") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
    identity = a.out.stat()

    def guard():
        s = a.out.stat()
        if (
            a.out.is_symlink()
            or (s.st_dev, s.st_ino) != (identity.st_dev, identity.st_ino)
            or shutil.disk_usage(a.out).free < 12 * GIB
        ):
            raise OSError("Volume changed or below reserve")

    guard()
    if a.action == "trace":
        from refit.calibrate import capture

        capture(c, a.community, {k: getattr(a, k) for k in c["training"]}, a.out, guard)
    else:
        experts.build(c, a, guard)
    guard()


def guarded(c, a):
    key = preflight(c, a)
    opts = [a.action]
    for k, v in vars(a).items():
        if k != "action" and v is not None and v is not False:
            opts.append("--" + k)
            if v is not True:
                opts.append(str(v))
    env = dict(
        os.environ,
        PYTHONPATH=str(KIT / "nanoquant-mlx"),
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    env.pop("PYTHONHOME", None)
    limit, minimum, timeout = budget(a)
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".fit-run-") as folder:
        env["NQ_RUN_DIR"] = folder
        token = hashlib.sha256(os.urandom(32)).hexdigest()
        cmd = [
            "caffeinate",
            "-i",
            sys.executable,
            "-B",
            "-m",
            "nanoquant_mlx.mac.guard",
            "--name",
            "fitting",
            "--study",
            "--gib",
            str(limit // GIB),
            "--require-ac",
            "--min-headroom",
            str(minimum),
            "--swap-mib",
            "192",
            "--quiet",
            "--timeout-s",
            str(timeout),
            "--request-sha256",
            token,
            str(HERE / "cli.py"),
            "--worker",
            *opts,
        ]
        result = subprocess.run(cmd, cwd=KIT, env=env, check=False)
        f = Path(folder) / "fitting-guard.json"
        if not f.is_file():
            raise RuntimeError("Fit stopped before its resource report")
        g = json.loads(f.read_bytes())
        report = {
            k: g[k]
            for k in (
                "elapsed",
                "peak_footprint",
                "peak_resident",
                "peak_swap_growth",
                "max_pressure",
                "stop_reason",
                "exit",
            )
        }
        if (
            result.returncode
            or g["exit"] != 0
            or g["stop_reason"] is not None
            or g["request"] != token
            or g["limit"] != limit
            or g["max_pressure"] != 1
            or g["peak_swap_growth"] != 0
            or not 0 < max(g["peak_footprint"], g["peak_resident"]) <= limit
        ):
            print(json.dumps(report), file=sys.stderr)
            raise RuntimeError(
                "Fit stopped. Retain work and use --resume if an output directory was created."
            )
    marker = a.out / MARKER
    if marker.is_symlink() or marker.read_text() != key:
        raise ValueError("Output identity changed")
    marker.unlink()
    print(json.dumps(report | {"verified": key}, sort_keys=True))


def main(argv):
    os.umask(0o077)
    inside = argv[:1] == ["--worker"]
    a = parse(argv[1:] if inside else argv)
    c = catalog()
    if a.action == "plan":
        print(json.dumps(describe(c), indent=2, sort_keys=True))
    elif inside:
        worker(c, a)
    else:
        guarded(c, a)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, RuntimeError, OSError, ImportError) as e:
        raise SystemExit(f"Qwen fitting failed. {e}") from e
