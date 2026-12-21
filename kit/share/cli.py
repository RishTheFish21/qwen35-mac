"""Build an independent Qwen variant using verified APFS clones of matching files."""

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

from convert import pack
from refit import common
from share import parts

CONVERT = ".qwen-conversion-pending"
GIB = 1 << 30
RESERVE = 12 * GIB


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="profile", required=True)
    sub.add_parser("plan", help="Show additional payload storage for each build")
    for profile in parts.PROFILES:
        s = sub.add_parser(profile, allow_abbrev=False)
        if profile == "c6":
            s.add_argument("--community", type=Path, required=True)
            s.add_argument("--blocks", type=Path, required=True)
        else:
            s.add_argument("--c6", type=Path, required=True)
            s.add_argument("--trace", type=Path, required=True)
            s.add_argument("--original", type=Path, required=True)
            s.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.profile != "plan":
        for k, v in vars(a).items():
            if isinstance(v, Path):
                if v.is_symlink() or (k == "out" and v.name in ("", ".", "..")):
                    p.error("Use explicit input and output directories")
                if k == "out":
                    setattr(a, k, v.parent.resolve(strict=True) / v.name)
                else:
                    setattr(a, k, v.resolve(strict=True))
    return a


def fit_settings(a):
    return argparse.Namespace(
        action="model",
        profile=a.profile,
        original=a.original,
        trace=a.trace,
        c6=a.c6,
        out=a.out,
        layer=None,
        resume=True,
        workers=a.workers,
    )


def marker(a):
    return a.out / (CONVERT if a.profile == "c6" else common.MARKER)


def pending(f, key):
    if (
        f.is_symlink()
        or not f.is_file()
        or f.stat().st_nlink != 1
        or f.stat().st_size != len(key)
        or f.read_text() != key
    ):
        raise ValueError("Need the matching interrupted output for --resume")


def prepare(a):
    prior, expected, _, target, shared = parts.recipe(a.profile)
    base = getattr(a, prior)
    parent = a.out.parent
    if (
        not parent.is_dir()
        or base.stat().st_dev != parent.stat().st_dev
        or a.out.is_symlink()
    ):
        raise ValueError("The base and output must be on one clone-capable APFS volume")
    for k, folder in vars(a).items():
        if (
            isinstance(folder, Path)
            and k != "out"
            and (
                folder.is_symlink()
                or not folder.is_dir()
                or folder.is_relative_to(a.out)
                or a.out.is_relative_to(folder)
            )
        ):
            raise ValueError("Keep source and output folders separate")
    if a.resume:
        if not a.out.is_dir() or a.out.stat().st_dev != parent.stat().st_dev:
            raise ValueError("Unexpected output device")
        pending(marker(a), target["sha256"])
    elif os.path.lexists(a.out):
        raise FileExistsError("Choose a new output or resume its interrupted build")
    if common.deployment(base, prior) != expected:
        raise ValueError("Incorrect base model")
    if a.profile == "c6":
        if os.path.lexists(a.blocks / CONVERT):
            raise ValueError("BF16 blocks are still being prepared")
        for i, (_, _, n, _) in enumerate(pack.catalog()["ranges"]):
            f = a.blocks / f"block-{i:04d}.bf16"
            if f.is_symlink() or not f.is_file() or f.stat().st_size != n:
                raise ValueError("Missing or truncated BF16 block")
    else:
        from refit import cli as fit

        _, key = fit.requirements(common.catalog(), fit_settings(a))
        if key != target["sha256"]:
            raise ValueError("Mismatched fit")
    remaining = sum(
        v["bytes"]
        for k, v in target["files"].items()
        if k not in shared and not (a.out / k).is_file()
    )
    if shutil.disk_usage(parent).free < remaining + RESERVE + (64 << 20):
        raise OSError("Insufficient free space for new weights, metadata and reserve")
    return base, target["sha256"], shared


def worker(a):
    if int(os.getenv("NQ_LIMIT_BYTES", "0")) != 2 * GIB:
        raise ValueError("Require the guarded staging command")
    base, key, shared = prepare(a)
    if not a.resume:
        a.out.mkdir(mode=0o700)
        with marker(a).open("x") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
    pending(marker(a), key)
    root_identity = a.out.stat()

    def guard():
        if (
            a.out.is_symlink()
            or not os.path.samestat(a.out.stat(), root_identity)
            or base.stat().st_dev != root_identity.st_dev
            or shutil.disk_usage(a.out).free < RESERVE
        ):
            raise OSError("Output moved or storage reserve reached")

    with marker(a).open("rb") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, (name, record) in enumerate(sorted(shared.items()), 1):
            created = parts.publish(base / name, a.out / name, record, guard)
            print(
                f"{i}/{len(shared)} {'Cloned' if created else 'Verified'} {name}",
                flush=True,
            )
        if a.profile == "c6":
            parts.rebuild(base, a.out, a.blocks, guard)
        guard()
        pending(marker(a), key)


def guarded(a):
    _, key, _ = prepare(a)
    cmd = [a.profile]
    for k, v in vars(a).items():
        if k != "profile" and v is not False:
            cmd.append("--" + k)
            if v is not True:
                cmd.append(str(v))
    env = dict(
        os.environ,
        PYTHONPATH=str(LIB / "nanoquant-mlx"),
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    env.pop("PYTHONHOME", None)
    token = hashlib.sha256(os.urandom(32)).hexdigest()
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".share-") as tmp:
        env["NQ_RUN_DIR"] = tmp
        args = [
            "caffeinate",
            "-i",
            sys.executable,
            "-B",
            "-m",
            "nanoquant_mlx.mac.guard",
            "--name",
            "variant",
            "--study",
            "--gib",
            "2",
            "--require-ac",
            "--min-headroom",
            str(5 * GIB),
            "--swap-mib",
            "192",
            "--timeout-s",
            "3600",
            "--quiet",
            "--request-sha256",
            token,
            str(HERE / "cli.py"),
            "--worker",
            *cmd,
        ]
        rc = subprocess.run(args, cwd=LIB, env=env, check=False)
        report = Path(tmp) / "variant-guard.json"
        if rc.returncode or not report.is_file():
            raise RuntimeError(
                "Staging stopped. Keep the output for a verified --resume."
            )
        g = json.loads(report.read_bytes())
        if (
            g["request"] != token
            or g["exit"] != 0
            or g["stop_reason"] is not None
            or g["limit"] != 2 * GIB
            or g["require_ac"] is not True
            or g["max_pressure"] != 1
            or g["peak_swap_growth"]
            or not 0 < max(g["peak_footprint"], g["peak_resident"]) <= 2 * GIB
        ):
            raise RuntimeError(
                "Staging guard failed. Use --resume to recheck all components."
            )
    pending(marker(a), key)
    if a.profile == "c6":
        marker(a).unlink()
    return {
        k: g[k]
        for k in (
            "elapsed",
            "peak_swap_growth",
            "max_pressure",
            "peak_resident",
            "peak_footprint",
        )
    }


def main(argv):
    os.umask(0o077)
    child = argv[:1] == ["--worker"]
    a = parse(argv[1:] if child else argv)
    if a.profile == "plan":
        print(json.dumps([parts.plan(k) for k in parts.PROFILES], indent=2))
        return
    if child:
        worker(a)
        return
    start = perf_counter()
    prior = shutil.disk_usage(a.out.parent).free
    stats = guarded(a)
    if a.profile != "c6":
        from refit import cli as fit

        fit.guarded(common.catalog(), fit_settings(a))
    actual = parts.bundle.inspect_bundle(a.out)[0]
    plan = parts.plan(a.profile)
    if actual["sha256"] != plan["sha256"] or os.path.lexists(marker(a)):
        raise ValueError("Output did not finish")
    print(
        json.dumps(
            {
                "plan": plan,
                "staging": stats,
                "total_s": perf_counter() - start,
                "resumed": a.resume,
                "volume_free_change": prior - shutil.disk_usage(a.out.parent).free,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, RuntimeError, ValueError) as e:
        raise SystemExit(f"Qwen variant unavailable. {e}") from e
