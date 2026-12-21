"""Rebuild the public four-bit control or C6 from independently pinned releases."""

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
if KIT.name == "preview" and not (KIT / "nanoquant-mlx").is_dir():
    KIT = KIT.parent
sys.path[:0] = [str(HERE.parent), str(KIT / "nanoquant-mlx")]

from convert import pack, ranges

GIB = 1 << 30
RESERVE = 12 * GIB
MARKER = ".qwen-conversion-pending"


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    tasks = p.add_subparsers(dest="action", required=True)
    tasks.add_parser(
        "plan", help="List exact sources, sizes and expected deployment hashes"
    )
    extract = tasks.add_parser(
        "extract", help="Read the required BF16 portions from ten local original shards"
    )
    extract.add_argument("--original", type=Path, required=True)
    fetch = tasks.add_parser(
        "fetch", help="Use HTTPS byte ranges for the 5.22 GiB of original BF16 blocks"
    )
    build = tasks.add_parser(
        "model", help="Assemble a model with local files and verify every output"
    )
    build.add_argument("--profile", choices=("c6", "community"), required=True)
    build.add_argument("--control", type=Path, required=True)
    build.add_argument("--blocks", type=Path)
    for item in (extract, fetch, build):
        item.add_argument("--out", type=Path, required=True)
        item.add_argument(
            "--resume",
            action="store_true",
            help="Recheck completed components from an interrupted run",
        )
    a = p.parse_args(argv)
    if a.action == "model" and (a.profile == "c6") != (a.blocks is not None):
        p.error("Supply --blocks exactly when building C6")
    return a


def describe(c):
    print("Input models and pinned revisions")
    for k, files in [("model", c["control_files"]), ("source", c["raw_sizes"])]:
        pin = c[k]
        print(f"  {pin['repo']} @ {pin['revision']}")
        for name in sorted(files):
            print("   ", name)
    print(
        "  Community also needs",
        ", ".join(sorted(set(c["support"]) - {"inventory.json"})),
    )
    print(
        f"Original slices · {c['bytes']:,} bytes · {len(c['ranges'])} independently checked blocks"
    )
    for key in sorted(c["templates"]):
        _, model = pack.template(c, key)
        print(f"{key} · {model['payload']:,} payload bytes · {model['sha256']}")
    print(
        "Leave 12 GiB free after conversion, plus room for metadata. Only fetch uses the network."
    )


def layout(c, a):
    if a.action == "model":
        _, desc = pack.template(c, a.profile)
        return ({k: v["bytes"] for k, v in desc["files"].items()}, desc["sha256"])
    return (
        {f"block-{i:04d}.bf16": row[2] for i, row in enumerate(c["ranges"])},
        c["sha256"],
    )


def preflight(c, a):
    dest = a.out
    if dest.is_symlink() or dest.name in ("", ".", ".."):
        raise ValueError("Supply a new output directory")
    parent = dest.parent.resolve(strict=True)
    a.out = parent / dest.name
    for k in ("control", "blocks", "original"):
        v = getattr(a, k, None)
        if v is not None:
            path = v.resolve(strict=True)
            if (
                not path.is_dir()
                or a.out == path
                or path.is_relative_to(a.out)
                or a.out.is_relative_to(path)
            ):
                raise ValueError("Keep source and output directories separate")
            setattr(a, k, path)
    if a.action == "model":
        pack.metadata(a.control, c)
        for name, desc in c["control_files"].items():
            if (a.control / name).stat().st_size != desc["size"]:
                raise ValueError(f"Incorrect file length for {name}")
        if a.blocks and (
            (a.blocks / MARKER).exists()
            or any(
                (a.blocks / f"block-{i:04d}.bf16").stat().st_size != v[2]
                for i, v in enumerate(c["ranges"])
            )
        ):
            raise ValueError("Complete the BF16 block step first")
    elif a.action == "extract" and any(
        (a.original / name).stat().st_size != n for name, n in c["raw_sizes"].items()
    ):
        raise ValueError("Unexpected original shard size")
    inventory, key = layout(c, a)
    pending = a.out / MARKER
    if a.resume:
        if (
            not a.out.is_dir()
            or pending.is_symlink()
            or not pending.is_file()
            or pending.stat().st_size != len(key)
            or pending.read_text() != key
        ):
            raise ValueError("Resume requires a matching interrupted output folder")
    elif os.path.lexists(a.out):
        raise FileExistsError(
            "Output exists. Choose a fresh name or resume the matching interrupted job"
        )
    required = sum(n for k, n in inventory.items() if not (a.out / k).is_file())
    if shutil.disk_usage(parent).free < required + RESERVE + (64 << 20):
        raise ValueError(
            f"Need {required / GIB:.2f} GiB of output space plus the reserve and metadata"
        )
    return key


def worker(c, a):
    if int(os.environ.get("NQ_LIMIT_BYTES", "0")) != 2 * GIB:
        raise ValueError("Missing conversion memory guard")
    key = preflight(c, a)
    if not a.resume:
        a.out.mkdir(mode=0o700)
        with (a.out / MARKER).open("x") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
    device = a.out.stat().st_dev

    def guard():
        if (
            a.out.is_symlink()
            or a.out.stat().st_dev != device
            or shutil.disk_usage(a.out).free < RESERVE
        ):
            raise OSError("Output volume changed or disk reserve exhausted")

    if a.action == "model":
        if pack.build(a.out, c, a.profile, a.control, a.blocks, guard) != key:
            raise ValueError("Deployment differs from the requested release")
    else:
        ranges.gather(c, a.out, getattr(a, "original", None), guard)
    guard()


def guarded(c, a):
    key = preflight(c, a)
    args = [a.action, "--out", str(a.out)]
    if a.resume:
        args.append("--resume")
    for k in ("original", "control", "blocks", "profile"):
        if getattr(a, k, None) is not None:
            args.extend(["--" + k, str(getattr(a, k))])
    env = dict(
        os.environ,
        PYTHONPATH=str(KIT / "nanoquant-mlx"),
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    env.pop("PYTHONHOME", None)
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".build-") as tmp:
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
            "conversion",
            "--study",
            "--gib",
            "2",
            "--require-ac",
            "--min-headroom",
            str(5 * GIB),
            "--swap-mib",
            "192",
            "--quiet",
            "--timeout-s",
            "14400",
            "--request-sha256",
            token,
            str(HERE / "cli.py"),
            "--worker",
            *args,
        ]
        result = subprocess.run(cmd, cwd=KIT, env=env, check=False)
        path = Path(tmp) / "conversion-guard.json"
        if result.returncode or not path.is_file():
            raise RuntimeError(
                "Conversion stopped. Keep completed work and use --resume if the output folder was created."
            )
        guard = json.loads(path.read_bytes())
        if (
            guard["exit"] != 0
            or guard["stop_reason"] is not None
            or guard["request"] != token
            or guard["limit"] != 2 * GIB
            or guard["require_ac"] is not True
            or guard["max_pressure"] != 1
            or guard["peak_swap_growth"] != 0
            or not 0 < max(guard["peak_footprint"], guard["peak_resident"]) <= 2 * GIB
        ):
            raise RuntimeError(
                "Conversion did not pass the resource checks. Recheck the output with --resume."
            )
    marker = a.out / MARKER
    if marker.is_symlink() or marker.read_text() != key:
        raise ValueError("Output identity changed")
    marker.unlink()
    print(
        json.dumps(
            {
                "verified": key,
                **{
                    k: guard[k]
                    for k in (
                        "elapsed",
                        "peak_footprint",
                        "peak_resident",
                        "peak_swap_growth",
                        "max_pressure",
                    )
                },
            },
            sort_keys=True,
        )
    )


def main(argv):
    os.umask(0o077)
    inside = argv[:1] == ["--worker"]
    a = parse(argv[1:] if inside else argv)
    c = pack.catalog()
    if a.action == "plan":
        describe(c)
    elif inside:
        worker(c, a)
    else:
        guarded(c, a)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, RuntimeError, OSError) as e:
        raise SystemExit(f"Qwen conversion failed. {e}") from e
