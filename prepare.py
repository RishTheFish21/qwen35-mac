# SPDX-License-Identifier: Apache-2.0
"""Prepare two pinned Qwen builds for comparison. Only 'download' contacts model hosts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "kit"
IDENTITY = "e868a1e2266b0badc1d6bd11f40dcd0fa3e3c70ca2fe1b180fe7e7ceda57af8c"
GIB = 1 << 30
RESERVE = 12 * GIB + (64 << 20)
PENDING = ".qwen-conversion-pending"
INPUT_ID = ".community-download"
LOCAL = "community-input"
TOOLS = ("qwen35-build", "qwen35-share", "qwen35-check-chat", "qwen35-chat", "qwen35")
BUILDS = ("community", "c6")


def require_file(path, sha, *, max_size=1 << 20):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_size:
        raise ValueError(f"Missing or invalid {path.name}")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch in {path.name}")
    return blob


def verified(kit):
    if kit.resolve(strict=True) != kit:
        raise ValueError("Unexpected kit directory")
    lines = require_file(kit / "SHA256SUMS", IDENTITY).decode().splitlines()
    pins = {}
    for line in lines:
        sha, name = line.split("  ", 1)
        p = kit / name
        if name in pins or not p.is_relative_to(kit) or p.resolve(strict=True) != p:
            raise ValueError("Incorrect kit path")
        require_file(p, sha)
        pins[name] = sha
    if not set(TOOLS) <= pins.keys() or any(
        not os.access(kit / k, os.X_OK) for k in TOOLS
    ):
        raise ValueError("Extract the original kit with executable permissions")
    catalog = json.loads(
        require_file(
            kit / "convert/data/catalog.json", pins["convert/data/catalog.json"]
        )
    )
    templates = {
        k: json.loads(
            require_file(kit / f"convert/data/{k}.json", catalog["templates"][k])
        )
        for k in BUILDS
    }
    return catalog, templates


def files(c):
    return sorted(set(c["control_files"]) | (set(c["support"]) - {"inventory.json"}))


def estimate(c, t):
    a, b = t["community"], t["c6"]
    same = [k for k, v in a["files"].items() if b["files"].get(k) == v]
    if len(same) != 56 or len(files(c)) != 11:
        raise ValueError("Unexpected model layouts")
    unique = sum(v["bytes"] for k, v in b["files"].items() if k not in same)
    control = sum(v["size"] for v in c["control_files"].values())
    return {
        "snapshot": control,
        "bf16": c["bytes"],
        "community": a["payload"],
        "extra": unique,
        "c6": b["payload"],
        "single_minimum": control + c["bytes"] + b["payload"] + RESERVE,
        "shared_minimum": control + c["bytes"] + a["payload"] + unique + RESERVE,
        "separate_minimum": control
        + c["bytes"]
        + a["payload"]
        + b["payload"]
        + RESERVE,
    }


def execute(cmd, online=False):
    env = dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    if not online:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([str(k) for k in cmd], check=True, cwd=KIT, env=env)


def base_path(path):
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ValueError(
            "Choose an existing data folder by absolute path on the intended disk"
        )
    base = path.resolve(strict=True)
    if base.is_relative_to(ROOT) or base == Path(base.anchor):
        raise ValueError("Keep data outside the source directory in its own folder")
    return base


def state(folder, pin, manifest):
    if not os.path.lexists(folder):
        return "new"
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Invalid folder for {folder.name}")
    mark = folder / PENDING
    if os.path.lexists(mark):
        if (
            mark.is_symlink()
            or not mark.is_file()
            or mark.stat().st_size != 64
            or mark.read_text() != pin
        ):
            raise ValueError(f"Unrelated incomplete output {folder.name}")
        return "resume"
    if os.path.lexists(folder / ".qwen-fit-pending"):
        raise ValueError("Finish the pending fit first")
    if manifest is not None:
        packed = folder / "packed.json"
        require_file(packed, manifest)
    return "present"


def blocks_ready(folder, c):
    for i, entry in enumerate(c["ranges"]):
        f = folder / f"block-{i:04d}.bf16"
        if f.is_symlink() or not f.is_file() or f.stat().st_size != entry[2]:
            raise ValueError("Missing or incomplete BF16 blocks")


def snapshot_available(path, c):
    if not path.is_dir() or path.is_symlink():
        return False
    for name in files(c):
        p = path / name
        if p.is_symlink() or not p.is_file():
            return False
        if name in c["control_files"]:
            if p.stat().st_size != c["control_files"][name]["size"]:
                return False
        else:
            require_file(p, c["support"][name], max_size=24 << 20)
    return True


def download(base, c, run=execute):
    folder = base / LOCAL
    dest = base / "blocks"
    action = state(dest, c["sha256"], None)
    if action == "present":
        blocks_ready(dest, c)
    if not snapshot_available(folder, c):
        if os.path.lexists(folder) and (folder.is_symlink() or not folder.is_dir()):
            raise ValueError("Invalid download directory")
        key = c["model"]["revision"]
        marker = folder / INPUT_ID
        if folder.exists() and (
            marker.is_symlink()
            or not marker.is_file()
            or marker.stat().st_size != len(key)
            or marker.read_text() != key
            or any((folder / f).is_symlink() for f in [*files(c), ".cache"])
        ):
            raise ValueError(
                "Use a fresh data folder or finish the existing snapshot independently"
            )
        need = sum(
            d["size"]
            for k, d in c["control_files"].items()
            if not (folder / k).is_file() or (folder / k).stat().st_size != d["size"]
        )
        if shutil.disk_usage(base).free < need + RESERVE:
            raise OSError(
                "Not enough free space for Community input shards and disk reserve"
            )
        if not folder.exists():
            folder.mkdir(mode=0o700)
            with marker.open("x") as f:
                f.write(key)
        run(
            [
                KIT / ".venv/bin/hf",
                "download",
                c["model"]["repo"],
                *files(c),
                "--revision",
                key,
                "--local-dir",
                folder,
                "--max-workers",
                "1",
            ],
            online=True,
        )
        if not snapshot_available(folder, c):
            raise ValueError("Incomplete pinned snapshot")
    if action != "present":
        run(
            [
                KIT / "qwen35-build",
                "fetch",
                "--out",
                dest,
                *(["--resume"] if action == "resume" else []),
            ],
            online=True,
        )
        if state(dest, c["sha256"], None) != "present":
            raise ValueError("Incomplete block download")
        blocks_ready(dest, c)
    print("Source files are present. Build verifies each input before using it.")


def build(base, c, templates, *, pair=False, separate=False, source=None, run=execute):
    control = source if source is not None else base / LOCAL
    paths = {k: base / k for k in BUILDS}
    blocks = base / "blocks"

    def check(k):
        return state(paths[k], templates[k]["sha256"], c["templates"][k])

    if separate and not pair:
        raise ValueError("--separate requires --pair")
    targets = BUILDS if pair else ("c6",)
    steps = {k: check(k) for k in targets}
    require_input = (pair and steps["community"] != "present") or (
        (separate or not pair) and steps["c6"] != "present"
    )
    if require_input and not snapshot_available(control, c):
        raise ValueError("Supply the pinned Community inputs first")
    if steps["c6"] != "present":
        if state(blocks, c["sha256"], None) != "present":
            raise ValueError("Complete the BF16 block step first")
        blocks_ready(blocks, c)
    for k in targets:
        if steps[k] == "present":
            print(f"{k} has a final manifest. Checking the full bundle.")
            run([KIT / "qwen35", "--folder", paths[k], "--check", "--verify"])
            continue
        if k == "community" or separate or not pair:
            cmd = [KIT / "qwen35-build", "model", "--profile", k, "--control", control]
        else:
            cmd = [KIT / "qwen35-share", "c6", "--community", paths["community"]]
        if k == "c6":
            cmd += ["--blocks", blocks]
        run([*cmd, "--out", paths[k], *(["--resume"] if steps[k] == "resume" else [])])
        if check(k) != "present":
            raise ValueError("Builder stopped before verifying the model")
    print("Community and C6 are ready." if pair else "C6 is ready.")


def plan(c, t):
    sizes = estimate(c, t)
    print("Qwen4 35B on Apple silicon · Community and C6")
    print("Kit source checksums passed. No weights loaded.")
    print(
        'Recommended · ./qwen-mac prebuilt "$BASE" · 29.8 GiB download. Allow 36 GiB free.'
    )
    print("Optional conversion from source weights")
    for k in ("model", "source"):
        print(c[k]["repo"], c[k]["revision"])
    for title, key in [
        ("Community input shards", "snapshot"),
        ("BF16 blocks", "bf16"),
        ("Community output", "community"),
        ("Additional C6 on APFS", "extra"),
        ("Standalone C6", "c6"),
    ]:
        print(f"{title:<32} {sizes[key] / GIB:>6.2f} GiB")
    print("From scratch with inputs retained, including the converter reserve")
    print(
        f"  {sizes['single_minimum'] / GIB:.2f} GiB for C6 alone, plus metadata and download scratch."
    )
    print(
        f"  {sizes['shared_minimum'] / GIB:.2f} GiB shared or {sizes['separate_minimum'] / GIB:.2f} GiB separate, plus metadata and download scratch."
    )
    print(
        "Staged launches require another 16.875 GiB on the Mac and 64 GiB remaining free."
    )
    print(
        "In-place launches skip the internal copy. Review CONTRIBUTING.md for the test modes."
    )


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("plan", help="Verify the kit and show storage requirements")
    for k in ("download", "build"):
        cmd = sub.add_parser(k, allow_abbrev=False)
        cmd.add_argument(
            "--base",
            type=Path,
            required=True,
            help="Existing data folder outside this checkout",
        )
        if k == "build":
            cmd.add_argument(
                "--pair",
                action="store_true",
                help="Also build Community to run the same tests on both models",
            )
            cmd.add_argument(
                "--control", type=Path, help="Use an existing local snapshot"
            )
            cmd.add_argument(
                "--separate",
                action="store_true",
                help="Store C6 independently without file cloning",
            )
    args = p.parse_args(argv)
    c, t = verified(KIT)
    if args.action == "plan":
        plan(c, t)
        return
    base = base_path(args.base)
    if (
        sys.platform != "darwin"
        or platform.machine() != "arm64"
        or sys.version_info[:2] != (3, 12)
    ):
        raise ValueError("Use native Python 3.12 on an Apple silicon Mac")
    if not (KIT / ".venv/bin/python").is_file():
        raise ValueError("Install the kit environment first")
    if args.action == "download":
        download(base, c)
    else:
        control = args.control.resolve(strict=True) if args.control else None
        build(base, c, t, source=control, pair=args.pair, separate=args.separate)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main(sys.argv[1:])
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"Stopped. {e}") from None
