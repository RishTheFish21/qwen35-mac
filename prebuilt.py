# SPDX-License-Identifier: Apache-2.0
"""Download the C6 files directly into the selected drive. Never load a model."""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare

REPO = "RishTheFish/Qwen4-35B-A3B-C6-Mac"
REVISION = "5126d6b880c724564fc5375ea3a14b0acc0f7392"
RESERVE = 4 << 30
IDENTITY = "5973d19e8daf6ca267eb385600b9caf2fd23eb4d75a1dfcf1da0ef2b8a4db7b8"
SUPPORT = {
    "chat_template.jinja": 11897,
    "config.json": 4273,
    "inventory.json": 544931,
    "tokenizer.json": 13305274,
    "tokenizer_config.json": 8645,
}


def inventory():
    """Take paths and checksums from the bundled catalog, never from a remote JSON file."""
    catalog, templates = prepare.verified(prepare.KIT)
    t = templates["c6"]
    if (
        t["sha256"] != IDENTITY
        or catalog["support"].keys() != SUPPORT.keys()
        or len(t["files"]) != 57
    ):
        raise ValueError("Unsupported C6 model recipe")
    files = {name: (SUPPORT[name], value) for name, value in catalog["support"].items()}
    files.update(
        {name: (value["bytes"], value["sha256"]) for name, value in t["files"].items()}
    )
    files["packed.json"] = (
        (prepare.KIT / "convert/data/c6.json").stat().st_size,
        catalog["templates"]["c6"],
    )
    if len(files) != 63 or any(Path(name).name != name for name in files):
        raise ValueError("Invalid C6 inventory")
    return files


def matches(path, entry):
    if not os.path.lexists(path):
        return False
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
        raise ValueError(f"Expected a regular, independent file for {path.name}")
    if s.st_size != entry[0]:
        return False
    with path.open("rb") as f:
        if hasattr(fcntl, "F_NOCACHE") and s.st_size >= 64 << 20:
            fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        return hashlib.file_digest(f, "sha256").hexdigest() == entry[1]


def download(folder, name, replace):
    from huggingface_hub import hf_hub_download

    # The Hub uses the root configuration for model download statistics.
    # Install that same verified file into the runtime's nested layout.
    remote = name if name == "config.json" else "c6/" + name
    result = Path(
        hf_hub_download(
            repo_id=REPO,
            filename=remote,
            revision=REVISION,
            local_dir=folder,
            cache_dir=folder / ".cache" / "hub",
            token=False,
            force_download=replace,
            endpoint="https://huggingface.co",
        )
    )
    if result != folder / remote or result.is_symlink() or not result.is_file():
        raise ValueError("Unexpected Hub download path")
    if name == "config.json":
        return result.replace(folder / "c6" / name)
    return result


def private_stage(stage):
    marker = stage / ".model"
    if not os.path.lexists(stage):
        with tempfile.TemporaryDirectory(dir=stage.parent) as temp:
            work = Path(temp) / "download"
            (work / "c6").mkdir(parents=True)
            (work / ".model").write_text(IDENTITY)
            if os.path.lexists(stage):
                raise ValueError("A download already started")
            work.rename(stage)
    if (
        stage.is_symlink()
        or not stage.is_dir()
        or marker.is_symlink()
        or not marker.is_file()
        or marker.stat().st_size != 64
        or marker.read_text() != IDENTITY
    ):
        raise ValueError("Unrecognized download area. Use a different data folder.")
    return marker


def install(base, files, fetch=download):
    final = base / "c6"
    if os.path.lexists(final):
        if (
            final.is_symlink()
            or not final.is_dir()
            or any(
                os.path.lexists(final / k)
                for k in (prepare.PENDING, ".qwen-fit-pending")
            )
        ):
            raise ValueError(
                "The existing c6 path is incomplete or unsafe. Choose a fresh data folder."
            )
        print("Checking the existing C6 folder offline.", flush=True)
        for name, entry in files.items():
            if not matches(final / name, entry):
                raise ValueError(
                    f"The existing c6 folder differs at {name}. Use a new data folder. Nothing was replaced."
                )
        return "existing"
    stage = base / ".qwen35-prebuilt"
    marker = private_stage(stage)
    folder = stage / "c6"
    with marker.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another download is using this location.") from exc
        if not os.path.lexists(folder) and not os.path.lexists(final):
            # A completed installation may since have been moved to another disk.
            folder.mkdir()
        if (
            folder.is_symlink()
            or not folder.is_dir()
            or any(p.is_symlink() for p in stage.rglob("*"))
        ):
            raise ValueError("Unexpected download directory layout")
        if {p.name for p in folder.iterdir()} - files.keys():
            raise ValueError(
                "Unexpected file in the staging area. Choose a new data folder."
            )
        ready = {name for name, entry in files.items() if matches(folder / name, entry)}
        needed = sum(entry[0] for name, entry in files.items() if name not in ready)
        print(
            f"{len(ready)}/{len(files)} files verified locally. {needed / prepare.GIB:.2f} GiB of files left.",
            flush=True,
        )
        if needed and shutil.disk_usage(stage).free < needed + RESERVE:
            raise ValueError(
                f"Allow {(needed + RESERVE) / prepare.GIB:.2f} GiB available on the model drive and retry."
            )
        with tempfile.TemporaryDirectory(dir=stage, prefix="transport-") as temp:
            os.environ.update(
                HF_XET_CACHE=temp,
                HF_XET_HIGH_PERFORMANCE="0",
                HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
            )
            for i, (name, entry) in enumerate(files.items(), 1):
                if name in ready:
                    continue
                path = folder / name
                if shutil.disk_usage(stage).free < entry[0] + RESERVE:
                    raise ValueError(
                        "Low free space. Make room and repeat the same command."
                    )
                print(
                    f"{i}/{len(files)}  {name}  {entry[0] / 2**20:.1f} MiB", flush=True
                )
                dest = fetch(stage, name, path.exists())
                if dest != path or not matches(path, entry):
                    raise ValueError(
                        f"Integrity check failed for {name}. Run the command again to repair the staged file."
                    )
        if {p.name for p in folder.iterdir()} != files.keys() or os.path.lexists(final):
            raise ValueError(
                "Model file list or destination changed. Nothing was installed."
            )
        folder.rename(final)
    return "installed"


def main(argv):
    if len(argv) != 1:
        raise ValueError('Use ./qwen-mac prebuilt "$BASE"')
    base = prepare.base_path(Path(argv[0]))
    files = inventory()
    print(f"C6 from {REPO} at {REVISION}. One file at a time.", flush=True)
    install(base, files)
    print('C6 verified. Start ./qwen-mac serve "$BASE" or ./qwen-mac chat "$BASE".')


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        raise SystemExit(
            "Download stopped. Repeat the same command to resume."
        ) from None
    except ValueError as e:
        raise SystemExit(f"Stopped. {e}") from None
    except (OSError, RuntimeError, ImportError) as e:
        raise SystemExit(
            f"Download stopped ({type(e).__name__}). Check the connection and rerun the same command."
        ) from None
