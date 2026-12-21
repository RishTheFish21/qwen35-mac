"""Locate local models and validate the tokenization files shipped with them."""

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = Path(os.environ.get("NANOQUANT_MODELS", Path.cwd() / "artifacts")).expanduser().resolve()
MiB = 1 << 20
GiB = 1 << 30


def manifest(which):
    if which not in ("12b", "26b", "31b"):
        raise ValueError("Unknown decoder family")
    return json.loads((HERE / f"{which}.json").read_text())


def draft_folder(model):
    size = model.split("-", 1)[0]
    if size not in ("gemma12", "gemma26", "gemma31"):
        raise ValueError("No matching Gemma assistant")
    return ART / f"{size}-assistant"


def packed_assistant(folder, *, check=False):
    """Locate the precomputed four-bit draft. No GPU import is required."""
    folder = Path(folder)
    receipt = folder / "draft-4bit.json"
    file = folder / "draft-4bit.safetensors"
    if not receipt.exists():
        return None
    meta = json.loads(receipt.read_text())
    if (
        meta.get("bits") != 4
        or meta.get("group_size") != 64
        or meta["weight_bytes"] != file.stat().st_size
        or hashlib.sha256((folder / "config.json").read_bytes()).hexdigest()
        != meta["config_sha256"]
    ):
        raise ValueError("Mismatched local draft configuration or size")
    if check:
        verify(file, meta["weight_bytes"], meta["sha256"])
    return file


def assistant_ready(folder):
    try:
        return (folder / "config.json").is_file() and (
            packed_assistant(folder) is not None or (folder / "model.safetensors").is_file()
        )
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return False


def weight_stats(folder):
    cfg = json.loads((folder / "config.json").read_text())
    if cfg.get("nq_nested") or cfg.get("nq_projection_mix"):
        build = json.loads((folder / "build.json").read_text())
        return dict(
            weight_bytes=build["weight_bytes"],
            size_basis="packed checkpoint equivalent after startup conversion",
            source_and_tables_bytes=build["combined_storage_bytes"],
        )
    return dict(weight_bytes=sum(f.stat().st_size for f in folder.glob("model*.safetensors")))


def verify(file, size, digest):
    if file.stat().st_size != size:
        raise IOError(f"Wrong size for {file}")
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with file.open("rb") as data:
        if size > 128 * MiB:
            import fcntl

            if hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(data.fileno(), fcntl.F_NOCACHE, 1)
        while b := data.read(4 * MiB):
            h.update(b)
    if h.hexdigest() != digest:
        raise IOError(f"Checksum mismatch for {file}")
