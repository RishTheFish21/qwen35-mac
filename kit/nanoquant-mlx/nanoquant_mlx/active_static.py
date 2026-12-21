"""Independent original-weight overlays for static Qwen projections.

The immutable control supplies the key set and all geometry. An overlay
changes one full family and never dispatches a routed or lexical gather.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from .active_banks import REPOS, canonical, file_stamp, fingerprint, read
from .qwen4_store import DTYPES, PARTS, Field, anonymous, read_exact

AFFINE_FAMILIES = {
    "gdn-ab": 60,
    "gdn-large": 90,
    "attention": 50,
    "shared": 160,
    "mix": 162,
    "ple": 2,
    "embedding": 1,
    "head": 1,
}
FAMILIES = {**AFFINE_FAMILIES, "router": 40}
SELECTED = ("attention", "shared", "mix")
GDN = ("gdn-ab", "gdn-large")
FORMAT = "qwen4-static-v2"


def group(key):
    if (
        not key.endswith(".weight")
        or ".switch_mlp." in key
        or "ngram_embedding." in key
    ):
        raise ValueError("Only non-routed affine projections may be replaced")
    if key == "lm_head.weight":
        return "head"
    if key == "model.embed_tokens.weight":
        return "embedding"
    if "hyper_connection" in key:
        return "mix"
    if ".linear_attn." in key:
        return (
            "gdn-ab"
            if key.endswith(("in_proj_a.weight", "in_proj_b.weight"))
            else "gdn-large"
        )
    if ".self_attn." in key:
        return "attention"
    if ".mlp.shared_expert" in key:
        return "shared"
    if ".ple." in key:
        return "ple"
    raise ValueError("Unexpected static family")


def descriptor(fields, family, bits, recipe):
    if (
        family not in FAMILIES
        or type(bits) is not int
        or bits not in (4, 5, 6, 8, 16)
        or (bits == 16 and family not in (*GDN, "router"))
        or (family == "router" and bits != 16)
        or not isinstance(recipe, str)
        or not re.fullmatch("[0-9a-f]{64}", recipe)
    ):
        raise ValueError("Invalid static overlay settings")
    if family == "router":
        parts = {}
        for i in range(40):
            name = f"model.layers.{i}.mlp.gate.weight"
            w = fields.get(name)
            if (
                w is None
                or w.shape != (256, 2048)
                or w.dtype != "BF16"
                or any(name[:-6] + k in fields for k in ("scales", "biases"))
            ):
                raise ValueError(
                    "Only dense 256-way BF16 expert routers can be repaired"
                )
            parts[name] = {
                "dtype": "BF16",
                "shape": [256, 2048],
                "offset": i * w.size,
                "bytes": w.size,
            }
        return {
            "format": FORMAT,
            "family": family,
            "recipe": recipe,
            "source": REPOS["source"][0],
            "revision": REPOS["source"][1],
            "method": "router-residual-v1",
            "bits": 16,
            "group_size": None,
            "order": "layer,row,column",
            "endian": "little",
            "rank": 0,
            "tensors": parts,
            "sz": 40 << 20,
            "replaces": 40 << 20,
        }
    selected = []
    for name, w in sorted(fields.items()):
        if (
            not (name.endswith(".weight") and w.dtype == "U32")
            or ".switch_mlp." in name
            or "ngram_embedding." in name
        ):
            continue
        if group(name) == family:
            selected.append(name)
    if len(selected) != FAMILIES[family]:
        raise ValueError(f"Unexpected projection count for {family}")
    parts = {}
    offset = 0
    previous = 0
    for name in selected:
        base = name[:-6]
        rows, packed = fields[name].shape
        width = packed * 8
        if width % 64 or rows <= 0 or width <= 0:
            raise ValueError("Invalid static shape")
        for part in PARTS:
            field = fields[base + part]
            previous += field.size
            if part != "weight" and (
                field.dtype != "BF16" or field.shape != (rows, width // 64)
            ):
                raise ValueError("Mismatched group scale or offset")
            if bits == 16 and part != "weight":
                continue
            dtype = "U32" if part == "weight" and bits != 16 else "BF16"
            n = (
                (width if bits == 16 else width * bits // 32)
                if part == "weight"
                else width // 64
            )
            size = rows * n * (4 if dtype == "U32" else 2)
            if not 0 < size <= 512 << 20:
                raise ValueError("Excessive static allocation")
            parts[base + part] = {
                "dtype": dtype,
                "shape": [rows, n],
                "offset": offset,
                "bytes": size,
            }
            offset += size
    return {
        "format": FORMAT,
        "family": family,
        "recipe": recipe,
        "source": REPOS["source"][0],
        "revision": REPOS["source"][1],
        "method": "original-bf16" if bits == 16 else "mlx-affine",
        "bits": bits,
        "group_size": None if bits == 16 else 64,
        "order": "projection,part,row,low-bit-first",
        "endian": "little",
        "rank": 0,
        "tensors": parts,
        "sz": offset,
        "replaces": previous,
    }


def verify_folder(folder, fields, *, expected=None, verify=True):
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a real static bundle")
    receipt = read(folder / "manifest.json")
    desc = receipt["descriptor"]
    wanted = descriptor(fields, desc["family"], desc["bits"], desc["recipe"])
    if (
        canonical(desc) != canonical(wanted)
        or (expected is not None and canonical(desc) != canonical(expected))
        or receipt["descriptor_sha256"] != fingerprint(desc)
    ):
        raise ValueError("Static descriptor or control geometry changed")
    hashes = receipt["sha256"]
    if set(hashes) != set(desc["tensors"]) or any(
        not re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()
    ):
        raise ValueError("Missing static tensor checksums")
    path = folder / "weights.bin"
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != desc["sz"]
        or path.stat().st_nlink != 1
    ):
        raise ValueError("Invalid static payload")
    if verify:
        with path.open("rb", buffering=0) as f:
            for name, item in sorted(
                desc["tensors"].items(), key=lambda p: p[1]["offset"]
            ):
                if f.tell() != item["offset"]:
                    raise ValueError("Non-contiguous static fields")
                h = hashlib.sha256()
                remaining = item["bytes"]
                while remaining:
                    chunk = f.read(min(4 << 20, remaining))
                    if not chunk:
                        raise OSError("Truncated static tensor")
                    h.update(chunk)
                    remaining -= len(chunk)
                if h.hexdigest() != hashes[name]:
                    raise ValueError(f"Static digest mismatch {name}")
    return receipt


class StaticStore:
    """Own the base store. Reject partial or changed families before model allocation."""

    def __init__(self, base, overlays):
        self.base = base
        self.fields = dict(base.fields)
        self.static_precision = {}
        self._replacements = {}
        self.delta = 0
        self.static_records = {}
        try:
            if not overlays:
                raise ValueError("Expected at least one overlay")
            for folder, manifest_hash in overlays:
                folder = Path(folder)
                file = folder / "weights.bin"
                stamp = file_stamp(file.stat())
                receipt = verify_folder(folder, base.fields)
                if fingerprint(receipt) != manifest_hash:
                    raise ValueError("Different static receipt requested")
                desc = receipt["descriptor"]
                family = desc["family"]
                if family in self.static_records:
                    raise ValueError("Repeated static family")
                handle = base.stack.enter_context(file.open("rb", buffering=0))
                if file_stamp(os.fstat(handle.fileno())) != stamp:
                    raise ValueError("Static data changed during open")
                self.static_records[family] = manifest_hash
                self.delta += desc["sz"] - desc["replaces"]
                for key, v in desc["tensors"].items():
                    self.fields[key] = Field(
                        "static-" + family, v["offset"], v["dtype"], tuple(v["shape"])
                    )
                    self._replacements[key] = (handle, stamp)
                    if key.endswith(".weight") and family != "router":
                        self.static_precision[key] = desc["bits"]
                        if desc["bits"] == 16:
                            for part in ("scales", "biases"):
                                del self.fields[key[:-6] + part]
        except BaseException:
            base.stack.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.base.__exit__(*exc)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def tensor(self, key):
        if key not in self._replacements:
            if key not in self.fields:
                raise KeyError(key)
            return self.base.tensor(key)
        field = self.fields[key]
        handle, stamp = self._replacements[key]
        fd = handle.fileno()
        if file_stamp(os.fstat(fd)) != stamp:
            raise ValueError("Static data changed after verification")
        data = anonymous(field.shape, DTYPES[field.dtype])
        if getattr(self.base, "scan_once", False):
            from .qwen4_stream import tensor_once

            self.base.stats["static_padding"] += tensor_once(fd, data, field.offset)
        else:
            read_exact(fd, data, field.offset)
        self.base.stats["static_bytes"] += field.size
        return data, field.dtype
