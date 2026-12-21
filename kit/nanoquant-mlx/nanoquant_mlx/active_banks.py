"""Immutable, expert-major affine banks built directly from original Qwen4 weights.

One file per routed layer supports streaming or complete residency. Identifiers are
physical row indices for full banks. Subsets carry explicit IDs and cannot mount as
a full bank. A bank and its manifest appear together after a verified readback.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from . import qwen4_hadamard as hadamard
from .active_archive import scatter_experts
from .active_glu import ScoredSlots
from .qwen4_store import OPS as STORE_OPS
from .qwen4_store import PARTS as STORE_PARTS
from .qwen4_store import Field, Store, anonymous, read_exact

REPOS = {"source": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8")}


def canonical(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def fingerprint(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**20:
        raise ValueError("Invalid bank metadata")
    return json.loads(path.read_bytes())


FORMAT = "qwen4-expert-affine-v2"
PARTS = ("codes", "scales", "offsets")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
SHAPES = ((512, 2048), (512, 2048), (2048, 512))


def descriptor(layer, code, method, ids, recipe):
    if (
        type(layer) is not int
        or not 0 <= layer < 40
        or not isinstance(code, str)
        or not re.fullmatch("[234]{3}", code)
        or not isinstance(method, str)
        or not re.fullmatch("[a-z0-9-]{1,64}", method)
        or not isinstance(ids, (list, tuple))
        or not 1 <= len(ids) <= 256
        or any(type(x) is not int or not 0 <= x < 256 for x in ids)
        or sorted(set(ids)) != list(ids)
        or not re.fullmatch("[0-9a-f]{64}", recipe)
    ):
        raise ValueError("Invalid bank specification or unordered expert subset")
    offset = 0
    components = []
    for name, (rows, cols), b in zip(PROJECTIONS, SHAPES, map(int, code), strict=True):
        chunks = []
        for field, width, dtype, size in (
            ("codes", cols * b // 32, "U32", 4),
            ("scales", cols // 64, "BF16", 2),
            ("offsets", cols // 64, "BF16", 2),
        ):
            n = rows * width * size
            chunks.append(
                {
                    "part": field,
                    "dtype": dtype,
                    "shape": [rows, width],
                    "offset": offset,
                    "bytes": n,
                }
            )
            offset += n
        components.append(
            {
                "name": name,
                "shape": [rows, cols],
                "bits": b,
                "rank": 0,
                "fields": chunks,
            }
        )
    if offset != 2048 * 512 * (2 * sum(map(int, code)) + 3) // 16:
        raise ArithmeticError("Wrong bank row width")
    repo, rev = REPOS["source"]
    return {
        "format": FORMAT,
        "source": repo,
        "revision": rev,
        "layer": layer,
        "code": code,
        "method": method,
        **hadamard.spec(method),
        "recipe": recipe,
        "ids": list(ids),
        "group": 64,
        "order": "expert,projection,part,row,group,low-bit-first",
        "endian": "little",
        "stride": offset,
        "size": offset * len(ids),
        "components": components,
    }


def validate_descriptor(desc):
    rebuilt = descriptor(
        *(desc[k] for k in ("layer", "code", "method", "ids", "recipe"))
    )
    if canonical(desc) != canonical(rebuilt):
        raise ValueError("Bank descriptor does not match its canonical layout")


class Digests:
    def __init__(self):
        self.whole = hashlib.sha256()
        self.components = [hashlib.sha256() for _ in range(9)]
        self.rows = []

    def add(self, chunks):
        row = hashlib.sha256()
        for h, part in zip(self.components, chunks, strict=True):
            row.update(part)
            h.update(part)
            self.whole.update(part)
        self.rows.append(row.hexdigest())

    def record(self):
        return {
            "data_sha256": self.whole.hexdigest(),
            "component_sha256": [x.hexdigest() for x in self.components],
            "row_sha256": self.rows,
        }


def inspect(folder, *, expected=None, verify=True, full=False):
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Incomplete or linked bank folder")
    receipt = read(folder / "manifest.json")
    desc = receipt["descriptor"]
    validate_descriptor(desc)
    if expected is not None and canonical(desc) != canonical(expected):
        raise ValueError("Bank revision, recipe, precision or layer changed")
    if full and desc["ids"] != list(range(256)):
        raise ValueError("Subset cannot be used as a complete physical layer")
    if receipt["descriptor_sha256"] != fingerprint(desc):
        raise ValueError("Changed bank descriptor")
    file = folder / "experts.bin"
    if (
        file.is_symlink()
        or not file.is_file()
        or file.stat().st_nlink != 1
        or file.stat().st_size != desc["size"]
        or len(receipt["component_sha256"]) != 9
        or len(receipt["row_sha256"]) != len(desc["ids"])
    ):
        raise ValueError("Wrong bank length or digest count")
    if any(
        not isinstance(h, str) or not re.fullmatch(r"[a-f0-9]{64}", h)
        for h in [
            receipt["data_sha256"],
            *receipt["component_sha256"],
            *receipt["row_sha256"],
        ]
    ):
        raise ValueError("Malformed bank digest")
    if verify:
        signature = Digests()
        with file.open("rb", buffering=0) as f:
            if hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
            row = anonymous((desc["stride"],), "u1")
            buf = memoryview(row)
            for i, _ in enumerate(desc["ids"]):
                read_exact(f.fileno(), row, i * desc["stride"])
                chunks = [
                    buf[item["offset"] : item["offset"] + item["bytes"]]
                    for component in desc["components"]
                    for item in component["fields"]
                ]
                signature.add(chunks)
            if os.fstat(f.fileno()).st_size != len(desc["ids"]) * desc["stride"]:
                raise ValueError("Oversized bank")
        if any(receipt[k] != value for k, value in signature.record().items()):
            raise ValueError("Bank checksum mismatch")
    return receipt


def fields_for(desc):
    """Create the nine per-projection views. Offsets are relative to one disk row."""
    validate_descriptor(desc)
    if desc["ids"] != list(range(256)):
        raise ValueError("A complete layer is required for inference")
    file = f"v2-bank-{desc['layer']:02d}.bin"
    result = {}
    prefix = f"model.layers.{desc['layer']}.mlp.switch_mlp."
    for op, component in zip(STORE_OPS, desc["components"], strict=True):
        if op != component["name"]:
            raise ValueError("Unexpected projection order")
        for key, field in zip(STORE_PARTS, component["fields"], strict=True):
            name = prefix + op + "." + key
            result[name] = Field(
                file, field["offset"], field["dtype"], (256, *field["shape"])
            )
    if sum(f.width for f in result.values()) != desc["stride"]:
        raise ValueError("Unexpected stride")
    return result


def file_stamp(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


class BankStore(Store):
    """Overlay selected original-weight banks on the immutable four-bit control.

    During ablations every untreated layer and the large lookup use the same
    pinned baseline as the comparison. No model files are copied on load.
    """

    def __init__(self, control, banks, *, workers=3, lexical_entries=4096):
        if not banks or any(type(i) is not int or not 0 <= i < 40 for i in banks):
            raise ValueError("Invalid overlay layer list")
        super().__init__(control, workers=workers, lexical_entries=lexical_entries)
        self.bank_files = {}
        self.active_layers = {}
        self.transforms = [hadamard.OFF] * 40
        self.plan = ["444"] * 40
        try:
            for i, folder in sorted(banks.items()):
                folder = Path(folder)
                file = folder / "experts.bin"
                original = file_stamp(file.stat())
                receipt = inspect(folder, full=True)
                desc = receipt["descriptor"]
                if desc["layer"] != i:
                    raise ValueError("Wrong layer identity")
                fields = fields_for(desc)
                if not set(fields) <= set(self.fields):
                    raise ValueError("Bank field not present in base model")
                handle = self.stack.enter_context(file.open("rb", buffering=0))
                if file_stamp(os.fstat(handle.fileno())) != original:
                    raise ValueError("Bank changed during verification")
                key = next(iter(fields.values())).file
                self.bank_files[key] = (handle, original)
                self.active_layers[i] = receipt["data_sha256"]
                self.transforms[i] = hadamard.descriptor_plan(desc)
                self.plan[i] = desc["code"]
                self.fields.update(fields)
            self.plan = tuple(self.plan)
        except BaseException:
            self.stack.close()
            raise

    def expert_fields(self, layer):
        if layer not in self.active_layers:
            return super().expert_fields(layer)
        return tuple(
            self.fields[f"model.layers.{layer}.mlp.switch_mlp.{op}.{part}"]
            for op in STORE_OPS
            for part in STORE_PARTS
        )

    def read_fields(self, fields, buffers, pairs):
        key = fields[0].file
        if key not in self.bank_files:
            return super().read_fields(fields, buffers, pairs)
        if len(fields) != 9 or any(f.file != key for f in fields):
            raise ValueError("Incomplete routed bank read")
        handle, original = self.bank_files[key]
        if file_stamp(os.fstat(handle.fileno())) != original:
            raise ValueError("Active bank changed during inference")
        scatter_experts(
            handle.fileno(), fields, buffers, pairs, self.pool, self.workers
        )
        self.stats["expert_bytes"] += len(pairs) * sum(f.width for f in fields)
        self.stats["calls"] += len(pairs)


class BankSlots(ScoredSlots):
    def __init__(self, store, layer, capacity):
        super().__init__(store, layer, capacity)
        self.bits = tuple(map(int, store.plan[layer]))
        expected = 2048 * 512 * (2 * sum(self.bits) + 3) // 16
        if self.unit != expected:
            raise ValueError("Packed bytes and expert kernel do not match")
