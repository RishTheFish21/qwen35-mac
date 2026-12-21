"""Small packed Qwen4 expert banks with independently chosen projection formats.

This is an experimental executable bank. It can score a selected expert with
its native operators without materializing a full precision weight matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

from .hybrid_experts import CHOICES, FACTORS, forward
from .runtime import _sign_parameters, binary_linear

PROJECTIONS = ("gate", "up", "down")


@dataclass
class Tables:
    entries: dict = field(default_factory=dict)

    def signs(self, x, words):
        key = (words.shape[0], words.shape[1] * 32, x.dtype)
        if key not in self.entries:
            self.entries[key] = _sign_parameters(*key)
        return binary_linear(x, words, self)


class Operator:
    """Validate the deployable shapes and retain only the actual packed arrays."""

    def __init__(self, projection, kind, parts, tables):
        if projection not in PROJECTIONS or kind not in CHOICES:
            raise ValueError("Unsupported Qwen4 expert projection or format")
        rows, cols = (2048, 512) if projection == "down" else (512, 2048)
        self.kind = kind
        self.parts = parts
        self.tables = tables
        self.cols = cols
        self.rows = rows
        if kind in FACTORS:
            v = parts.get("V")
            if v is None or v.ndim != 2 or not 1 <= v.shape[0] <= 4096:
                raise ValueError("Invalid factor rank")
            rank = v.shape[0]
            shapes = {
                "U": (rows, (rank + 31) // 32),
                "V": (rank, cols // 32),
                "scale_pre": (cols,),
                "scale_post": (rows,),
            }
        elif kind == "sign":
            shapes = {"weight": (rows, cols // 32), "scale_post": (rows,)}
        else:
            self.bits = int(kind[1:])
            shapes = {
                "weight": (rows, cols * self.bits // 32),
                "scales": (rows, cols // 64),
                "biases": (rows, cols // 64),
            }
        if parts.keys() != shapes.keys():
            raise ValueError("Missing or extra packed tensor")
        for name, shape in shapes.items():
            expected = mx.uint32 if name in ("U", "V", "weight") else mx.float16
            if parts[name].shape != shape or parts[name].dtype != expected:
                raise ValueError(f"Bad {kind} tensor {name}")
        self.nbytes = sum(x.nbytes for x in parts.values())

    def __call__(self, x):
        if x.shape[-1] != self.cols:
            raise ValueError("Incompatible feature width")
        p = self.parts
        if self.kind in FACTORS:
            v = self.tables.signs(x * p["scale_pre"], p["V"])
            return self.tables.signs(v, p["U"]) * p["scale_post"]
        if self.kind == "sign":
            return self.tables.signs(x, p["weight"]) * p["scale_post"]
        return mx.quantized_matmul(
            x,
            p["weight"],
            p["scales"].astype(x.dtype),
            p["biases"].astype(x.dtype),
            group_size=64,
            bits=self.bits,
            transpose=True,
        )


def write_bank(path, experts, operators, plan):
    """Write a single selected bank. The tensor names identify the representation."""
    blob = {}
    for e, ops, layout in zip(experts, operators, plan, strict=True):
        if type(e) is not int or not 0 <= e < 256:
            raise ValueError("Invalid expert index")
        for projection, menu, key in zip(PROJECTIONS, ops, layout, strict=True):
            for name, array in menu[key].parts.items():
                label = f"{e}.{projection}.{key}.{name}"
                if label in blob:
                    raise ValueError("Duplicate expert")
                blob[label] = array
    if not blob:
        raise ValueError("Empty bank")
    mx.save_safetensors(str(path), blob)


def read_bank(path):
    if not 0 < path.stat().st_size <= 64 << 20:
        raise ValueError("Expected a small pilot bank")
    arrays = mx.load(str(path), format="safetensors")
    grouped = {}
    for label, value in arrays.items():
        e, proj, kind, name = label.split(".")
        if (
            not e.isdecimal()
            or str(int(e)) != e
            or not 0 <= int(e) < 256
            or proj not in PROJECTIONS
            or kind not in CHOICES
        ):
            raise ValueError("Bad hybrid tensor name")
        selected = grouped.setdefault(int(e), {}).setdefault(proj, (kind, {}))
        if selected[0] != kind:
            raise ValueError("Mixed formats within one projection")
        selected[1][name] = value
    if not grouped:
        raise ValueError("No expert weights")
    tables = Tables()
    bank = {}
    for expert, row in grouped.items():
        if set(row) != set(PROJECTIONS):
            raise ValueError("Missing projection")
        plan = [row[p][0] for p in PROJECTIONS]
        ops = [
            {key: Operator(p, key, row[p][1], tables)}
            for p, key in zip(PROJECTIONS, plan, strict=True)
        ]
        bank[expert] = (ops, plan)
    return bank


def run_expert(bank, expert, x):
    return forward(x, *bank[expert])
