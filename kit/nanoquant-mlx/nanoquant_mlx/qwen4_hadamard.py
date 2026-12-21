"""Explicit orthogonal bases shared by the encoder and MLX routed projections."""

from __future__ import annotations

import re
from functools import lru_cache
from hashlib import sha256

import numpy as np

# The signs are a format constant, stored low-bit-first. One denotes negative.
MASK = bytes.fromhex(
    "fb33c4c37c4de33f62bf3f703e0cb91048c3c41c6cac667eb16a18665c61e71e"
    "9396ee9324a72e6de07fcdeb01857ee805889f108c63ae4ce89192bfae7539ce"
    "25d4e287209a00857a39fceb2854f1e370f29c9e37a19e5da86dc3ddba93dd2c"
    "af8ab151828ef89c19d19b131075a63129abf847c8f927aae3c599b366b6c0c0"
    "dd04173aa0658fc03328f121416bd8b47493d0b08a9d73b1b495473e8ce8768e"
    "5c25082118f730e78d5ee5b8c1e0febba5b5eec38f1ceded28808023e5eec01c"
    "20b637452dcdfc703b52c09450e5249dffb048cf98115697a7b4012868173b69"
    "81b16dfdf579bed9bc67230dbe8d32dfce64bb98eea8bb2c7e3b013b378e1ead"
)
ID = sha256(MASK).hexdigest()
SIZES = (64, 128, 256, 512, 1024, 2048)
OFF = (0, 0)


def parse(name):
    """The two axes are the shared 2,048-wide input and the 512-wide expert product."""
    if name == "none":
        return OFF
    m = re.fullmatch(r"h(0|64|128|256|512|1024|2048)x(0|64|128|256|512)", name)
    if not m or name == "h0x0":
        raise ValueError("Unknown Qwen4 orthogonal transform")
    return tuple(map(int, m.groups()))


def spec(method):
    if not re.match(r"^h[0-9]", method):
        return {}
    word, sep, tail = method.partition("-")
    if not sep or not re.fullmatch(r"(feedback|coupled)-(routed|pooled|fixed)", tail):
        raise ValueError("Unknown rotated encoder")
    incoming, hidden = parse(word)
    return {
        "rotation": {
            "kind": "signed-walsh-v1",
            "mask": ID,
            "input": incoming,
            "hidden": hidden,
        }
    }


def descriptor_plan(d):
    expected = spec(d["method"]).get("rotation")
    if expected != d.get("rotation"):
        raise ValueError("Transform metadata mismatch")
    return OFF if not expected else (expected["input"], expected["hidden"])


@lru_cache(maxsize=6)
def signs(size):
    if type(size) is not int or size not in SIZES:
        raise ValueError("Invalid transform width")
    bits = np.unpackbits(np.frombuffer(MASK, dtype=np.uint8), bitorder="little")[:size]
    out = 1.0 - 2.0 * bits.astype(np.float32)
    out.flags.writeable = False
    return out


@lru_cache(maxsize=6)
def matrix(size):
    """Independent offline reference matrix. No dense basis is loaded at inference."""
    v = signs(size)
    h = np.ones((1, 1), dtype=np.float32)
    while len(h) < size:
        h = np.block([[h, h], [h, -h]])
    h *= v[:, None] * np.float32(1.0 / size**0.5)
    h.flags.writeable = False
    return h


def rotate(x, size, *, inverse=False):
    if not size:
        return x
    if x.ndim != 2 or not x.size or x.shape[-1] % size:
        raise ValueError("Incomplete rotation group")
    h = matrix(size)
    return (x.reshape(-1, size) @ (h.T if inverse else h)).reshape(x.shape)


@lru_cache(maxsize=12)
def device_signs(size):
    import mlx.core as mx

    return mx.array(signs(size))


def device(x, size):
    if not size:
        return x
    import mlx.core as mx

    if not x.ndim or x.shape[-1] % size:
        raise ValueError("Incomplete rotation group on device")
    block = x.reshape(-1, size)
    # Compute the butterfly in FP32. Quantized gather uses the original input dtype.
    vals = mx.hadamard_transform(
        block.astype(mx.float32) * device_signs(size), scale=1.0 / size**0.5
    )
    return vals.astype(x.dtype).reshape(x.shape)
