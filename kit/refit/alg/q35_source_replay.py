import numpy as np


def floats(bits):
    return (np.asarray(bits, dtype="<u2").astype("<u4") << 16).view("<f4")


def bf16(values):
    """Round floating point to nearest BF16 with ties to even."""
    x = np.ascontiguousarray(values, dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite source values")
    v = x.view("<u4")
    out = ((v + 0x7FFF + ((v >> 16) & 1)) >> 16).astype("<u2")
    if (out & 0x7F80 == 0x7F80).any():
        raise ValueError("BF16 overflow")
    return out
