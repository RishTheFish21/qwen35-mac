import numpy as np
from nanoquant_mlx.active_banks import PARTS
from .q35_affine import Grid


def encode_row(desc, ops):
    if len(ops) != 3:
        raise ValueError("Missing expert projection")
    for op, meta in zip(ops, desc["components"], strict=True):
        if not isinstance(op, Grid) or op.bits != meta["bits"]:
            raise ValueError("Unexpected projection or bit depth")
        for name, part in zip(PARTS, meta["fields"], strict=True):
            a = getattr(op, name)
            if list(a.shape) != part["shape"] or a.nbytes != part["bytes"]:
                raise ValueError("Wrong packed projection shape")
            yield memoryview(np.ascontiguousarray(a)).cast("B")
