"""Convert static projections in original BF16 row order with family-specific widths."""

from __future__ import annotations

import numpy as np
from convert import pack, ranges
from nanoquant_mlx import active_static
from refit import common
from share import parts

bundle = pack.bundle


def assignments(catalog, desc):
    families = desc["recipe"]["static"]
    if (
        not families
        or set(families) - set(active_static.AFFINE_FAMILIES)
        or any(
            type(v["bits"]) is not int or v["bits"] not in (5, 6, 8)
            for v in families.values()
        )
    ):
        raise ValueError("Unexpected projection family or width")
    mapped = {}
    for key in catalog["matrices"]:
        group = active_static.group(key)
        if group in families:
            mapped[key] = families[group]["bits"]
    if len(mapped) != sum(active_static.AFFINE_FAMILIES[k] for k in families):
        raise ValueError("Missing original projections")
    return mapped


def quantize(raw, width, bits):
    import mlx.core as mx

    if (
        type(bits) is not int
        or bits not in (5, 6, 8)
        or type(width) is not int
        or width <= 0
        or width % 64
        or len(raw) % (width * 2)
    ):
        raise ValueError("Unexpected row geometry")
    if bits == 6:
        return pack.quantize(raw, width)
    rows = np.frombuffer(raw, dtype="<u2").reshape(-1, width)
    if not 1 <= len(rows) <= 1024 or ((rows & 0x7F80) == 0x7F80).any():
        raise ValueError("Require finite BF16 rows")
    w, s, b = mx.quantize(
        mx.view(mx.array(rows), mx.bfloat16), group_size=64, bits=bits, mode="affine"
    )
    mx.eval(w, s, b)
    if (w.dtype, s.dtype, b.dtype) != (mx.uint32, mx.bfloat16, mx.bfloat16):
        raise ValueError("Inconsistent quantizer types")
    return np.array(w), np.array(mx.view(s, mx.uint16)), np.array(mx.view(b, mx.uint16))


def write(fd, reader, source, fields, pieces, choices, guard):
    selected = {k[:-6] + p for k in choices for p in pack.PARTS}
    fixed = {k: v for k, v in fields.items() if v.file == bundle.STATIC_FILE}
    if not selected <= fixed.keys():
        raise ValueError("Missing static tensors")
    n = 0
    for key, field in fixed.items():
        if key in selected:
            continue
        old = source[key]
        if old.shape != field.shape or old.dtype != field.dtype:
            raise ValueError("Unconverted tensor changed layout")
        for i in range(0, field.size, pack.CHUNK):
            size = min(pack.CHUNK, field.size - i)
            raw = reader.read(old.file, old.offset + i, size)
            ranges.pwrite(fd, field.offset + i, raw)
            n += len(raw)

    def offset(k):
        return min(v[1] for v in pieces.catalog["matrices"][k])

    for j, key in enumerate(sorted(choices, key=offset)):
        if not j % 16:
            guard()
        rows, packed = source[key].shape
        width = packed * 8
        for first, raw in pieces.rows(key, rows, width):
            for part, arr in zip(
                pack.PARTS, quantize(raw, width, choices[key]), strict=True
            ):
                f = fixed[key[:-6] + part]
                if (
                    not arr.flags.c_contiguous
                    or arr.shape[1:] != f.shape[1:]
                    or arr.nbytes != f.width * len(arr)
                    or first + len(arr) > f.shape[0]
                ):
                    raise ValueError("Wrong quantized tensor layout")
                ranges.pwrite(fd, f.offset + first * f.width, arr)
                n += arr.nbytes
    if n != sum(x.size for x in fixed.values()):
        raise ValueError("Static file has incomplete coverage")


def build(community, blocks, out, desc, guard):
    from nanoquant_mlx.mac.common import limits

    limits()
    catalog = pack.catalog()
    prior, geometry = bundle.inspect_bundle(community)
    if prior != pack.template(catalog, "community")[1]:
        raise ValueError("Community changed")
    _, _, fields, sizes, *_ = bundle.geometry(out, desc["recipe"])
    bundle.validate_manifest(desc, sizes)
    name = bundle.STATIC_FILE
    rec = prior["files"][name]
    choices = assignments(catalog, desc)
    pieces = ranges.Pieces(catalog, blocks)
    src = community / name
    identity = common.verify(src, rec["bytes"], rec["sha256"])
    with src.open("rb", buffering=0) as f:
        reader = parts.FixedReader(f, rec["bytes"])
        if reader.identity != identity:
            raise ValueError("Changed Community source")
        generated = pack.component(
            out,
            name,
            sizes[name],
            desc["files"][name]["sha256"],
            lambda fd: write(fd, reader, geometry[2], fields, pieces, choices, guard),
            guard,
        )
        reader.check()
    if generated:
        import mlx.core as mx

        mx.clear_cache()
    return len(choices)
