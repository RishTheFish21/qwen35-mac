"""Plan and replay mixed Qwen4 projections with only one transient bank at a time."""

from __future__ import annotations

from itertools import product
from math import ceil

from .joint import Frontier, Option
from .qwen4_store import REVISION

LAYERS = 40
UNIT = 256 * 2048 * 512 // 8
LEX_ROWS = 11520222192 // 72
FIXED_BYTES = 1621875968
REFERENCE = 31261491440
MENU = tuple("".join(v) for v in product("43", repeat=3))


def bank_bytes(key):
    """Three independently coded projections, two BF16 numbers per 64 weights."""
    if key not in MENU:
        raise ValueError("Invalid Qwen4 projection choice")
    return (2 * sum(map(int, key)) + 3) * UNIT // 2


def payload(plan, lexical):
    if lexical not in (2, 3, 4) or len(plan) != LAYERS:
        raise ValueError("Invalid lexical bit width or layer count")
    sizes = [bank_bytes(key) for key in plan]
    lex = (16 * lexical + 8) * LEX_ROWS
    total = FIXED_BYTES + sum(sizes) + lex
    return {
        "fixed_bytes": FIXED_BYTES,
        "lexical_bytes": lex,
        "expert_bytes": sum(sizes),
        "payload": total,
        "fraction_saved": 1 - total / REFERENCE,
        "converted": sum(key.count("3") for key in plan),
    }


def allocate(penalties, lexical=2, minimum_saved=0.20):
    """Choose full switch-MLP banks using the summed relative mean-square proxy."""
    if len(penalties) != LAYERS or not 0 <= minimum_saved < 1:
        raise ValueError("Invalid Qwen4 plan target")
    full = payload(["444"] * LAYERS, lexical)
    need = max(
        0, ceil((REFERENCE * minimum_saved - (REFERENCE - full["payload"])) / UNIT)
    )
    if need > LAYERS * 3:
        raise ValueError("Requested reduction is infeasible")
    budget = full["expert_bytes"] - need * UNIT
    menus = [
        [Option(key, bank_bytes(key), 0, float(row[key])) for key in MENU]
        for row in penalties
    ]
    solution = Frontier(menus, budget, 0).best(budget, 0)
    if solution is None:
        raise ArithmeticError("No mixed plan fits the requested bytes")
    keys = [o.key for o in solution.options]
    return {
        "revision": REVISION,
        "plan": keys,
        "lexical_bits": lexical,
        "penalty": solution.penalty,
        **payload(keys, lexical),
    }


def repack(triple, bits):
    """Compress one bank in small strips, preserving MLX group boundaries and BF16 scales."""
    import mlx.core as mx

    if bits == 4:
        return triple
    if bits != 3 or len(triple) != 3:
        raise ValueError("Only 4 to 3-bit expert conversion is supported")
    parts = []
    for i in range(0, len(triple[0]), 16):
        full = mx.dequantize(*(x[i : i + 16] for x in triple), group_size=64, bits=4)
        part = mx.quantize(full, group_size=64, bits=bits)
        mx.eval(*part)
        parts.append(part)
    result = tuple(
        mx.concatenate(column, axis=0) for column in zip(*parts, strict=True)
    )
    mx.eval(*result)
    return result


def lexical_codes(values, bits):
    """Pack independent 128-channel head rows. Fitting never uses the other inputs."""
    import mlx.core as mx

    from .grids import fit

    rows = values.reshape(-1, 128)
    if bits not in (2, 3):
        raise ValueError("Expected compressed lexical rows")
    return fit(rows, mx.ones((128,)), bits, 64, rounds=3)


class PackedLexical:
    def __init__(self, source, bits):
        self.source = source
        self.bits = bits

    @property
    def requested(self):
        return self.source.requested

    def embed(self, ids, history=()):
        import mlx.core as mx

        values, state = self.source.embed(ids, history)
        if not len(ids):
            return values, state
        triple = lexical_codes(values, self.bits)
        result = mx.dequantize(*triple, group_size=64, bits=self.bits)
        return result.astype(values.dtype).reshape(values.shape), state


def attach(model, keys, lexical):
    """Use the same packed triples for grouped scoring and single-prompt verification."""
    payload(keys, lexical)
    if len(model.layers) != LAYERS or any(
        block.slots.capacity for block in model.layers
    ):
        raise ValueError(
            "Use zero resident expert slots for transient mixed evaluation"
        )
    if lexical != 4:
        model.store.lexical = PackedLexical(model.store.lexical, lexical)
    for layer, key in zip(model.layers, keys, strict=True):
        if key == "444":
            continue
        layer.slots.bits = tuple(map(int, key))

        def converted(data, original=layer.weights, bits=layer.slots.bits):
            return [
                repack(triple, b)
                for triple, b in zip(original(data), bits, strict=True)
            ]

        layer.weights = converted
