"""Use complete compressed gate/up banks and a bounded cache of the remaining rows.

The 4-bit files are the rebuild source. This lets a machine with little spare disk
exercise the precision plan through its normal prefill and decode path.
"""

from __future__ import annotations

from functools import partial

from .active_budget import ROW_BYTES
from .active_glu import ScoredSlots
from .active_mix import PackedLexical, payload, repack
from .qwen4_store import DTYPES, REVISION, anonymous

PAIR_BYTES = 224 << 20


def validate(profile, mode):
    if mode not in ("compact", "expanded"):
        raise ValueError("Invalid residency profile")
    keys, lexical = profile["plan"], profile["lexical_bits"]
    layout = profile[mode]
    slots = layout["slots"]
    if (
        profile["revision"] != REVISION
        or lexical != 2
        or len(keys) != 40
        or len(slots) != 40
        or any(key not in ("334", "444") for key in keys)
        or keys.count("334") != 17
        or any(type(s) is not int or not 8 <= s <= 144 for s in slots)
    ):
        raise ValueError("Unsupported 35B mixed layout")
    expected = (66 if mode == "compact" else 82) * 40 * ROW_BYTES
    size = sum(
        PAIR_BYTES + count * ROW_BYTES // 3 if key == "334" else count * ROW_BYTES
        for key, count in zip(keys, slots, strict=True)
    )
    if (
        size > expected
        or layout["expert_budget"] != expected
        or layout["expert_bytes"] != size
    ):
        raise ValueError("Different expert budget")
    return payload(keys, lexical)


def pack_projection(store, fields):
    from .qwen4_model import wrap

    if len(fields) != 3:
        raise ValueError("Expected three fields per expert projection")
    n = fields[0].shape[0]
    bank = [anonymous(f.shape, DTYPES[f.dtype]) for f in fields]
    store.read_fields(fields, bank, [(j, j) for j in range(n)])
    packed = repack([wrap(a, f.dtype) for a, f in zip(bank, fields, strict=True)], 3)
    if sum(x.nbytes for x in packed) != PAIR_BYTES // 2:
        raise ArithmeticError("Wrong size after compacting a gate/up projection")
    return packed


class HotDown(ScoredSlots):
    """Keep the canonical 256 gate and up rows, caching down rows by local slot."""

    def __init__(self, store, i, capacity):
        super().__init__(store, i, 0)
        fields = self.fields
        self.gate = pack_projection(store, fields[:3])
        self.up = pack_projection(store, fields[3:6])
        self.fields = fields[6:]
        self.bits = (3, 3, 4)
        self.capacity = capacity
        self.unit = sum(f.width for f in self.fields)
        self.data = self.allocate(capacity)
        store.stats["packed_gate_up_bytes"] += PAIR_BYTES


def finish(slots, work, bank, positions):
    import mlx.core as mx
    from mlx import nn

    from .qwen4_model import inject

    h, x, gain, probs, base, choices = work
    a = x[..., None, None, :]
    ids = mx.array(choices)
    gate = mx.gather_qmm(
        a, *slots.gate, rhs_indices=ids, transpose=True, group_size=64, bits=3
    )
    up = mx.gather_qmm(
        a, *slots.up, rhs_indices=ids, transpose=True, group_size=64, bits=3
    )
    y = mx.gather_qmm(
        nn.silu(gate) * up,
        *bank[0],
        rhs_indices=mx.array(positions),
        transpose=True,
        group_size=64,
        bits=4,
    ).squeeze(-2)
    routed = mx.sum(y * probs[..., None], axis=-2).astype(x.dtype)
    return inject(h, routed + base, gain)


def build(store, profile, mode="expanded", context=2048):
    from .qwen4_model import Model

    validate(profile, mode)
    keys = profile["plan"]
    layout = profile[mode]

    def factory(s, i, n):
        return (HotDown if keys[i] == "334" else ScoredSlots)(s, i, n)

    store.lexical = PackedLexical(store.lexical, 2)
    model = Model(store, context=context, capacity=layout["slots"], factory=factory)
    used = store.stats["packed_gate_up_bytes"]
    for block in model.layers:
        used += block.slots.unit * block.slots.capacity
        if isinstance(block.slots, HotDown):
            block.finish = partial(finish, block.slots)
    if used != layout["expert_bytes"]:
        raise ArithmeticError("Allocated different expert payload")
    return model
