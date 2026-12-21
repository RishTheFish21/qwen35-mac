"""Plan an existing mixed-precision text bundle from its actual byte layout.

This module is CPU-only. Saved placements can select rows but can never
increase the host memory limit or change a precision or model file.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from nanoquant_mlx import active_budget as budget
from nanoquant_mlx import active_bundle as bundle
from nanoquant_mlx.active_banks import fingerprint, read

VERSION = "modellab-qwen4-placement-v1"
SERIES = "modellab-qwen4-placement-list-v1"
LAUNCH_RESERVE = 384 * budget.MIB


def capacities(values):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != budget.LAYERS
        or any(type(n) is not int or not 0 <= n <= 256 for n in values)
    ):
        raise ValueError("Expected forty valid expert slot counts")
    return tuple(values)


def save_plan(key, context, rows):
    if (
        not isinstance(key, str)
        or not bundle.HEX.fullmatch(key)
        or type(context) is not int
        or not 1 <= context <= 16384
    ):
        raise ValueError("Invalid profile identity or context")
    body = {
        "format": VERSION,
        "model_sha256": key,
        "context": context,
        "slots": list(capacities(rows)),
    }
    return {**body, "sha256": fingerprint(body)}


def load_plan(path, key, context):
    return _single(read(Path(path)), key, context)


def _single(record, key, context):
    if (
        not isinstance(record, dict)
        or record.get("context") != context
        or type(record.get("context")) is not int
        or record != save_plan(key, context, record.get("slots"))
    ):
        raise ValueError("Placement must match this bundle and context exactly")
    return capacities(record["slots"])


def save_preferences(key, context, layouts):
    """Bind a preference order to one immutable profile. No memory budget is imported."""
    if not isinstance(layouts, (list, tuple)) or not 1 <= len(layouts) <= 32:
        raise ValueError("Expected one to 32 ordered cache choices")
    options = [save_plan(key, context, group)["slots"] for group in layouts]
    if len(set(map(tuple, options))) != len(options):
        raise ValueError("Duplicate cache choice")
    body = {
        "format": SERIES,
        "model_sha256": key,
        "context": context,
        "layouts": options,
    }
    return {**body, "sha256": fingerprint(body)}


def load_preferences(path, key, context):
    record = read(Path(path))
    if not isinstance(record, dict) or record.get("format") != SERIES:
        return (_single(record, key, context),)
    if (
        type(record.get("context")) is not int
        or record.get("format") != SERIES
        or save_preferences(key, context, record.get("layouts")) != record
    ):
        raise ValueError("Placement list must match this bundle and context exactly")
    return tuple(capacities(r) for r in record["layouts"])


@dataclass(frozen=True)
class Shape:
    key: str
    codes: tuple[str, ...]
    static_extra: int
    lookup_bits: int
    lookup_bytes: int
    prompt_span: int | None = None
    stream_embedding: bool = False
    prefetch_prompt: bool = False
    embedding_unit: int = 0
    vocabulary: int = 0
    temporary_local: bool = False
    prompt_order: str = "standard"

    def __post_init__(self):
        if (
            not isinstance(self.key, str)
            or not bundle.HEX.fullmatch(self.key)
            or type(self.codes) is not tuple
            or len(self.codes) != budget.LAYERS
            or any(
                type(c) is not str or len(c) != 3 or not set(c) <= set("234")
                for c in self.codes
            )
            or type(self.static_extra) is not int
            or self.static_extra < 0
            or type(self.lookup_bytes) is not int
            or self.lookup_bytes < 1
            or self.lookup_bytes % bundle.row_size(self.lookup_bits) != 0
            or type(self.stream_embedding) is not bool
            or type(self.temporary_local) is not bool
            or self.prompt_order
            not in (
                "standard",
                "grouped",
                "demand",
                "sorted-exact",
                "sorted-bf16",
                "sorted-fp16",
            )
            or type(self.prefetch_prompt) is not bool
            or self.prefetch_prompt
            and self.prompt_span is None
            or type(self.embedding_unit) is not int
            or type(self.vocabulary) is not int
            or self.stream_embedding
            and (
                self.embedding_unit not in (1152, 1408, 1664, 2176, 4096)
                or self.vocabulary != 248320
            )
            or self.prompt_span is not None
            and (
                type(self.prompt_span) is not int
                or self.prompt_span not in (2048, 4096, 8192)
            )
        ):
            raise ValueError("Invalid mixed model layout")

    @classmethod
    def from_folder(cls, folder):
        from .active_token_rows import price

        pin, info = bundle.inspect_bundle(folder)
        sizes = info[3]
        table = sum(sizes[bundle.lookup_filename(i)] for i in range(16))
        shape = cls(
            pin["sha256"],
            tuple(info[4]),
            sizes[bundle.STATIC_FILE] - budget.STATIC,
            pin["recipe"]["lookup"]["bits"],
            table,
            embedding_unit=price(info[2], info[6], info[1].vocab)["unit"],
            vocabulary=info[1].vocab,
        )
        if shape.payload != pin["payload"]:
            raise ValueError("Physical component sizes disagree with the memory plan")
        return shape

    @property
    def widths(self):
        return tuple(2048 * 512 * (2 * sum(map(int, c)) + 3) // 16 for c in self.codes)

    @property
    def payload(self):
        return (
            self.lookup_bytes
            + budget.STATIC
            + self.static_extra
            + 256 * sum(self.widths)
        )

    def estimate(self, rows, context):
        # Count actual cached bytes. BF16 rows do not carry scales or bias.
        rows = capacities(rows)
        est = budget.layout_estimate(
            rows,
            context,
            codes=self.codes,
            static_extra=self.static_extra,
            lookup_bits=self.lookup_bits,
        )
        if est["lexical_payload"] != 4096 * bundle.row_size(self.lookup_bits):
            raise ArithmeticError("Lookup cache byte mismatch")
        if est["expert_bytes"] != sum(
            a * b for a, b in zip(self.widths, rows, strict=True)
        ) or est["temporary_bank"] != max(
            (256 * w for w, n in zip(self.widths, rows, strict=True) if n < 256),
            default=0,
        ):
            raise ArithmeticError("Wrong expert or temporary memory")
        scratch = 0
        if self.prompt_span is not None:
            from .active_prompt_span import extra_bytes

            if self.prompt_span > context:
                raise ValueError("Prompt span exceeds the context length")
            scratch = extra_bytes(self.prompt_span)
        if self.prefetch_prompt:
            # In addition to the current layer's temporary bank allow one
            # pending full bank, the queued GPU graph and route indices.
            scratch += 256 * max(self.widths) + 96 * budget.MIB
        # One temporary bank was already counted. Reserve extra room for
        # asynchronous work and restoring the original weighted call order.
        if self.prompt_order in ("grouped", "demand"):
            scratch += 320 * budget.MIB
        if self.prompt_order in ("sorted-exact", "sorted-bf16", "sorted-fp16"):
            scratch += 384 * budget.MIB
        est["prefetch_prompt"] = self.prefetch_prompt
        est["prompt_span"] = self.prompt_span
        est["prompt_workspace"] = scratch
        est["estimated_peak"] += scratch
        est["stream_embedding"] = self.stream_embedding
        est["embedding_cache_bytes"] = 0
        est["embedding_workspace"] = 0
        est["embedding_table_bytes"] = self.embedding_unit * self.vocabulary
        if self.stream_embedding:
            from .active_token_rows import CAPACITY, OVERHEAD

            full = est["embedding_table_bytes"]
            reserved = self.embedding_unit * CAPACITY
            if not reserved + OVERHEAD < full < est["static_bytes"]:
                raise ValueError("Invalid streamed input budget")
            est["embedding_cache_bytes"] = reserved
            est["embedding_workspace"] = OVERHEAD
            est["static_bytes"] -= full
            est["retained_weights"] += reserved - full
            est["estimated_peak"] += reserved + OVERHEAD - full
        est["temporary_expert_bytes"] = 0
        if self.temporary_local:
            from .active_local import WORKSPACE

            est["temporary_expert_bytes"] = sum(self.widths) * 256
            est["estimated_peak"] += WORKSPACE
        return est


def resolve(
    shape,
    *,
    context,
    headroom,
    ram,
    pressure,
    ceiling,
    rows=None,
    uniform=None,
    preferences=None,
):
    """Resolve an exact named layout or the largest feasible uniform fallback.

    Test the full bank separately. A 256-slot bank stops needing overflow
    space and can cost less in total than its 255-slot counterpart.
    """
    if (
        type(context) is not int
        or not 1 <= context <= 16384
        or type(pressure) is not int
        or pressure != 1
        or any(type(v) is not int or v < 1 for v in (headroom, ram, ceiling))
        or headroom > ram
        or sum(v is not None for v in (rows, uniform, preferences)) > 1
        or (
            uniform is not None
            and (type(uniform) is not int or not 0 <= uniform <= 256)
        )
    ):
        raise ValueError("Unsafe host, context or conflicting cache constraints")
    if preferences is not None:
        options = save_preferences(shape.key, context, preferences)["layouts"]
        policy = "placement" if len(options) == 1 else "adaptive-placement"
        choices = map(capacities, options)
    elif rows is not None:
        policy = "placement"
        choices = (capacities(rows),)
    elif uniform is not None:
        policy = "uniform"
        choices = ((uniform,) * 40,)
    else:
        policy = "auto"
        # Slot counts below eight cannot retain even the current request.
        choices = ((n,) * 40 for n in (*range(256, 7, -1), 0))
    for slots in choices:
        est = shape.estimate(slots, context)
        quote = budget.study_estimate(est["estimated_peak"])
        if (
            quote["limit"] > min(ceiling, ram * 7 // 10)
            or quote["min_headroom"] > headroom
        ):
            continue
        actual = budget.study_budget(
            estimate_bytes=est["estimated_peak"],
            headroom=headroom,
            ram=ram,
            pressure=pressure,
            current_ceiling=ceiling,
        )
        if actual != quote:
            raise ArithmeticError("Host guard and memory preview disagree")
        return {
            **est,
            "guard": quote["limit"],
            "min_headroom": quote["min_headroom"],
            "forecast_slack": quote["forecast_slack"],
            "headroom": headroom,
            "ram": ram,
            "context": context,
            "slots": sum(slots) / 40,
            "layer_slots": list(slots),
            "full_layers": slots.count(256),
            "layer_codes": list(shape.codes),
            "lookup_bits": shape.lookup_bits,
            "lookup_file_bytes": shape.lookup_bytes,
            "storage": "bundle-v2",
            "payload": shape.payload,
            "model_sha256": shape.key,
            "policy": policy,
            "prefill_order": shape.prompt_order,
        }
    raise ValueError(
        "Insufficient guarded memory for this Qwen configuration. Use fewer slots or retry with more headroom."
    )


def make_slots(store, layer, capacity):
    from nanoquant_mlx.active_archive import ArchiveSlots
    from nanoquant_mlx.active_canonical import Canonical

    slots = (Canonical if capacity == 256 else ArchiveSlots)(store, layer, capacity)
    if (
        slots.bits != tuple(map(int, store.plan[layer]))
        or slots.unit * 256 != store.sizes[bundle.bank_filename(layer)]
    ):
        raise ValueError("Cache did not match the packed bank")
    return slots


def describe(args, *, ceiling, launching=True):
    from nanoquant_mlx.mac.guard import pressure, sysctl, vm

    if (
        args.mixed
        or args.policy not in ("uniform", "auto")
        or args.prefill_order
        not in (
            "auto",
            "standard",
            "grouped",
            "demand",
            "sorted-exact",
            "sorted-bf16",
            "sorted-fp16",
        )
    ):
        raise ValueError(
            "A v2 bundle fixes its weights. Use the automatic policy, --slots, or --placement."
        )
    shape = replace(
        Shape.from_folder(args.folder),
        prompt_span=getattr(args, "prompt_span", None),
        stream_embedding=getattr(args, "stream_embedding", False),
        prefetch_prompt=getattr(args, "prefetch_prompt", False),
        temporary_local=getattr(args, "temporary_local", False),
        prompt_order="standard" if args.prefill_order == "auto" else args.prefill_order,
    )
    requested = getattr(args, "placement", None)
    if requested and (args.slots is not None or args.policy != "auto"):
        raise ValueError("Use a placement by itself")
    choices = (
        load_preferences(requested, shape.key, args.context) if requested else None
    )
    status = vm()
    headroom = status["free"] + status["files"]
    # A cache chosen up to the last available quantum can fail between the
    # launcher snapshot and guard startup. Account for that interval once,
    # only when the allocator is allowed to choose a smaller cache. The worker
    # has its own live check and cannot grow past the parent guard ceiling.
    adaptive = args.slots is None and (choices is None or len(choices) > 1)
    reserve = LAUNCH_RESERVE if launching and adaptive else 0
    if headroom <= reserve:
        raise ValueError("Insufficient headroom for Qwen startup")
    chosen = resolve(
        shape,
        context=args.context,
        pressure=pressure(),
        ram=sysctl("hw.memsize", "=Q"),
        headroom=headroom - reserve,
        ceiling=ceiling,
        preferences=choices,
        uniform=args.slots,
    )
    if shape.temporary_local:
        from .active_local import destination

        destination(args.folder, chosen["temporary_expert_bytes"])
    chosen.update(headroom=headroom, launch_reserve=reserve)
    params = {"capacity": chosen["layer_slots"], "factory": make_slots}
    if shape.stream_embedding:
        params["stream_embedding"] = True
    return chosen, params
