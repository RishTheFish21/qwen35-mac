"""Conservative estimator for a single Qwen4 35B text generation worker."""

from __future__ import annotations

GIB = 1 << 30
MIB = 1 << 20
ROW_BYTES = 1769472
STATIC = 1621875968
LAYERS = 40
GUARD = 10 * GIB
MIN_HEADROOM = 5.5 * GIB


def estimate(rows, context):
    if type(rows) is int:
        rows = [rows] * LAYERS
    if (
        len(rows) != LAYERS
        or any(type(n) is not int or not 0 <= n <= 256 for n in rows)
        or not 1 <= context <= 16384
    ):
        raise ValueError("Invalid Qwen4 placement or context")
    resident = sum(rows) * ROW_BYTES
    lexical = 4096 * 72
    recurrent = 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) + 9 * 8192 * 2
    attention = 10 * context * 2 * 2 * 256 * 2
    index = 10 * (context // 4 + context % 4) * 128 * 2 if context > 2048 else 0
    scratch = 256 * ROW_BYTES
    # Conservative allowance for Python, tokenization, local allocator and
    # graph scratch. The OS file cache is outside the process accounting.
    allowance = 1024 * MIB
    accounted = STATIC + resident + lexical + recurrent + attention + index
    return {
        "retained_weights": STATIC + resident,
        "expert_bytes": resident,
        "static_bytes": STATIC,
        "lexical_payload": lexical,
        "gdn_and_convolution": recurrent,
        "kv": attention,
        "index": index,
        "temporary_bank": scratch,
        "other_allowance": allowance,
        "estimated_peak": accounted + scratch + allowance,
        "guard": GUARD,
    }


def slots_for(headroom, context):
    """Uniform slots with guard and live system headroom checked separately."""
    if headroom < MIN_HEADROOM:
        return None
    spare = min(GUARD - estimate(0, context)["estimated_peak"], headroom - MIN_HEADROOM)
    return min(88, max(0, int(spare // (LAYERS * ROW_BYTES))))


def plan(folder, *, context, policy, slots, headroom, ram, pressure):
    """Resolve one allocation without creating a Metal context or touching model weights."""
    from pathlib import Path

    from .active_glu import ScoredSlots, direct_layout
    from .qwen4_store import placement

    fits = slots_for(headroom, context)
    if pressure != 1 or fits is None or GUARD > ram * 0.70:
        raise ValueError(
            "Insufficient free and reclaimable memory for guarded Qwen4 generation."
        )
    if slots is not None:
        if policy not in ("auto", "uniform") or not 0 <= slots <= 88:
            raise ValueError("--slots requires a uniform cache between 0 and 88.")
        policy = "uniform"
    if policy == "auto":
        # Reserve the extra GiB of the larger layout for machines with room for file cache.
        if fits >= 82 and ram >= 24 * GIB:
            policy = "expanded"
        else:
            policy = "uniform"
    if policy == "uniform":
        resolved = {"capacity": min(66 if slots is None else slots, fits)}
    elif policy in ("direct", "expanded"):
        rows = direct_layout(
            Path(__file__).parent / "mac/q35.json", expanded=policy == "expanded"
        )
        if sum(rows) > 40 * fits:
            raise ValueError("Requested Qwen4 cache does not fit. Try --policy auto.")
        resolved = {"capacity": rows, "factory": ScoredSlots}
    elif policy in ("baseline", "best"):
        if not (folder.parent / "placement.json").is_file():
            raise ValueError(
                "This experimental layout requires a local Qwen4 placement run."
            )
        resolved = placement(folder, policy, fits)
    else:
        raise ValueError("Unknown Qwen4 cache policy")
    rows = resolved["capacity"]
    costs = estimate(rows, context)
    if costs["estimated_peak"] > GUARD:
        raise ValueError("Qwen4 allocation exceeds the memory guard")
    report = {
        "policy": policy,
        "slots": rows if type(rows) is int else sum(rows) // 40,
        "layer_slots": rows if type(rows) is list else [rows] * 40,
        "context": context,
        "headroom": headroom,
        "ram": ram,
        "available_slots": fits,
        **costs,
    }
    return report, resolved


def live_plan(args):
    from .mac.guard import pressure, sysctl, vm

    info = vm()
    return plan(
        args.folder,
        context=args.context,
        policy=args.policy,
        slots=args.slots,
        headroom=info["free"] + info["files"],
        ram=sysctl("hw.memsize", "=Q"),
        pressure=pressure(),
    )


# Additional reserves cover other applications and global allocations not owned by
# the worker. These are scheduling assumptions and never a claim of measured RAM.
DESKTOP_MARGIN = 2560 * MIB
MIN_SLACK = 256 * MIB


def layout_estimate(
    rows,
    context,
    *,
    codes=None,
    static_extra=0,
    lookup_bits=4,
    lookup_rows=4096,
    adapters=0,
    loading=0,
    optimizer=0,
    activations=0,
    backward=0,
    allowance=1024 * MIB,
):
    """Price affine banks and separate lifetimes. Inputs are bytes, except bits/rows."""
    base = estimate(rows, context)
    slots = [rows] * LAYERS if type(rows) is int else list(rows)
    if codes is None:
        codes = ["444"] * LAYERS
    if len(codes) != LAYERS or any(
        not isinstance(k, str) or len(k) != 3 or not set(k) <= set("23468")
        for k in codes
    ):
        raise ValueError("Need exactly forty gate/up/down bit triples")
    sizes = (
        static_extra,
        lookup_rows,
        adapters,
        loading,
        optimizer,
        activations,
        backward,
        allowance,
    )
    if (
        any(type(v) is not int or v < 0 for v in sizes)
        or type(context) is not int
        or type(lookup_bits) is not int
        or lookup_bits not in (2, 3, 4, 6, 8, 16)
    ):
        raise ValueError("Invalid byte budget or lookup format")
    # 512x2048 weights per projection, two 16-bit group parameters per 64 weights.
    widths = [
        [(512 * 2048 // 8) * int(b) + (512 * 2048 // 64) * 4 for b in k] for k in codes
    ]
    banks = [[v * n for v in w] for n, w in zip(slots, widths, strict=True)]
    expert = sum(map(sum, banks))
    layers = [sum(w) for w in widths]
    # At most one request overflows a partial bank at a time. Fully resident
    # banks may still require a temporary bank to be materialized during load.
    temp = max(
        (w * 256 for n, w in zip(slots, layers, strict=True) if n < 256), default=0
    )
    static = STATIC + static_extra
    fixed = static + expert + adapters + allowance
    lexical = lookup_rows * (256 if lookup_bits == 16 else 16 * lookup_bits + 8)
    state = lexical + base["gdn_and_convolution"] + base["kv"] + base["index"]
    peaks = {
        "load": fixed + loading,
        "inference": fixed + state + temp,
        "training": fixed + state + temp + optimizer + activations + backward
        if any((optimizer, activations, backward))
        else 0,
    }
    return {
        **base,
        "retained_weights": static + expert + adapters,
        "static_bytes": static,
        "expert_bytes": expert,
        "banks": banks,
        "lexical_payload": lexical,
        "temporary_bank": temp,
        "other_allowance": allowance,
        "adapters": adapters,
        "load_workspace": loading,
        "optimizer": optimizer,
        "activations": activations,
        "backward": backward,
        "phase_peak": peaks,
        "estimated_peak": max(peaks.values()),
    }


def study_estimate(estimate_bytes, underprediction=0):
    """Return forecast and reserves for planning. This does not authorize a run."""
    if (
        type(estimate_bytes) is not int
        or estimate_bytes <= 0
        or type(underprediction) is not int
        or underprediction < 0
    ):
        raise ValueError("Invalid memory forecast")
    quantum = GIB // 8
    slack = max(MIN_SLACK, underprediction, (estimate_bytes + 19) // 20)
    cap = ((estimate_bytes + slack + quantum - 1) // quantum) * quantum
    return {
        "forecast": estimate_bytes,
        "forecast_slack": cap - estimate_bytes,
        "limit": cap,
        "min_headroom": max(int(MIN_HEADROOM), cap + DESKTOP_MARGIN),
    }


def study_budget(
    *, estimate_bytes, headroom, ram, pressure, underprediction=0, current_ceiling=GUARD
):
    """Choose the smallest 1/8 GiB cap above the forecast with an error reserve."""
    if (
        any(
            type(x) is not int or x <= 0
            for x in (estimate_bytes, headroom, ram, current_ceiling)
        )
        or type(underprediction) is not int
        or underprediction < 0
        or pressure != 1
    ):
        raise ValueError("Invalid inputs or memory pressure above normal")
    result = study_estimate(estimate_bytes, underprediction)
    if (
        result["limit"] > min(current_ceiling, ram * 7 // 10)
        or headroom < result["min_headroom"]
    ):
        raise ValueError("Insufficient guarded memory for this experiment")
    return result
