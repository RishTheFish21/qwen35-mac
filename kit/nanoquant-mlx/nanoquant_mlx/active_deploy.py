"""Build the control, in-memory mixed weights, or a packed Qwen4 model."""

from __future__ import annotations

from pathlib import Path

from .active_budget import GUARD, ROW_BYTES, live_plan
from .active_resident import validate
from .qwen4_store import Store, read_json

PROFILE = Path(__file__).parent / "mac/q35-mixed.json"


def archived(args):
    return (args.folder / "packed.json").is_file()


def bundled(args):
    if not archived(args):
        return False
    from .active_banks import read
    from .active_bundle import FORMAT

    info = read(args.folder / "packed.json")
    if not isinstance(info, dict) or not info:
        raise ValueError("Invalid Qwen4 archive metadata")
    return info.get("format") == FORMAT


def store_type(args):
    if bundled(args):
        from .active_bundle import Bundle

        return Bundle
    if archived(args):
        from .active_archive import Archive

        return Archive
    return Store


def describe(args, *, ceiling=GUARD, launching=True):
    if bundled(args):
        from .active_bundle_policy import describe as plan_bundle

        return plan_bundle(args, ceiling=ceiling, launching=launching)
    if getattr(args, "temporary_local", False):
        raise ValueError("Temporary local experts require a v2 bundle")
    if getattr(args, "placement", None):
        raise ValueError("A saved placement requires a v2 bundle")
    if getattr(args, "prompt_span", None) is not None:
        raise ValueError("A grouped prompt requires a v2 bundle")
    if getattr(args, "stream_embedding", False):
        raise ValueError("Streamed input embeddings require a v2 bundle")
    packed = archived(args)
    if (args.mixed or packed) and args.policy in ("best", "baseline"):
        raise ValueError("Ranked calibration applies to the standard 4-bit store")
    report, params = live_plan(args)
    order = getattr(args, "prefill_order", "auto")
    if order not in ("auto", "standard", "locality"):
        raise ValueError("Unknown prompt order")
    tested = (
        not (args.mixed or packed)
        and report["policy"] == "expanded"
        and report["context"] <= 2048
    )
    if order == "locality" and not tested:
        raise ValueError(
            "Locality order requires the expanded 4-bit preset and context up to 2048"
        )
    report["prefill_order"] = (
        "locality" if tested and order != "standard" else "standard"
    )
    if packed:
        from .active_archive import ArchiveSlots
        from .active_mix import bank_bytes

        profile = read_json(args.folder / "packed.json")
        if len(profile["plan"]) != 40:
            raise ValueError("Wrong packed plan")
        weight = sum(
            n * bank_bytes(key) // 256
            for n, key in zip(report["layer_slots"], profile["plan"], strict=True)
        )
        report["storage"] = "archive"
        params["factory"] = ArchiveSlots
    elif args.mixed:
        if args.slots is not None or args.policy == "uniform":
            raise ValueError("Use --policy auto, direct or expanded with --mixed")
        if report["available_slots"] < 66:
            raise ValueError(
                "Insufficient space to retain 3-bit projections. Use the 4-bit default with a smaller cache."
            )
        mode = "expanded" if report["policy"] == "expanded" else "compact"
        profile = read_json(PROFILE)
        validate(profile, mode)
        layout = profile[mode]
        weight = layout["expert_bytes"]
        if weight > report["slots"] * 40 * ROW_BYTES:
            raise ValueError("Mixed plan exceeds the live allocation")
        params = {"mode": mode, "profile": profile}
        report.update(
            policy="mixed-" + mode,
            storage="rebuild",
            layer_slots=layout["slots"],
            slots=sum(layout["slots"]) / 40,
        )
    else:
        report["storage"] = "control"
        return report, params
    difference = weight - report["expert_bytes"]
    for key in ("retained_weights", "expert_bytes", "estimated_peak"):
        report[key] += difference
    return report, params


def instantiate(store, args, report, params):
    if report["storage"] == "bundle-v2" and (
        store.pin["sha256"] != report["model_sha256"]
        or list(store.plan) != report["layer_codes"]
        or params["capacity"] != report["layer_slots"]
        or params.get("stream_embedding", False)
        != report.get("stream_embedding", False)
        or params.get("stream_embedding", False)
        != getattr(args, "stream_embedding", False)
    ):
        raise ValueError("Changed Qwen4 bundle or layer plan")
    order = report.get("prefill_order", "standard")
    selected = getattr(args, "prefill_order", "auto")
    experimental = ("grouped", "demand", "sorted-exact", "sorted-bf16", "sorted-fp16")
    if (order in experimental or selected in experimental) and (
        order != selected or report["storage"] != "bundle-v2" or args.chunk != 96
    ):
        raise ValueError("Unplanned prompt ordering")
    local = report.get("temporary_expert_bytes", 0)
    if bool(local) != getattr(args, "temporary_local", False) or (
        local and report["storage"] != "bundle-v2"
    ):
        raise ValueError("Unplanned temporary storage change")
    if local:
        from .active_local import install

        install(store, local)
    if report["storage"] == "rebuild":
        from .active_resident import build

        model = build(store, **params, context=args.context)
    else:
        from .qwen4_model import Model

        model = Model(store, context=args.context, **params)
    model.prefill_order = order
    if report.get("prefill_order") == "locality":
        from .active_order import configure

        configure(model, "locality")
    if report.get("prompt_span") is not None:
        if (
            report["storage"] != "bundle-v2"
            or report["prompt_span"] != args.prompt_span
        ):
            raise ValueError("Unplanned prompt span")
        model.prompt_span = report["prompt_span"]
    if report.get("prefetch_prompt"):
        if not getattr(args, "prefetch_prompt", False) or not report.get("prompt_span"):
            raise ValueError("Unplanned full-bank prefetch")
        model.prefetch_prompt = True
    used = store.stats["packed_gate_up_bytes"] + sum(
        b.slots.unit * b.slots.capacity for b in model.layers
    )
    if used != report["expert_bytes"]:
        raise ArithmeticError("The expert allocation disagrees with the memory plan")
    if report.get("stream_embedding"):
        from .active_token_rows import CAPACITY, TokenRows

        if (
            not isinstance(model.embedding, TokenRows)
            or model.embedding.unit * CAPACITY != report["embedding_cache_bytes"]
            or model.embedding.unit * model.embedding.vocab
            != report["embedding_table_bytes"]
        ):
            raise ArithmeticError(
                "Input embedding allocation differs from the memory plan"
            )
    if (
        report["storage"] == "bundle-v2"
        and store.stats["static_bytes"] != report["static_bytes"]
    ):
        raise ArithmeticError("Static bytes differ from the bundle memory plan")
    return model
