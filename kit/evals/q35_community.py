"""Run a guarded local Qwen4 benchmark, optionally save a shareable JSON report.

Only built-in fixtures are accepted. The default is one short smoke test.
Use --preview for the schema without invoking the model. No upload step.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import plistlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import q35_device as device
import q35_protocol as protocol
from nanoquant_mlx import active_budget as budget
from nanoquant_mlx import active_deploy as deploy
from nanoquant_mlx import qwen4_chat as chat
from nanoquant_mlx.mac import guard
from nanoquant_mlx.mac.q35_api import QwenEngine
from q35_trials import atomic, inspect_guard, read

# Precisely sized inputs include the system / assistant markers. Reasoning is off.
TOPICS = (
    "an automatic greenhouse",
    "an inland ferry network",
    "a campus observatory",
    "a neighborhood repair shop",
    "a small wind farm",
    "a public library",
)
FILL = "The team recorded the equipment status, remaining material, weather and inspection dates. "
QUESTION = "Write a practical field guide with at least ten numbered steps, examples and a final checklist. Give enough detail for a new volunteer to reproduce the work."


def fixture(codec, n, index):
    if type(n) is not int or not 64 <= n <= 8192 or type(index) is not int or index < 0:
        raise ValueError("Invalid fixture")
    header = codec.user(
        "Case "
        + str(index % len(TOPICS) + 1)
        + " concerns "
        + TOPICS[index % len(TOPICS)]
        + ".\n"
    )
    tail = codec.encode("\n" + QUESTION) + codec.suffix
    base = header[: -len(codec.suffix)]
    fill = codec.encode(FILL)
    need = n - len(base) - len(tail)
    if need < 0 or not fill:
        raise ValueError("Incorrect Qwen tokenizer or fixture length")
    ids = base + (fill * (1 + need // len(fill)))[:need] + tail
    if len(ids) != n:
        raise ArithmeticError("Unexpected fixture length")
    return ids


def machine(folder, load):
    h = protocol.host()
    if not re.fullmatch(r"Apple M[0-9]{1,2}(?: Pro| Max| Ultra)?", h["chip"]):
        h["chip"] = "Other"
    for k in ("os", "python", "mlx", "tokenizers"):
        if not re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,5}){0,4}", h[k]):
            h[k] = "unknown"
    mount = folder.resolve()
    while mount != mount.parent and not mount.is_mount():
        mount = mount.parent
    internal = None
    bus = "Other"
    try:
        raw = subprocess.check_output(
            ["diskutil", "info", "-plist", str(mount)],
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        d = plistlib.loads(raw)
        if type(d.get("Internal")) is bool:
            internal = d["Internal"]
        if d.get("BusProtocol") in device.PROTOCOLS:
            bus = d["BusProtocol"]
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException):
        pass
    return {
        **h,
        "internal": internal,
        "protocol": bus,
        "load": load,
        "ac": bool(guard.on_ac()),
    }


def turn(engine, ids, count):
    # Drop conversation history. Do not flush or prime the expert cache between turns.
    engine.reset()
    start_bytes = guard.disk_io()[0]
    start = perf_counter()
    timestamps = []
    for part in engine.stream(ids, count):
        if part:
            timestamps.append(perf_counter() - start)
    reason, usage, perf = engine.result()
    elapsed = perf_counter() - start
    finish_bytes = guard.disk_io()[0]
    io = (
        device.io_count(finish_bytes - start_bytes)
        if device.io_count(start_bytes) is not None
        and device.io_count(finish_bytes) is not None
        else None
    )
    if (
        usage["prompt_tokens_details"]["cached_tokens"]
        or usage["completion_tokens_details"]["reasoning_tokens"]
    ):
        raise ArithmeticError("Unexpected reuse or reasoning")
    gaps = [b - a for a, b in itertools.pairwise(timestamps)]
    return {
        "prompt": len(ids),
        "limit": count,
        "generated": perf["answer_tokens"],
        "chunks": len(timestamps),
        "first_visible_s": timestamps[0] if timestamps else None,
        "first_token_s": perf["time_to_first_token"] if perf["answer_tokens"] else None,
        "p95_gap_s": device.percentile(gaps),
        "decode_tps": perf["tokens_per_second"],
        "turn_s": elapsed,
        "weight_bytes": perf["weight_read_bytes"],
        "bytes_read_os": io,
        "peak_mlx": perf["peak_mlx_bytes"],
        "stopped": reason == "stop",
        "input_sha256": protocol.fingerprint(ids),
        "output_sha256": protocol.fingerprint(engine.answer),
    }


def worker(directory):
    req = read(directory / "request.json")
    if os.getenv("NQ_DEVICE_REQUEST") != protocol.fingerprint(req):
        raise ValueError("Use the memory guard")
    args, plan, params, preset = prepare(
        req["argv"], int(os.environ["NQ_LIMIT_BYTES"]), launching=False
    )
    if preset != req["profile"]:
        raise ValueError("Changed weights or placement")
    from nanoquant_mlx.mac.common import limits

    limits()
    started = perf_counter()
    with deploy.store_type(args)(args.folder, workers=args.workers) as store:
        net = deploy.instantiate(store, args, plan, params)
        codec = chat.Codec(args.folder)
        engine = QwenEngine(net, codec, 128, 96)
        session = perf_counter()
        cycle = device.schedule(req["mode"], args.context)
        rows = []
        for i in range(device.MAX_TURNS):
            n, cap = cycle[i % len(cycle)]
            row = turn(engine, fixture(codec, n, i), cap)
            rows.append(row)
            elapsed = perf_counter() - session
            atomic(
                directory / "measurements.json",
                {"turns": rows, "load_s": session - started, "session_s": elapsed},
                replace=True,
            )
            print(
                "turn",
                i + 1,
                n,
                row["generated"],
                "visible",
                round(row["first_visible_s"] or 0, 3),
                "s",
                round(row["decode_tps"] or 0, 3),
                "tokens/s",
                flush=True,
                file=sys.stderr,
            )
            if i + 1 >= len(cycle) and (
                req["mode"] != "sustained" or elapsed >= device.MIN_SECONDS
            ):
                return
        raise RuntimeError("Too many turns")


def prepare(argv, ceiling, *, launching=True):
    args = chat.options(argv)
    if (
        not args.plan
        or args.chunk != 96
        or args.think_tokens
        or args.mixed
        or args.prompt is not None
    ):
        raise ValueError("Unexpected benchmark request")
    plan, params = (
        deploy.describe(args, ceiling=ceiling, launching=launching)
        if deploy.archived(args)
        else deploy.describe(args)
    )
    kind = plan["storage"]
    if kind not in ("control", "bundle-v2"):
        raise ValueError("Supply the public control or a v2 bundle")
    if args.slots is not None and plan["layer_slots"] != [args.slots] * 40:
        raise ValueError("Requested slots unavailable")
    allowance = budget.study_budget(
        estimate_bytes=plan["estimated_peak"],
        headroom=plan["headroom"],
        ram=plan["ram"],
        pressure=guard.pressure(),
        current_ceiling=ceiling,
    )
    if kind == "control":
        # Bind the header inventory and tokenizer. Full file hashing is separate.
        model_sha = protocol.fingerprint(
            {
                k: protocol.digest(args.folder / k)
                for k in ("inventory.json", "tokenizer.json", "config.json")
            }
        )
    else:
        model_sha = plan["model_sha256"]
    plan.update(guard=allowance["limit"], min_headroom=allowance["min_headroom"])
    public = {
        "storage": kind,
        "model_sha256": model_sha,
        "decoder_sha256": protocol.code_identity(),
        "worker_sha256": protocol.fingerprint(
            [protocol.digest(Path(file)) for file in (__file__, device.__file__)]
        ),
        "policy": plan["policy"],
        "context": plan["context"],
        "prompt_span": plan.get("prompt_span"),
        "embedding_cache_bytes": plan.get("embedding_cache_bytes", 0),
        "prefetch_prompt": plan.get("prefetch_prompt", False),
        "prefill_order": plan["prefill_order"],
        "temporary_expert_bytes": plan.get("temporary_expert_bytes", 0),
        "slot_counts": plan["layer_slots"],
        "static_bytes": plan["static_bytes"],
        "expert_bytes": plan["expert_bytes"],
        "estimate_bytes": plan["estimated_peak"],
    }
    public["preset_sha256"] = protocol.fingerprint(public)
    return args, plan, params, public


def classify(sensors, exit_code):
    reason = (sensors.get("stop_reason") or "").lower()
    for word, category in (
        ("pressure", "pressure"),
        ("disk", "storage"),
        ("drive", "storage"),
        ("power", "power"),
        ("battery", "power"),
        ("time", "timeout"),
        ("footprint", "memory"),
        ("memory", "memory"),
        ("swap", "swap"),
    ):
        if word in reason:
            return category
    if reason or exit_code or sensors["exit"] != 0:
        return "worker"
    if sensors["peak_swap_growth"]:
        return "swap"
    if sensors["max_pressure"] != 1:
        return "pressure"
    if (
        not 0
        < max(sensors["peak_footprint"], sensors["peak_resident"])
        <= sensors["limit"]
    ):
        return "memory"
    return "ok"


def launch(a):
    folder = a.folder.resolve()
    h = machine(folder, a.load)
    result = {
        "format": device.FORMAT,
        "mode": a.mode,
        "outcome": "unavailable",
        "machine": h,
        "profile": None,
        "sensors": None,
        "load_s": None,
        "session_s": None,
        "turns": [],
    }
    argv = ["--folder", str(folder), "--context", str(a.context), "--plan"]
    if getattr(a, "prefill_order", "auto") != "auto":
        argv.extend(["--prefill-order", a.prefill_order])
    if getattr(a, "stream_embedding", False):
        argv.append("--stream-embedding")
    if getattr(a, "temporary_local", False):
        argv.append("--temporary-local")
    if getattr(a, "prefetch_prompt", False):
        argv.append("--prefetch-prompt")
    for k in ("prompt_span", "slots", "placement"):
        val = getattr(a, k)
        if val is not None:
            argv += [
                "--" + k.replace("_", "-"),
                str(val.resolve() if isinstance(val, Path) else val),
            ]
    try:
        if not h["ac"]:
            result["outcome"] = "power"
            return result
        # Make the control allocation deterministic. Keep a margin for the
        # parent and the guard starting up after this snapshot.
        if (
            a.slots is None
            and not a.placement
            and not (folder / "packed.json").exists()
        ):
            state = guard.vm()
            headroom = state["free"] + state["files"] - 256 * budget.MIB
            upper = budget.slots_for(headroom, a.context)
            if upper is None:
                result["outcome"] = "memory"
                return result
            for n in range(min(upper, 66), -1, -1):
                forecast = budget.estimate(n, a.context)["estimated_peak"]
                req = budget.study_estimate(forecast)
                if req["min_headroom"] <= headroom and req["limit"] <= min(
                    budget.GUARD, h["memory_bytes"] * 7 // 10
                ):
                    argv += ["--slots", str(n)]
                    break
        _, plan, _, preset = prepare(argv, budget.GUARD)
        result["profile"] = preset
        request = {"argv": argv, "mode": a.mode, "profile": preset}
        key = protocol.fingerprint(request)
        with tempfile.TemporaryDirectory(prefix="qwen-device-") as root:
            temp = Path(root)
            atomic(temp / "request.json", request)
            command = [
                sys.executable,
                "-B",
                "-m",
                "nanoquant_mlx.mac.guard",
                "--name",
                "device",
                "--gib",
                str(plan["guard"] / budget.GIB),
                "--require-ac",
                "--study",
                "--request-sha256",
                key,
                "--min-headroom",
                str(plan["min_headroom"]),
                "--swap-mib",
                "64",
                "--timeout-s",
                str({"smoke": 360, "standard": 1200, "sustained": 2700}[a.mode]),
                "--quiet",
                str(Path(__file__).resolve()),
                "--worker",
                root,
            ]
            status = subprocess.run(
                command,
                cwd=protocol.PROJECT,
                env=dict(os.environ, NQ_RUN_DIR=root, NQ_DEVICE_REQUEST=key),
                check=False,
            )
            sensors = inspect_guard(temp / "device-guard.json", key, plan["guard"])
            result.update(
                outcome=classify(sensors, status.returncode),
                sensors=device.counters(sensors),
            )
            path = temp / "measurements.json"
            if path.is_file():
                partial = read(path)
                for k in ("turns", "load_s", "session_s"):
                    result[k] = partial[k]
            if result["outcome"] == "ok":
                try:
                    device.validate(result)
                except ValueError:
                    result["outcome"] = "incomplete"
    except (ValueError, OSError, KeyError, ArithmeticError, RuntimeError) as exc:
        # Keep detailed diagnostics local. The JSON contains a short category.
        print(str(exc), file=sys.stderr)
        result["outcome"] = (
            "memory" if "insufficient" in str(exc).lower() else "unavailable"
        )
    return device.validate(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    entry = p.add_mutually_exclusive_group()
    entry.add_argument(
        "--preview",
        action="store_true",
        help="Show allowed fields without a model or device scan",
    )
    entry.add_argument(
        "--inspect",
        type=Path,
        nargs="+",
        help="Validate one saved report or compare a matched pair",
    )
    entry.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=device.MODES, default="smoke")
    p.add_argument("--load", choices=device.LOADS, default="unspecified")
    p.add_argument("--folder", type=Path, default=chat.ROOT / "control")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--prompt-span", type=int, choices=(2048, 4096, 8192))
    p.add_argument("--stream-embedding", action="store_true")
    p.add_argument(
        "--prefill-order",
        choices=(
            "auto",
            "standard",
            "grouped",
            "demand",
            "sorted-exact",
            "sorted-bf16",
            "sorted-fp16",
        ),
        default="auto",
    )
    p.add_argument("--prefetch-prompt", action="store_true")
    p.add_argument("--temporary-local", action="store_true")
    slots = p.add_mutually_exclusive_group()
    slots.add_argument("--placement", type=Path)
    slots.add_argument("--slots", type=int)
    p.add_argument(
        "--report",
        type=Path,
        help="Write the JSON to a new file. Otherwise print it locally.",
    )
    a = p.parse_args()
    if a.preview:
        print(json.dumps(device.preview(), indent=2))
        return
    if a.inspect:
        if len(a.inspect) > 2:
            p.error("Inspect one report or a matched pair")
        fn = device.compare if len(a.inspect) == 2 else device.summary
        print(json.dumps(fn(*(read(path) for path in a.inspect)), indent=2))
        return
    if a.worker:
        worker(a.worker)
        return
    if a.report and (
        a.report.exists() or a.report.is_symlink() or not a.report.parent.is_dir()
    ):
        p.error("Choose a new report path in an existing folder")
    device.schedule(a.mode, a.context)
    if a.prompt_span and a.prompt_span > a.context:
        p.error("Prompt span exceeds the requested context")
    if a.slots is not None and not 0 <= a.slots <= 256:
        p.error("Choose 0–256 slots")
    doc = launch(a)
    if a.report:
        atomic(a.report, doc)
        print(json.dumps(device.summary(doc), indent=2))
    else:
        print(json.dumps(doc, indent=2))
    if doc["outcome"] != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
