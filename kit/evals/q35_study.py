"""Run a bounded Qwen4 study, with fixed inputs and no private generation log."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import q35_profile
from nanoquant_mlx.active_budget import GIB, GUARD, MIB, study_budget, study_estimate
from nanoquant_mlx.mac import guard
from nanoquant_mlx.mac.volumes import binding, check_volumes
from q35_completed import DEADLINES, Completion, Request, run_mlx
from q35_protocol import (
    PROJECT,
    RESULTS,
    VERSION,
    code_identity,
    development_questions,
    diagnostic,
    digest,
    fingerprint,
    host,
    label,
    register,
    task_hash,
    verify_control,
)
from q35_trials import STUDIES, Trial, atomic, freeze, make_folder, passed, read
from qwen4_inventory import ROOT

STUDY = "completed-v1"
CASES = ("synthetic", "layer", "smoke", "workload", "diagnostic")
MODEL = ROOT / "control"
REGISTRY = STUDIES / "registry" / (VERSION + ".json")


def options(parser):
    parser.add_argument("case", choices=CASES + ("protocol",))
    parser.add_argument("--name")
    parser.add_argument(
        "--effort", choices=("off", "low", "high", "xhigh"), default="off"
    )
    parser.add_argument("--cap", type=int)
    parser.add_argument("--context", type=int, choices=(2048, 4096, 8192, 12288, 16384))
    parser.add_argument(
        "--cache", choices=("small", "compact", "expanded"), default="compact"
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--parent")
    parser.add_argument(
        "--bulk",
        action="store_true",
        help="Request uncached reads for large static fields and prefill runs of at least 32 experts",
    )
    parser.add_argument(
        "--bank",
        action="append",
        default=[],
        help="V2 collection:0,1,...; repeat for mixed plans",
    )
    parser.add_argument(
        "--static",
        action="append",
        default=[],
        help="Static collection:attention,mix,...",
    )
    parser.add_argument(
        "--placement",
        type=Path,
        help="JSON list of 40 expert cache capacities, 0 to 256",
    )
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--resume", action="store_true")


def inputs(case, start, count):
    if case == "diagnostic":
        tasks = development_questions()
        selected = diagnostic(tasks)
        if not (0 <= start < 28 and 1 <= count <= 28 - start):
            raise ValueError("Select a valid diagnostic slice")
        if read(REGISTRY)["diagnostic_sha256"] != fingerprint(
            [task_hash(tasks[q]) for q in selected]
        ):
            raise ValueError("Changed diagnostic set")
        return [tasks[q] for q in selected[start : start + count]]
    if start != 0 or count != 1:
        raise ValueError("Only the diagnostic has a question slice")
    return [
        {
            "key": "arith-408",
            "prompt": "Compute 17 times 24. Answer with just the number.",
            "gold": "408",
            "labels": None,
            "subject": "synthetic",
        }
    ]


def render(case, effort, context, cap, start, count):
    from nanoquant_mlx.mac.q35_api import chat_ids
    from nanoquant_mlx.qwen4_chat import Codec

    codec = Codec(MODEL)
    examples = []
    for task in inputs(case, start, count):
        messages = [{"role": "user", "content": task["prompt"]}]
        ids = chat_ids(codec, messages, None if effort == "off" else effort)
        if case == "workload":
            # A fixed sequence for measuring generation cost. No quality score.
            pad = codec.encode(" example")
            if len(pad) != 1 or len(ids) >= 512:
                raise ValueError("Invalid synthetic workload")
            ids = ids[: -len(codec.suffix)] + pad * (512 - len(ids)) + codec.suffix
        if len(ids) + cap > context:
            raise ValueError("Insufficient context for prompt plus total output")
        examples.append((task, ids))
    return codec, examples


def cache_rows(cache):
    from nanoquant_mlx.active_glu import direct_layout

    if cache == "small":
        return [16] * 40
    return direct_layout(
        PROJECT / "nanoquant-mlx/nanoquant_mlx/mac/q35.json",
        expanded=cache == "expanded",
    )


def prepare(args):
    synthetic = args.case == "synthetic"
    layer = args.case == "layer"
    if (layer or args.case == "workload") and (args.effort != "off" or args.cap):
        raise ValueError("The layer and 512/128 fixtures have fixed settings")
    if synthetic and (args.effort != "off" or args.cap or args.context):
        raise ValueError("Synthetic grading has a fixed configuration")
    if not REGISTRY.is_file():
        raise ValueError("Run ./phase1 qwen35 study protocol before scoring")
    cap = {"synthetic": 8192, "layer": 1, "workload": 128}.get(
        args.case,
        args.cap if args.cap is not None else (64 if args.case == "smoke" else 1024),
    )
    if not 1 <= cap <= 8192:
        raise ValueError("Choose a total output cap from 1 to 8,192")
    context = args.context or (
        12288 if cap >= 8192 else (4096 if cap >= 1024 else 2048)
    )
    effort = "low" if synthetic else args.effort
    machine = host()
    rows = [0] * 40 if layer or synthetic else cache_rows(args.cache)
    if (synthetic and (args.bank or args.static or args.bulk)) or (
        (synthetic or layer) and args.placement
    ):
        raise ValueError("Invalid overlay for this fixture")
    if args.placement:
        rows = read(args.placement)
        if (
            not isinstance(rows, list)
            or len(rows) != 40
            or any(type(n) is not int or not 0 <= n <= 256 for n in rows)
        ):
            raise ValueError("Provide 40 integer slot counts in [0,256]")
    data = {
        "version": VERSION,
        "case": args.case,
        "backend": "synthetic" if synthetic else "mlx",
        "host": machine,
        "code_sha256": code_identity(),
        "registry_sha256": fingerprint(read(REGISTRY)),
        "parent": label(args.parent) if args.parent else None,
        "device_class_gib": machine["memory_bytes"] // GIB,
        "cache": "none" if layer or synthetic else args.cache,
        "rows": rows,
        "context": context,
        "chunk": 96,
        "cap": cap,
        "effort": effort,
        "sampler": "greedy",
        "seed": None,
        "start": args.start,
        "count": args.count,
        "deadlines": list(DEADLINES),
        "timeout_per_task": max(360, cap // 2 + 120),
        "lookup_entries": 4096,
        "workers": 3,
        "storage": "external"
        if ROOT.stat().st_dev != PROJECT.stat().st_dev
        else "internal",
        "layout": "synthetic" if synthetic else "444-table4-control",
    }
    if synthetic:
        if args.start or args.count != 1:
            raise ValueError("Synthetic grading has a single task")
        return data
    data["model"] = verify_control()
    data["profile_sha256"] = digest(q35_profile.__file__)
    data["bulk"] = args.bulk
    data["banks"] = q35_profile.selection(args.bank)
    data["static"] = q35_profile.static_selection(args.static)
    if layer and any(r["layer"] != 0 for r in data["banks"]):
        raise ValueError("Layer fixture reads only layer 0")
    if data["banks"] or data["static"]:
        data["layout"] = (
            "v2-table4-" + fingerprint([data["banks"], data["static"]])[:16]
        )
    if args.placement:
        data["cache"] = "custom"
    codec, examples = render(args.case, effort, context, cap, args.start, args.count)
    data["prompt_hashes"] = [
        {"task": task_hash(t), "ids": fingerprint(ids), "length": len(ids)}
        for t, ids in examples
    ]
    data["stop"] = sorted(codec.stop)
    forecast = q35_profile.placement(data["banks"], data["static"], rows, context)
    if layer:
        # Only the vocabulary embedding and first transformer block are loaded.
        inv = read(MODEL / "inventory.json")["tensors"]
        static = sum(
            v["size"]
            for k, v in inv.items()
            if k.startswith(("model.embed_tokens.", "model.layers.0."))
            and ".switch_mlp." not in k
        )
        predicted = (
            static
            + sum(r["extra"] for r in data["static"])
            + forecast["temporary_bank"]
            + forecast["other_allowance"]
            + 64 * MIB
        )
    else:
        predicted = forecast["estimated_peak"]
    vm = guard.vm()
    if args.preview:
        plan = study_estimate(predicted)
        available = vm["free"] + vm["files"]
        ceiling = min(GUARD, machine["memory_bytes"] * 7 // 10)
        pressure = guard.pressure()
        data["budget"] = plan
        data["preview_only"] = {
            "available_bytes": available,
            "ceiling_bytes": ceiling,
            "headroom_shortfall": max(0, plan["min_headroom"] - available),
            "above_ceiling": max(0, plan["limit"] - ceiling),
            "pressure": pressure,
            "memory_ready": pressure == 1
            and available >= plan["min_headroom"]
            and plan["limit"] <= ceiling,
        }
        return data
    data["budget"] = study_budget(
        estimate_bytes=predicted,
        headroom=vm["free"] + vm["files"],
        ram=machine["memory_bytes"],
        pressure=guard.pressure(),
    )
    return data


def synthetic_row():
    request = Request("synthetic", "low", 8192, 12288, 32, 900)
    out = Completion(request)
    out.feed("token", 0.5)
    out.feed("close", 50)
    out.feed("token", 59, "C")
    out.feed("eos", 61)
    row = out.score("ABCD", "C")
    if not row["cap_correct"] or row["deadline_correct"] != {
        str(d): d >= 61 for d in DEADLINES
    }:
        raise ArithmeticError("Synthetic independent scoring disagreement")
    return row


def workload(model, codec, ids):
    import mlx.core as mx
    import numpy as np
    from nanoquant_mlx.mac.q35_api import choose

    if len(ids) != 512:
        raise ValueError("Expected 512 prompt tokens")
    model.reset()
    vocab = codec.tokenizer.get_vocab_size()

    def reads():
        return model.store.stats["expert_bytes"] + model.store.lexical.requested

    before = reads()
    start = time.perf_counter()
    logits = model.prefill(ids, chunk=96)
    ticks = []
    prefill_bytes = reads() - before
    continuation = []
    eos = None
    for step in range(128):
        if step:
            logits = model.run([continuation[-1]])
        token = choose(logits, vocab)
        ticks.append(time.perf_counter() - start)
        if token in codec.stop and eos is None:
            eos = step + 1
        continuation.append(token)
    mx.synchronize()
    return {
        "key": "fixed-512-128",
        "reason": "forced-length-system-only",
        "prompt_tokens": 512,
        "total_tokens": 128,
        "first_sample_s": ticks[0],
        "first_eos": eos,
        "finish_s": ticks[-1],
        "tps": 127 / (ticks[-1] - ticks[0]),
        "gap_p95_s": float(np.quantile(np.diff(ticks), 0.95)),
        "logical_reads": reads() - before,
        "prefill_reads": prefill_bytes,
        "continuation_sha256": fingerprint(continuation),
    }


def worker(folder):
    spec = read(folder.parent / "spec.json")
    if "preview_only" in spec:
        raise ValueError("Cannot execute a preview")
    req = read(folder / "request.json")
    if (
        not os.getenv("NQ_LIMIT_BYTES")
        or int(os.getenv("NQ_LIMIT_BYTES")) != spec["budget"]["limit"]
        or fingerprint(spec) != req["spec_sha256"]
        or spec["code_sha256"] != code_identity()
        or spec["profile_sha256"] != digest(q35_profile.__file__)
        or verify_control() != spec["model"]
        or spec["registry_sha256"] != fingerprint(read(REGISTRY))
    ):
        raise ValueError("Worker inputs, source or guard changed")
    from nanoquant_mlx.mac.common import limits

    limits()
    import mlx.core as mx
    import numpy as np
    from nanoquant_mlx.qwen4_model import Model

    started = time.perf_counter()
    codec, examples = render(
        spec["case"],
        spec["effort"],
        spec["context"],
        spec["cap"],
        spec["start"],
        spec["count"],
    )
    if spec["prompt_hashes"] != [
        {"task": task_hash(t), "ids": fingerprint(ids), "length": len(ids)}
        for t, ids in examples
    ] or spec["stop"] != sorted(codec.stop):
        raise ValueError("Changed rendered inputs")
    results = {
        "request": fingerprint(req),
        "spec_sha256": fingerprint(spec),
        "rows": [],
    }
    layer = spec["case"] == "layer"
    with q35_profile.open_model(
        spec["banks"],
        static=spec["static"],
        bulk=spec["bulk"],
        workers=spec["workers"],
        lexical_entries=spec["lookup_entries"],
    ) as store:
        model = Model(
            store,
            capacity=0 if layer else spec["rows"],
            context=spec["context"],
            depth=1 if layer else 40,
            factory=q35_profile.factory(spec["cache"]),
        )
        hot = sum(b.slots.capacity * b.slots.unit for b in model.layers)
        expected = q35_profile.placement(
            spec["banks"], spec["static"], spec["rows"], spec["context"]
        )
        if not layer and store.stats["static_bytes"] != expected["static_bytes"]:
            raise ValueError("Live static weights differ from forecast")
        if hot != expected["expert_bytes"]:
            raise ValueError("Live expert cache differs from forecast")
        results.update(
            load_s=time.perf_counter() - started,
            hot_bytes=hot,
            static_bytes=store.stats["static_bytes"],
        )
        for task, ids in examples:
            if layer:
                h = model.run(ids, hidden=True)
                mx.eval(h)
                x = np.asarray(h.astype(mx.float32))
                if not np.isfinite(x).all() or not x.any() or model.offset != len(ids):
                    raise ArithmeticError("One-layer fixture failed")
                row = {
                    "key": "layer-zero",
                    "reason": "fixture",
                    "shape": list(x.shape),
                    "logical_reads": store.stats["expert_bytes"],
                    "finite_nonzero": True,
                }
            elif spec["case"] == "workload":
                row = workload(model, codec, ids)
            else:
                request = Request(
                    task["key"],
                    spec["effort"],
                    spec["cap"],
                    spec["context"],
                    len(ids),
                    spec["timeout_per_task"],
                    tuple(spec["deadlines"]),
                )
                row = run_mlx(
                    model,
                    codec,
                    ids,
                    request,
                    labels=task["labels"],
                    gold=task["gold"],
                    chunk=spec["chunk"],
                    progress=lambda counts: atomic(
                        folder / "progress.json", counts, replace=True
                    ),
                )
                row["subject"] = task["subject"]
            results["rows"].append(row)
            atomic(folder / "partial.json", results, replace=True)
            (folder / "progress.json").unlink(missing_ok=True)
            print(
                row["key"],
                row["reason"],
                row.get("correct", ""),
                row.get("total_tokens", ""),
                round(row.get("finish_s", 0), 3),
                flush=True,
            )
        mx.synchronize()
        results.update(
            mlx_peak_bytes=mx.get_peak_memory(), worker_s=time.perf_counter() - started
        )
        atomic(folder / "result.json", results)


def summary(trial):
    spec = trial.spec
    data = trial.result()
    rows = data["rows"]
    if len(rows) != spec["count"] or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate answers")
    out = {
        "version": VERSION,
        "name": trial.path.name,
        "spec_sha256": trial.key,
        "case": spec["case"],
        "effort": spec["effort"],
        "cap": spec["cap"],
        "context": spec["context"],
        "backend": spec["backend"],
        "cache": spec["cache"],
        "layout": spec["layout"],
        "active_overlays": {k: spec.get(k, []) for k in ("banks", "static")},
        "tasks": len(rows),
        "storage": spec["storage"],
    }
    if spec["backend"] != "synthetic":
        folder = trial.path / read(trial.path / "final.json")["attempt"]
        g = read(folder / "worker-guard.json")
        out.update(
            {
                k: g[k]
                for k in (
                    "peak_resident",
                    "peak_footprint",
                    "max_pressure",
                    "peak_swap_growth",
                    "elapsed",
                    "limit",
                )
            }
        )
        out.update(
            forecast=spec["budget"]["forecast"],
            load_s=data["load_s"],
            mlx_peak_bytes=data["mlx_peak_bytes"],
            logical_reads=sum(r["logical_reads"] for r in rows),
        )
    if "correct" in rows[0]:

        def aggregate(values):
            return sum(values) if None not in values else None

        out.update(
            correct=sum(r["correct"] for r in rows),
            capability_correct=aggregate([r["cap_correct"] for r in rows]),
            completed=sum(r["reason"] == "eos" for r in rows),
            deadlines={
                str(d): aggregate([r["deadline_correct"][str(d)] for r in rows])
                for d in DEADLINES
            },
            reasons={
                reason: sum(r["reason"] == reason for r in rows)
                for reason in sorted({r["reason"] for r in rows})
            },
            output_tokens=sum(r["total_tokens"] for r in rows),
            thinking_tokens=sum(r["reasoning_tokens"] for r in rows),
            task_s=sum(r["finish_s"] for r in rows),
        )
    elif spec["case"] == "workload":
        out.update(rows[0])
    else:
        out["finite_nonzero"] = rows[0]["finite_nonzero"]
    return out


def launch(trial, folder, request):
    if "preview_only" in trial.spec:
        raise ValueError("Create a fresh guarded study before launching")
    spec = trial.spec
    if spec["backend"] == "synthetic":
        atomic(
            folder / "result.json",
            {"request": request, "spec_sha256": trial.key, "rows": [synthetic_row()]},
        )
        return
    budget = spec["budget"]
    command = [
        "caffeinate",
        "-i",
        sys.executable,
        "-B",
        "-m",
        "nanoquant_mlx.mac.guard",
        "--name",
        "worker",
        "--gib",
        str(budget["limit"] / GIB),
        "--require-ac",
        "--study",
        "--min-headroom",
        str(budget["min_headroom"]),
        "--swap-mib",
        "192",
        "--timeout-s",
        str(240 + spec["count"] * spec["timeout_per_task"]),
        "--request-sha256",
        request,
        "--quiet",
        str(Path(__file__).resolve()),
        str(folder),
    ]
    status = subprocess.run(
        command, cwd=PROJECT, env=dict(os.environ, NQ_RUN_DIR=str(folder)), check=False
    )
    if not (folder / "worker-guard.json").exists():
        raise RuntimeError("Guard unavailable or another model is running")
    g = read(folder / "worker-guard.json")
    if status.returncode or not passed(g):
        reason = g.get("stop_reason") or (
            "swap growth" if g["peak_swap_growth"] else "unsuccessful worker"
        )
        raise RuntimeError(f"Guard rejected study attempt. {reason}")


def execute(args):
    disk = binding(PROJECT)
    if disk:
        disk.require_destination(ROOT)
    check_volumes((PROJECT, ROOT))
    if args.case == "protocol":
        data = register()
        if not args.preview:
            make_folder(STUDIES, "registry")
            freeze(REGISTRY, data)
            report = {
                "version": VERSION,
                "registry_sha256": fingerprint(data),
                "diagnostic_sha256": data["diagnostic_sha256"],
                "planning": data["planning"],
                "excluded_gsm8k": len(data["gsm8k_excluded_ids"]),
                "reserved_mmlu": len(data["protected_metadata_only"]),
                "confirmation_enabled": False,
            }
            freeze(RESULTS / "qwen4-35b-completed-protocol.json", report)
        print(
            f"Registry {fingerprint(data)} · 28 diagnostic IDs · 672 reserved · confirmation closed"
        )
        return
    name = label(args.name or args.case + "-" + args.effort)
    spec = prepare(args)
    if args.preview:
        print(json.dumps(spec, indent=2))
        return
    trial = Trial(STUDY, name, spec)
    with trial.locked():
        if not (trial.path / "final.json").is_file():
            if args.resume:
                for folder in sorted(trial.path.glob("try-*")):
                    if folder.is_symlink() or not folder.is_dir():
                        raise ValueError("Invalid attempt")
                    if (folder / "receipt.json").exists() and trial.verify_receipt(
                        folder
                    )["state"] == "success":
                        trial.seal(folder)
                        break
            if not (trial.path / "final.json").is_file():
                folder, request = trial.begin(resume=args.resume)
                try:
                    launch(trial, folder, request)
                except BaseException as exc:
                    trial.finish(
                        folder,
                        state="interrupted"
                        if isinstance(exc, KeyboardInterrupt)
                        else "failed",
                        reason=str(exc)[:300] or type(exc).__name__,
                    )
                    raise
                trial.finish(folder, state="success")
        elif not args.resume:
            raise FileExistsError("A completed run exists. Use --resume to verify it.")
        result = summary(trial)
        freeze(RESULTS / ("q35-study-" + name + ".json"), result)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    worker(parser.parse_args().folder)
