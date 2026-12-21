# SPDX-License-Identifier: Apache-2.0
"""Opt-in fixed Qwen tests. No chat history, user prompts, paths or network requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import prepare

KIT = prepare.KIT
FORMAT = "qwen35-community-v1"
MODES = ("quick", "standard", "sustained")
STORAGE = ("in-place", "staged")
LOADS = ("desktop", "dedicated")
LABELS = (
    "macbook-air",
    "macbook-pro",
    "mac-mini",
    "mac-studio",
    "imac",
    "mac-pro",
    "other",
    "unspecified",
)
FIELDS = (
    "format",
    "kit",
    "runner",
    "mode",
    "storage",
    "load",
    "computer",
    "profiles",
    "visits",
)
VISIT = ("stage", "profile", "before", "after", "status", "report")
ENV = ("headroom_mib", "pressure", "thermal")
THERMAL = ("nominal", "fair", "serious", "critical", "unknown")
NAMES = ("c6", "community", "balanced", "dense6", "widegdn", "mixed6", "fitted6")
MAX_BYTES = 8 << 20


def bootstrap():
    global check, device, models
    prepare.verified(KIT)
    sys.path[:0] = [str(KIT), str(KIT / "evals"), str(KIT / "nanoquant-mlx")]
    import q35_device as device
    from volunteer import report as check

    models = {}
    for sub in ("convert", "refit", "variants"):
        for n in NAMES:
            p = KIT / sub / "data" / (n + ".json")
            if p.is_file():
                if n in models:
                    raise ValueError("Repeated model")
                models[n] = json.loads(p.read_bytes())
    if models.keys() != set(NAMES):
        raise ValueError("Unexpected model list")


def version():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def preview():
    return {
        "format": FORMAT,
        "fields": FIELDS,
        "visit": VISIT,
        "before_after": ENV,
        "machine": device.HOST,
        "chat": check.ROOT,
        "chat_metrics": check.METRICS,
        "chat_pair": check.PAIR,
        "speed_test": device.preview()["fields"],
        "modes": {
            "quick": "4 built-in chat turns",
            "standard": "Quick and three 512/128 turns",
            "sustained": "Quick and at least 30 minutes of mixed prompt lengths per model",
        },
        "sharing": "JSON only, saved locally. Hardware and software details may identify a setup. No uploader. No user text or chat logs.",
    }


def steps(profiles, mode):
    if (
        type(profiles) is not list
        or not 1 <= len(profiles) <= 2
        or any(k not in NAMES for k in profiles)
        or len(set(profiles)) != len(profiles)
        or mode not in MODES
    ):
        raise ValueError("Expected one or two distinct models and a test mode")
    return [
        (k, stage)
        for k in profiles
        for stage in (("chat",) if mode == "quick" else ("chat", "speed"))
    ]


def environment(row):
    device.exact(row, ENV)
    if (
        type(row["headroom_mib"]) is not int
        or not 0 <= row["headroom_mib"] <= 1 << 23
        or type(row["pressure"]) is not int
        or row["pressure"] not in (1, 2, 4)
        or row["thermal"] not in THERMAL
    ):
        raise ValueError("Unknown resource reading")


def validate(data):
    device.exact(data, FIELDS)
    if (
        data["format"] != FORMAT
        or data["kit"] != prepare.IDENTITY
        or data["runner"] != version()
        or data["storage"] not in STORAGE
        or data["load"] not in LOADS
        or data["computer"] not in LABELS
    ):
        raise ValueError("Unknown version or settings")
    sequence = steps(data["profiles"], data["mode"])
    rows = data["visits"]
    if type(rows) is not list or not 1 <= len(rows) <= len(sequence):
        raise ValueError("No visits or too many visits")
    machine = None
    for i, item in enumerate(rows):
        device.exact(item, VISIT)
        k, stage = sequence[i]
        if (item["profile"], item["stage"]) != (k, stage):
            raise ValueError("Changed visit order")
        environment(item["before"])
        environment(item["after"])
        r = item["report"]
        if r is None:
            if item["status"] not in ("interrupted", "no_report"):
                raise ValueError("Missing report")
        else:
            if stage == "chat":
                check.validate(r, prepare.IDENTITY)
                if (
                    r["profile"] != k
                    or r["storage"] != data["storage"]
                    or r["workspace"] != "small"
                ):
                    raise ValueError("Different chat settings")
            else:
                device.validate(r)
                if r["format"] != device.FORMAT or r["mode"] != data["mode"]:
                    raise ValueError("Different benchmark settings")
                p = r["profile"]
                if p is not None:
                    target = models[k]
                    copied = (
                        sum(
                            v["bytes"]
                            for name, v in target["files"].items()
                            if name.startswith("v2-bank-")
                        )
                        if data["storage"] == "staged"
                        else 0
                    )
                    if (
                        p["model_sha256"] != target["sha256"]
                        or p["storage"] != "bundle-v2"
                        or p["context"] != 4096
                        or p["slot_counts"] != [8] * 40
                        or p["prefill_order"] != "sorted-fp16"
                        or p["prefetch_prompt"]
                        or p["prompt_span"] is not None
                        or not p["embedding_cache_bytes"]
                        or p["temporary_expert_bytes"] != copied
                    ):
                        raise ValueError("Unmatched speed test")
            if item["status"] != r["outcome"] or r["machine"]["load"] != data["load"]:
                raise ValueError("Changed reported outcome or load")
            # AC may be disconnected between successful and stopped visits.
            keys = {a: b for a, b in r["machine"].items() if a != "ac"}
            if machine is not None and keys != machine:
                raise ValueError("Incompatible hardware or software")
            machine = keys
        if item["status"] != "ok" and i != len(rows) - 1:
            raise ValueError("Unexpected work after a stopped visit")
    if rows[-1]["status"] == "ok" and len(rows) != len(sequence):
        raise ValueError("Report ends before the planned checks")
    return data


def read_json(path):
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= MAX_BYTES
    ):
        raise ValueError("Use a regular JSON report below 8 MiB")
    return json.loads(
        path.read_bytes(),
        object_pairs_hook=check.unique,
        parse_constant=reject_constant,
    )


def reject_constant(_):
    raise ValueError("Nonfinite number")


def summary(data):
    validate(data)
    visits = []
    for v in data["visits"]:
        r = v["report"]
        info = {"profile": v["profile"], "stage": v["stage"], "status": v["status"]}
        if r is not None:
            info["machine"] = r["machine"]
            if v["stage"] == "chat":
                info.update(check.view(r, prepare.IDENTITY))
            else:
                info.update(device.summary(r))
                if r["sensors"]:
                    info.update(
                        {
                            k: r["sensors"][k]
                            for k in (
                                "peak_footprint",
                                "peak_resident",
                                "peak_swap_growth",
                                "max_pressure",
                            )
                        }
                    )
        visits.append(info)
    return {
        "mode": data["mode"],
        "storage": data["storage"],
        "computer": data["computer"],
        "visits": visits,
    }


def temperature():
    # NSProcessInfo thermalState is a system category, never a sensor serial or raw log.
    import ctypes as c

    try:
        c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        runtime = c.CDLL("/usr/lib/libobjc.A.dylib")
        ptr = c.c_void_p
        get_class, sel = runtime.objc_getClass, runtime.sel_registerName
        for f in (get_class, sel):
            f.argtypes = [c.c_char_p]
            f.restype = ptr
        cls = get_class(b"NSProcessInfo")
        if cls:
            obj = c.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", runtime))(
                cls, sel(b"processInfo")
            )
            if obj:
                n = c.CFUNCTYPE(c.c_long, ptr, ptr)(("objc_msgSend", runtime))(
                    obj, sel(b"thermalState")
                )
                if 0 <= n < 4:
                    return THERMAL[n]
    except (AttributeError, OSError):
        pass
    return "unknown"


def snapshot():
    from nanoquant_mlx.mac import guard

    v = guard.vm()
    return {
        "headroom_mib": (v["free"] + v["files"]) >> 20,
        "pressure": guard.pressure(),
        "thermal": temperature(),
    }


def choose(folders, requested):
    if requested in STORAGE:
        return requested
    if requested != "auto":
        raise ValueError("Unknown storage policy")
    # Use one common storage mode across all visits, including paired runs.
    from qwen_app import plan, start

    state = start.conditions()
    for k, p, shape in folders:
        options = plan.layouts(k, shape, p, state)
        if not any(
            r["workspace"] == "small" and r["storage"] == "staged" and not r["blocked"]
            for r in options
        ):
            return "in-place"
    return "staged"


def invocation(stage, folder, output, mode, storage, load):
    if storage not in STORAGE or load not in LOADS or mode not in MODES:
        raise ValueError("Unknown workload")
    opts = ["--folder", str(folder), "--load", load]
    if stage == "chat":
        return [
            str(KIT / "qwen35-check-chat"),
            *opts,
            "--workspace",
            "small",
            "--storage",
            storage,
            "--out",
            str(output),
        ], output / "visit-1.json"
    if stage != "speed" or mode == "quick":
        raise ValueError("Unexpected stage")
    return [
        str(KIT / "qwen35-bench"),
        *opts,
        "--mode",
        mode,
        "--context",
        "4096",
        "--slots",
        "8",
        "--prefill-order",
        "sorted-fp16",
        "--stream-embedding",
        *(["--temporary-local"] if storage == "staged" else []),
        "--report",
        str(output),
    ], output


def launch(stage, folder, path, mode, storage, load):
    command, target = invocation(stage, folder, path, mode, storage, load)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "NQ_RUN_DIR",
        "NQ_LIMIT_BYTES",
        "NQ_BUNDLE_SHA256",
    ):
        env.pop(key, None)
    proc = subprocess.run(command, cwd=KIT, check=False, env=env)
    if not target.is_file():
        return None
    report = read_json(target)
    if proc.returncode and report.get("outcome") == "ok":
        raise ValueError("Unclean termination")
    return report


def capture(folders, mode, storage, load, computer, *, runner=launch, sample=snapshot):
    data = {
        "format": FORMAT,
        "runner": version(),
        "kit": prepare.IDENTITY,
        "mode": mode,
        "storage": storage,
        "load": load,
        "computer": computer,
        "profiles": list(folders),
        "visits": [],
    }
    with tempfile.TemporaryDirectory(prefix="q35-fixed-") as name:
        for i, (k, stage) in enumerate(steps(data["profiles"], mode), 1):
            print(f"Test {i} · {k} · {stage} · {storage}", flush=True)
            before = sample()
            try:
                record = runner(
                    stage, folders[k], Path(name) / f"run-{i}", mode, storage, load
                )
                status = record["outcome"] if record is not None else "no_report"
            except KeyboardInterrupt:
                record, status = None, "interrupted"
            except (OSError, subprocess.SubprocessError):
                record, status = None, "no_report"
            data["visits"].append(
                {
                    "stage": stage,
                    "profile": k,
                    "before": before,
                    "after": sample(),
                    "report": record,
                    "status": status,
                }
            )
            if status != "ok":
                break
    return validate(data)


def save(data, out):
    blob = (
        json.dumps(validate(data), indent=2, allow_nan=False, sort_keys=True) + "\n"
    ).encode()
    if len(blob) > MAX_BYTES:
        raise ValueError("Report too large")
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
            if validate(read_json(pending)) != data:
                raise ValueError("Report failed readback")
            os.link(pending, out, follow_symlinks=False)
        finally:
            pending.unlink(missing_ok=True)


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    use = p.add_mutually_exclusive_group(required=True)
    use.add_argument(
        "--preview", action="store_true", help="List exactly what can be stored"
    )
    use.add_argument(
        "--inspect", type=Path, nargs="+", help="Validate and summarize local reports"
    )
    use.add_argument(
        "--base",
        type=Path,
        help="Data directory containing c6 and optionally community",
    )
    use.add_argument(
        "--folder",
        type=Path,
        action="append",
        help="Test one or two completed kit model folders in the given order",
    )
    p.add_argument("--mode", choices=MODES, default="standard")
    p.add_argument("--storage", choices=("auto", *STORAGE), default="auto")
    p.add_argument("--paired", action="store_true", help="Test Community then C6")
    p.add_argument(
        "--reverse", action="store_true", help="Test C6 then Community in paired mode"
    )
    p.add_argument("--load", choices=LOADS, default="desktop")
    p.add_argument("--computer", choices=LABELS, default="unspecified")
    p.add_argument(
        "--out", type=Path, help="New JSON file outside the model directories"
    )
    a = p.parse_args(argv)
    if a.reverse and not a.paired or a.paired and not a.base or len(a.folder or []) > 2:
        p.error(
            "--paired requires --base and --reverse requires --paired. Use up to two --folder options."
        )
    if (a.base or a.folder) and not a.out:
        p.error("Choose a new file with --out")
    if a.out and (a.preview or a.inspect):
        p.error("Use --out only for a new test")
    return a


def main(argv):
    a = options(argv)
    bootstrap()
    if a.preview:
        print(json.dumps(preview(), indent=2))
        return 0
    if a.inspect:
        for path in a.inspect:
            print(json.dumps(summary(read_json(path)), indent=2, allow_nan=False))
        return 0
    if not (KIT / ".venv/bin/python").is_file():
        raise ValueError("Run ./qwen-mac setup first")
    from qwen_app import plan

    if a.base:
        base = prepare.base_path(a.base)
        names = ["community", "c6"] if a.paired else ["c6"]
        if a.reverse:
            names.reverse()
        folders = [plan.available(base / k) for k in names]
        if [v[0] for v in folders] != names:
            raise ValueError("Unexpected model in the requested directory")
    else:
        folders = [plan.available(p) for p in a.folder]
    if len({info[1].stat().st_dev for info in folders}) != 1:
        raise ValueError("Compare both models on the same volume")
    paths = {k: p for k, p, _ in folders}
    if len(paths) != len(folders):
        raise ValueError("Choose distinct builds")
    out = a.out.parent.resolve(strict=True) / a.out.name
    if (
        out.suffix.lower() != ".json"
        or os.path.lexists(out)
        or any(out.is_relative_to(p) for p in (*paths.values(), KIT))
    ):
        raise ValueError("Choose a new .json file outside the model folders and kit")
    storage = choose(folders, a.storage)
    print(
        "Fixed questions only. No conversation logging or upload. Chat checks include a minute for idle shutdown.",
        flush=True,
    )
    data = capture(paths, a.mode, storage, a.load, a.computer)
    save(data, out)
    print("Saved one local report. Inspect it before sharing. No files have been sent.")
    return 0 if data["visits"][-1]["status"] == "ok" else 1


if __name__ == "__main__":
    os.umask(0o077)
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        ImportError,
        RecursionError,
        OverflowError,
    ) as e:
        raise SystemExit(f"Test unavailable. {e}") from None
