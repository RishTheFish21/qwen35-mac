"""Inspect the local 35B run or start one guarded experiment."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from nanoquant_mlx.qwen4_store import GIB, Store
from qwen4_inventory import ROOT

REPO = ROOT.parents[2]
RUNS = ROOT / "runs"

# One continuous benchmark per command, keeping the ordinary project GPU lock.
JOBS = {
    "baseline": (
        "q35-first",
        "qwen4_bench.py",
        600,
        ("--slots", "66", "--tokens", "96"),
    ),
    "calibrate": ("q35-fit", "qwen4_calibrate.py", 1800, ()),
    "local-parity": ("q35-local-parity", "q35_local_parity.py", 1500, ()),
    "reference-fp32": (
        "q35-reference-fp32",
        "q35_full_reference.py",
        1200,
        ("--wide",),
    ),
    "prefill-retest": ("q35-prefill-retest", "q35_prefill_retest.py", 1800, ()),
    "prefix": ("q35-prefix", "q35_prefix.py", 1200, ()),
    "prefix-wide": ("q35-prefix-wide", "q35_prefix.py", 1200, ("--capacity", "100")),
    "reference": ("q35-reference", "q35_full_reference.py", 1200, ()),
    "api": ("q35-api", "q35_api_check.py", 240, ()),
    "api-think": (
        "q35-api-think",
        "q35_api_check.py",
        360,
        ("--thinking", "192", "--effort", "xhigh"),
    ),
    "dialogue": ("q35-dialogue", "q35_dialogue.py", 240, ()),
    "long": ("q35-long", "q35_long.py", 1200, ()),
    "mix-fit": ("q35-mix-fit", "q35_mix_fit.py", 1800, ()),
    "mixed-chat": ("q35-mixed-chat", "q35_mix_generate.py", 1200, ()),
    "pack-check": ("q35-archive-probe", "q35_archive_probe.py", 1200, ()),
    "pack-audit": ("q35-pack-audit", "q35_export.py", 7200, ("--audit",)),
    "effort": ("q35-effort", "q35_effort.py", 2400, ()),
    "xhigh60": (
        "q35-xhigh60",
        "q35_timed_effort.py",
        1800,
        ("--model", "qwen", "--effort", "xhigh", "--seconds", "60"),
    ),
    "gemma60": (
        "gemma26-think60",
        "q35_timed_effort.py",
        1800,
        ("--model", "gemma", "--seconds", "60"),
    ),
    "projections": ("q35-projections", "q35_projection_study.py", 1800, ()),
    "adaptive": ("q35-adaptive", "q35_adaptive.py", 1800, ()),
    "matched-fit": ("q35-matched-fit", "q35_matched_fit.py", 3600, ()),
    "integration": ("q35-integration", "q35_integration.py", 1800, ()),
    "matched": ("q35-matched", "q35_matched.py", 3600, ()),
    "conditional": ("q35-conditional", "q35_conditional.py", 3600, ()),
    "validate-hybrid": ("q35-validate-hybrid", "q35_validation.py", 1800, ()),
    "hybrid": ("q35-hybrid", "q35_hybrid.py", 2400, ()),
    "distributions": ("q35-dist", "q35_distributions.py", 3600, ()),
    "nano": ("q35-nano", "q35_nanoquant.py", 5400, ()),
    "prefill": (
        "q35-prefill",
        "q35_prefill_compare.py",
        1800,
        ("--native", "--steps", "128"),
    ),
}

for slots in (16, 32):
    JOBS[f"low{slots}"] = (
        f"q35-low{slots}",
        "q35_long.py",
        900,
        ("--slots", str(slots), "--order", "layer", "layer"),
    )
    JOBS[f"gemma-low{slots}"] = (
        f"gemma26-low{slots}",
        "q35_gemma_memory.py",
        900,
        ("--slots", str(slots)),
    )

for suite, limit, n in (("arc", 7200, 32), ("mmlu", 5400, 24)):
    for variant in ("control", "lexical", "mixed"):
        key = ("" if variant == "control" else variant + "-") + suite
        JOBS[key] = (
            "q35-" + key,
            "qwen4_quality.py",
            limit,
            ("--suite", suite, "--variant", variant, "--batch", str(n)),
        )


def state(guard, age):
    if guard.get("stop_reason") or guard.get("exit") not in (None, 0):
        return "stopped"
    if guard.get("exit") is None:
        return "in progress" if age < 30 else "no final receipt"
    if (
        guard.get("max_pressure") != 1
        or guard.get("peak_swap_growth") != 0
        or guard.get("peak_footprint", 1) > guard.get("limit", 0)
    ):
        return "review memory"
    return "finished"


def status():
    folder = ROOT / "control"
    try:
        with Store(folder) as store:
            for i in range(40):
                store.expert_fields(i)
            size = sum(f.size for f in store.fields.values())
        print(f"Qwen4 35B · 40 layers · local 4-bit files {size / GIB:.2f} GiB")
    except (ValueError, OSError, KeyError, TypeError):
        print("Qwen4 35B · local control unavailable or incomplete")
    print(f"Free disk · checkout {shutil.disk_usage(REPO).free / GIB:.2f} GiB")
    if ROOT.is_dir() and ROOT.stat().st_dev != REPO.stat().st_dev:
        print(f"Free disk · model volume {shutil.disk_usage(ROOT).free / GIB:.2f} GiB")
    if not RUNS.exists():
        return
    summary = RUNS / "q35-confirm-summary.json"
    if summary.is_file():
        timed = json.loads(summary.read_bytes())["summary"]["scored"]
        print(
            f"Calibrated 4-bit short replies · {timed['tps']:.2f} tokens/s · first token {timed['first']:.2f}s · {timed['peak']:.2f} GiB peak"
        )
    for name, _, _, _ in JOBS.values():
        path = RUNS / (name + "-guard.json")
        if not path.is_file():
            continue
        age = time.time() - path.stat().st_mtime
        try:
            guard = json.loads(path.read_bytes())
            label = state(guard, age)
            target = (
                ROOT / "fit/manifest.json"
                if name == "q35-fit"
                else RUNS / (name + ".json")
            )
            result = json.loads(target.read_bytes()) if target.exists() else {}
            detail = ""
            if guard.get("name") != name or not result and label == "finished":
                label = "invalid receipt"
            if "target" in result:
                count, target_n = result["count"], result["target"]
                if count != target_n and label == "finished":
                    label = "partial output"
                detail = f" · {count}/{target_n} questions"
                if count == target_n and label == "finished":
                    detail += f" · {result['correct']} correct ({100 * result['correct'] / count:.1f}%)"
                elif label == "in progress" and count:
                    detail += f" · estimated {max(1, round((target_n - count) * guard['elapsed'] / count / 60))} min left at current average"
            if "paired" in result and "results" in result:
                count = len(result["results"])
                detail = (
                    f" · {count}/14 questions · {result['paired']['candidate']} correct"
                )
                if count != 14 and label == "finished":
                    label = "partial output"
            if name in ("q35-nano", "q35-matched-fit") and "experts" in result:
                detail = f" · {len(result['experts'])}/8 experts"
                if label == "finished" and len(result["experts"]) != 8:
                    label = "partial output"
            if name == "q35-hybrid" and "plans" in result:
                point = result["plans"]["3.5"]["hybrid"]
                detail = (
                    f" · {point['factor_projections']}/24 factor projections at 3.5 bits"
                    f" · {100 * point['routed_rel_l2']:.2f}% routed error"
                )
            if "comparisons" in result and "3.5/hybrid" in result["comparisons"]:
                bpw = result["protocol"]["primary_bpw"]
                reduction = result["comparisons"][f"{bpw}/hybrid"][
                    "relative_routed_reduction_percent"
                ]
                detail = f" · {result['protocol']['examples']} examples · {reduction:+.1f}% routed error reduction at {bpw} bits"
            if name == "q35-integration" and "hybrid" in result:
                detail = f" · {result['hybrid']['factor_calls']} calls to experts with binary factors · 8 replacements in block 0"
            if name == "q35-dist" and "batches" in result:
                detail = (
                    f" · {len(result['batches'])}/{result['target_batches']} batches"
                )
                if (
                    label == "finished"
                    and len(result["batches"]) != result["target_batches"]
                ):
                    label = "partial output"
            if guard.get("peak_swap_growth"):
                detail += f" · swap +{guard['peak_swap_growth'] / (1 << 20):.1f} MiB"
            if name == "q35-pack-audit" and "files" in result:
                detail += f" · {len(result['files'])}/57 members"
                if label == "finished" and (
                    len(result["files"]) != 57
                    or result["bytes"] != result["expected_payload"]
                ):
                    label = "partial output"
            if "bytes" in result:
                detail += f" · {result['bytes'] / GIB:.2f} GiB encoded"
            peak = guard.get("peak_footprint", 0) / GIB
            print(f"{name:23} {label} · {peak:.2f} GiB peak{detail}")
        except (TypeError, ValueError, OSError, KeyError):
            print(f"{name:23} unable to verify receipt")


def staged_size(folder, files):
    """Count only finalized files of the expected size and contiguous partials."""
    complete = present = total = 0
    for name, spec in files.items():
        path = folder / name
        part = folder / (name + ".part")
        size = spec["size"]
        total += size
        if path.is_symlink() or part.is_symlink():
            raise ValueError("Unsafe transfer link")
        if path.is_file():
            if part.exists() or path.stat().st_size != size:
                raise ValueError("Conflicting partial or wrong length")
            complete += 1
            present += size
        elif part.is_file():
            n = part.stat().st_size
            if n > size:
                raise ValueError("Oversized partial")
            present += n
    return complete, present, total


def transfers():
    from nanoquant_mlx.mac.volumes import binding
    from q35_litert import release
    from q35_stage import pin

    disk = binding(REPO)
    if not disk:
        return
    root = disk.mount / "Qwen4-35B-A3B"
    if not root.is_dir():
        return
    disk.require_destination(root)
    print(
        f"Free space · Mac {shutil.disk_usage(REPO).free / GIB:.1f} GiB · SSD {shutil.disk_usage(root).free / GIB:.1f} GiB"
    )
    comparisons = [
        ("Qwen original", "nanoquant-qwen4-source", pin("source")),
        ("Unsloth MLX", "nanoquant-qwen4-unsloth", pin("unsloth")),
        *[(f"LiteRT {v.upper()}", f"litert-{v}", release(v)[1]) for v in ("q2", "q3")],
    ]
    for name, subdir, release_data in comparisons:
        folder = root / subdir
        if not folder.is_dir() or folder.is_symlink():
            continue
        files = {
            k: v
            for k, v in release_data["files"].items()
            if k.endswith((".safetensors", ".litertlm"))
        }
        try:
            count, n, total = staged_size(folder, files)
            detail = (
                "receipt present"
                if (folder / "verified.json").is_file()
                else "awaiting full verification"
            )
            print(
                f"{name} · {n / GIB:.2f}/{total / GIB:.2f} GiB · {count}/{len(files)} files staged · {detail}"
            )
        except (ValueError, OSError):
            print(f"{name} · check staging files")


def live_detail(now, spec):
    """Render the token, encoder, pricing or sweep progress schema."""
    if not isinstance(now, dict):
        return None
    if {"tokens", "cap", "elapsed_s"} <= now.keys():
        return f"{now['tokens']}/{now['cap']} tokens · {now['elapsed_s']:.0f}s"
    if {"layer", "expert_rows", "of", "elapsed_s"} <= now.keys():
        return f"layer {now['layer']} · {now['expert_rows']}/{now['of']} experts · {now['elapsed_s']:.0f}s"
    if {"layer", "branches"} <= now.keys():
        return f"layer {now['layer']} · {now['branches']} paths"
    if "layer" in now and isinstance(now.get("rows"), list):
        if "checks" in spec.get("config", {}) and "stream" in spec["config"]:
            return f"layer {now['layer']} · {len(now['rows'])} state measurements"
        size = spec.get("config", {}).get("count")
        count = str(len(now["rows"])) + (f"/{size}" if size else "")
        return f"layer {now['layer']} · {count} experts"
    return None


def recent_studies():
    from q35_trials import STUDIES, read

    if not STUDIES.exists():
        return
    files = sorted(
        STUDIES.glob("*/*/try-*/worker-guard.json"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    for path in files[:8]:
        folder = path.parent
        name = folder.parent.name
        try:
            g = read(path)
            spec = read(folder.parent / "spec.json")
            age = time.time() - path.stat().st_mtime
            note = state(g, age)
            if (folder / "receipt.json").exists():
                receipt = read(folder / "receipt.json")
                note = receipt["state"]
            elif g["exit"] is not None:
                note = "awaiting final receipt"
            parts = []
            if (folder / "partial.json").is_file() and "count" in spec:
                data = read(folder / "partial.json")
                if isinstance(data, dict) and "rows" in data:
                    parts.append(f"{len(data['rows'])}/{spec['count']} tasks")
            if g["exit"] is None and (folder / "progress.json").is_file():
                now = read(folder / "progress.json")
                detail = live_detail(now, spec)
                if detail:
                    parts.append(detail)
            if g["exit"] is None and (folder / "layers.json").is_file():
                rows = read(folder / "layers.json")
                if isinstance(rows, list):
                    parts.append(f"{len(rows)}/40 layers")
            parts.extend(
                (
                    f"{g['peak_footprint'] / GIB:.2f} GiB peak",
                    f"swap +{g['peak_swap_growth'] / 2**20:.2f} MiB",
                )
            )
            if g["stop_reason"]:
                parts.append(g["stop_reason"])
            if "compressor" in g.get("vm_start", {}) and "compressor" in g.get(
                "vm_max", {}
            ):
                growth = max(0, g["vm_max"]["compressor"] - g["vm_start"]["compressor"])
                parts.append(f"system compressor +{growth / GIB:.2f} GiB")
            print(f"{name} · {note} · " + " · ".join(parts))
        except (TypeError, ValueError, OSError, KeyError):
            print(f"{name} · incomplete receipt")


TOOLS = {
    "checkpoint": (
        "q35_checkpoint.py",
        "inspect bank counts, group receipts and active workers",
    ),
    "choices": (
        "q35_choices.py",
        "compare measured development answers and original-model agreement",
    ),
    "compare": (
        "q35_evidence.py",
        "compare completed 64-conversation selection results",
    ),
    "build": ("q35_build.py", "plan, fit and check forty original-weight expert banks"),
    "package": ("q35_bundle_export.py", "preview or export a standalone v2 text model"),
    "replay": (
        "q35_bundle_replay.py",
        "check a packaged model against its pre-export scores",
    ),
    "optimize": (
        "q35_tradeoff_study.py",
        "choose precision and expert residency under read limits",
    ),
    "refine": (
        "q35_refine_study.py",
        "tighten the quality bounds from a completed optimizer study",
    ),
    "labels": (
        "q35_labels.py",
        "check position and answer label sensitivity on 28 questions",
    ),
    "screen": ("q35_screen.py", "run a guarded batch of six-domain development tasks"),
    "screen-report": ("q35_screen_report.py", "compare verified development batches"),
    "answers": (
        "q35_frontier.py",
        "cross weights and caches with reasoning and time limits",
    ),
    "batch": (
        "q35_answers.py",
        "measure unforced answers including original public comparisons",
    ),
    "answer-report": (
        "q35_answer_report.py",
        "compare completed answers at the five deadlines",
    ),
    "kit": ("q35_kit.py", "assemble the offline Mac source preview without weights"),
    "benchmark": (
        "q35_community.py",
        "run a guarded Mac smoke test or inspect a shareable report",
    ),
    "effects": (
        "q35_mosaic.py",
        "rank completed BF16 bank interventions at matched bytes",
    ),
    "joint-profile": (
        "q35_joint_profile.py",
        "bind a verified bundle to a joint optimizer placement",
    ),
    "overlap": ("q35_overlap.py", "check exact prompt prefetch against demand reads"),
    "media": (
        "q35_media.py",
        "isolate how expert storage location affects chat latency",
    ),
    "placement": (
        "q35_placement.py",
        "plan a fixed-size expert cache for an existing v2 model",
    ),
}


def main():
    p = argparse.ArgumentParser(prog="./phase1 qwen35", description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name, (_, purpose) in TOOLS.items():
        sub.add_parser(name, help=purpose)
    if len(sys.argv) > 1 and sys.argv[1] in TOOLS:
        script = Path(__file__).with_name(TOOLS[sys.argv[1]][0])
        os.execv(sys.executable, [sys.executable, "-B", str(script), *sys.argv[2:]])
    sub.add_parser("status", help="inspect local progress without starting Metal")
    sub.add_parser(
        "progress", help="show the most recent Qwen study and token counters"
    )
    import q35_study

    q35_study.options(
        sub.add_parser(
            "study", help="Frozen natural-answer studies and watchdog fixtures"
        )
    )
    storage = sub.add_parser(
        "storage", help="estimate disk requirements without downloading anything"
    )
    storage.add_argument(
        "directory", type=Path, nargs="?", default=ROOT if ROOT.is_dir() else REPO
    )
    acquire = sub.add_parser(
        "stage",
        help="preview, fetch or verify pinned comparison weights on a specific volume",
    )
    acquire.add_argument("directory", type=Path)
    acquire.add_argument("--model", choices=("source", "unsloth"), default="source")
    operation = acquire.add_mutually_exclusive_group()
    operation.add_argument(
        "--fetch",
        action="store_true",
        help="download and verify the selected files directly on that volume",
    )
    operation.add_argument(
        "--verify",
        action="store_true",
        help="read and rehash an existing staged copy offline",
    )
    job = sub.add_parser(
        "run", help="run a single evaluation under the memory watchdog"
    )
    job.add_argument("experiment", choices=JOBS)
    job.add_argument("--name", help="fresh local label for a retest")
    export = sub.add_parser(
        "export", help="write a standalone mixed archive to a new directory"
    )
    export.add_argument("output", type=Path)
    export.add_argument("--name", default="q35-export")
    args = p.parse_args()
    if args.action == "progress":
        transfers()
        recent_studies()
        return
    if args.action == "study":
        try:
            q35_study.execute(args)
        except (
            ValueError,
            OSError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as exc:
            p.error(str(exc))
        return
    if args.action == "stage":
        from nanoquant_mlx.mac.volumes import binding, check_volumes
        from q35_stage import stage

        try:
            disk = binding(REPO)
            if disk and (args.fetch or args.verify):
                args.directory = disk.require_destination(args.directory)
                if args.fetch:
                    check_volumes((REPO, args.directory))
            last_power = -float("inf")

            def preflight():
                from nanoquant_mlx.mac.guard import on_ac, pressure

                nonlocal last_power
                disk.require_destination(args.directory)
                check_volumes((REPO, args.directory))
                if pressure() != 1:
                    raise ValueError("Paused transfer at elevated memory pressure")
                if time.monotonic() - last_power >= 10:
                    if not on_ac():
                        raise ValueError("Resume transfer on AC power")
                    last_power = time.monotonic()

            stage(
                args.directory,
                args.model,
                fetch=args.fetch,
                verify=args.verify,
                preflight=preflight if disk and args.fetch else None,
            )
        except (
            ValueError,
            OSError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as exc:
            p.error(str(exc))
        return
    if args.action == "storage":
        from q35_storage import show

        try:
            show(args.directory)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        return
    if args.action == "status":
        status()
        return
    if args.action == "run":
        name, script, seconds, extra = JOBS[args.experiment]
        name = args.name or name
    else:
        name, script, seconds, extra = (
            args.name,
            "q35_export.py",
            14400,
            ("--output", str(args.output.expanduser().resolve())),
        )
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9-]{0,72}", name):
        p.error("Use a simple alphanumeric or hyphenated experiment label")
    if any(
        (RUNS / (name + suffix)).exists()
        for suffix in (".json", "-guard.json", ".pending")
    ):
        p.error(
            "This label has an existing result. Use --name with a fresh label for a retest."
        )
    if not (ROOT / "control/verified.json").is_file():
        p.error("Stage the Qwen4 control before starting an experiment.")
    RUNS.mkdir(exist_ok=True, parents=True)
    command = [
        sys.executable,
        "-B",
        "-m",
        "nanoquant_mlx.mac.guard",
        "--name",
        name,
        "--gib",
        "10",
        "--require-ac",
        "--swap-mib",
        "192",
        "--timeout-s",
        str(seconds),
        str(REPO / "evals" / script),
        *([] if script == "qwen4_calibrate.py" else ["--name", name]),
        *extra,
    ]
    result = subprocess.run(
        ["caffeinate", "-i", *command],
        cwd=REPO,
        env=dict(os.environ, NQ_RUN_DIR=str(RUNS), VECLIB_MAXIMUM_THREADS="1"),
        check=False,
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
