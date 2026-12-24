# SPDX-License-Identifier: Apache-2.0
"""Interactive C6 launches. The separate benchmark keeps its stricter admission rules."""

from __future__ import annotations

import html
import json
import os
import sys
from dataclasses import replace
from http.server import HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "kit"
PACKAGE = KIT / "nanoquant-mlx"
sys.path[:0] = [str(ROOT), str(KIT), str(PACKAGE)]

import prepare
from qwen_app import plan, rank, start

GIB = plan.GIB
WARNING = "Low available memory."
SLOTS = 8
CONTEXT = 16384


def desktop():
    return os.environ.get("QWEN_DESKTOP_CHAT") == "1"


def interactive(row, state):
    """Keep the actual measurement, reporting only its reserve shortfall as advisory."""
    available = state["headroom"]
    if type(available) is not int or not 0 <= available <= state["ram"]:
        raise ValueError("Invalid memory reading")
    target = row["min_headroom"]
    advisory = {"memory headroom"}
    if desktop():
        advisory.add("connect power")
    blocked = [reason for reason in row["blocked"] if reason not in advisory]
    warnings = []
    if available < target:
        warnings.append(
            f"{WARNING} {available / GIB:.2f} GiB available at startup, "
            f"{target / GIB:.3f} GiB recommended. "
            "Replies may slow down. Chat can stop if pressure or swap rises."
        )
    return row | {"blocked": blocked, "warnings": warnings}


def select(rows, state, storage, workspace, thinking):
    eligible = [
        interactive(r, state)
        for r in rows
        if storage in ("auto", r["storage"]) and workspace in ("auto", r["workspace"])
    ]
    # Prefer standard above its recommendation. Under it, choose small, even
    # if small also has a warning. Never replace an explicit workspace choice.
    ready = [r for r in eligible if not r["blocked"]]
    preferred = [r for r in ready if not r["warnings"]]
    if not preferred and workspace == "auto":
        preferred = [r for r in ready if r["workspace"] == "small"]
    chosen = plan.choose(preferred or ready, storage, workspace, thinking)
    return {
        "conditions": state,
        "options": eligible,
        "selected": chosen,
        "warnings": chosen["warnings"] if chosen else [],
        "ranked": False,
        "scope": "Interactive chat. Free plus file-backed memory is a recommendation.",
    }


def inspect(folder, options):
    name, root, shape = plan.available(folder.expanduser())
    if desktop():
        import prebuilt

        if name != "c6":
            raise ValueError("Choose a C6 model folder")
        # The planner already checks the pinned manifest and weight sizes.
        # Check the small support files before loading a user-selected folder.
        files = prebuilt.inventory()
        for key in prebuilt.SUPPORT:
            path = root / key
            if path.is_symlink() or not path.is_file() or path.stat().st_size != files[key][0]:
                raise ValueError(f"Missing or incomplete model file {key}")
    state = start.conditions()
    rows = plan.layouts(name, shape, root, state)
    result = select(
        rows, state, options.storage, options.workspace, options.think_tokens or 2048
    )
    return root, shape, result


def allocation(folder, shape, result, options):
    """Recompute the exact, fixed 8-slot allocation before creating the model."""
    from nanoquant_mlx import active_budget, active_bundle_policy, qwen4_chat

    row = result["selected"]
    if not row or row["blocked"]:
        raise ValueError("No safe launch plan")
    args = qwen4_chat.options(
        [
            *plan.arguments(folder, row),
            "--serve",
            "--stats",
            "--port",
            str(options.port or 8765),
            "--idle-minutes",
            str(options.idle_minutes),
            *([] if options.no_open else ["--open"]),
        ]
    )
    if args.slots != SLOTS or args.context != CONTEXT or not args.stream_embedding:
        raise ValueError("Unexpected interactive cache configuration")
    configured = replace(
        shape,
        temporary_local=args.temporary_local,
        stream_embedding=True,
        prompt_order=args.prefill_order,
        prompt_span=args.prompt_span,
        prefetch_prompt=args.prefetch_prompt,
    )
    slots = [SLOTS] * 40
    estimate = configured.estimate(slots, CONTEXT)
    quote = active_budget.study_estimate(estimate["estimated_peak"])
    host = result["conditions"]
    if (
        any(quote[k] != row[k] for k in quote)
        or quote["limit"] > min(active_budget.GUARD, host["ram"] * 7 // 10)
        or host["pressure"] != 1
        or (not desktop() and not host["powered"])
    ):
        raise ValueError("Unexpected resource plan or unsafe machine state")
    report = {
        **estimate,
        "model_sha256": shape.key,
        "payload": shape.payload,
        "layer_codes": list(shape.codes),
        "layer_slots": slots,
        "slots": SLOTS,
        "context": CONTEXT,
        "storage": "bundle-v2",
        "policy": "uniform",
        "prefill_order": args.prefill_order,
        "reasoning_effort": args.effort,
        "reasoning_tokens": args.think_tokens,
        "guard": quote["limit"],
        "min_headroom": quote["min_headroom"],
        "headroom": host["headroom"],
        "warnings": result["warnings"],
    }
    rank.validate_plan(row | {"launch_headroom": row["min_headroom"]}, row, report)
    params = {
        "capacity": slots,
        "factory": active_bundle_policy.make_slots,
        "stream_embedding": True,
    }
    return args, report, params


def display(result):
    state = result["conditions"]
    print(f"Qwen4 35B · {state['headroom'] / GIB:.2f} GiB free plus file-backed")
    for row in result["options"]:
        status = ", ".join(row["blocked"]) or (
            "available with warning" if row["warnings"] else "available"
        )
        print(
            f"  {row['profile']:<11} {row['workspace']:<9} {row['storage']:<9} "
            f"{row['min_headroom'] / GIB:.3f} GiB recommended · {status}"
        )
    if row := result["selected"]:
        print(
            f"Selected {row['profile']} · {row['workspace']} workspace · {row['storage']} "
            f"· 16K context · up to {row['thinking']} thinking tokens"
        )
        if row["temporary"]:
            print(f"Temporary internal storage {row['temporary'] / GIB:.3f} GiB.")
        elif row["storage"] == "in-place":
            print("Weights stay in place. External reads can be slower.")
        if row["workspace"] == "small":
            print(
                "Prefetch is off. Longer prompts can be slower and give different answers."
            )
        for warning in result["warnings"]:
            print("Warning. " + warning, file=sys.stderr, flush=True)
    else:
        print("No eligible launch. Check power, pressure, physical RAM and storage.")


def guarded_command(row, folder, options):
    # This is an interactive run, not a scored visit. The guard enforces actual
    # footprint, pressure, swap growth, exclusive use and disk reserves.
    return [
        sys.executable,
        "-B",
        *([str(ROOT / "desktop_guard.py")] if desktop() else ["-m", "nanoquant_mlx.mac.guard"]),
        "--name",
        f"q35-chat-{os.getpid()}",
        "--gib",
        str(row["limit"] / GIB),
        "--desktop-battery" if desktop() else "--require-ac",
        "--swap-mib",
        "192",
        "--quiet",
        str(Path(__file__).resolve()),
        "--worker",
        "--folder",
        str(folder),
        "--workspace",
        row["workspace"],
        "--storage",
        row["storage"],
        "--think-tokens",
        str(row["thinking"]),
        "--port",
        str(options.port or 8765),
        "--idle-minutes",
        str(options.idle_minutes),
        *(["--no-open"] if options.no_open else []),
    ]


def warning_page(body, notice):
    marker = b'<div id="error"'
    if not notice:
        return body
    if body.count(marker) != 1:
        raise ValueError("Unknown chat layout")
    panel = (
        '<details id="memory-advice" open><summary>Low available memory</summary>'
        '<div role="status">'
        + html.escape(notice.removeprefix(WARNING).strip())
        + "</div></details>\n      "
    ).encode()
    return body.replace(marker, panel + marker)


def serve(model, codec, args, notice):
    from nanoquant_mlx.mac import local_api, q35_api

    if not notice:
        return q35_api.run(model, codec, args)

    class Handler(local_api.Handler):
        def do_GET(self):
            if self.path not in ("/", "/style.css"):
                return super().do_GET()
            if not self.allowed():
                return self.error("Use the local URL printed by the launcher.", 403)
            name, mime = local_api.ROUTES[self.path]
            content = (local_api.WEB / name).read_bytes()
            if self.path == "/":
                content = warning_page(content, notice)
            else:
                content += b"""
#memory-advice{margin:0 0 10px;padding:10px 14px;border:1px solid #e9d5a5;
border-radius:12px;color:#704809;background:#fff7e6;font-size:13px;line-height:1.45}
#memory-advice summary{font-weight:600;cursor:pointer}
#memory-advice div{margin-top:4px}
"""
            self.start(200, mime, len(content))
            self.wfile.write(content)

    try:
        server = HTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        raise ValueError(f"Cannot open local port {args.port}") from exc
    with server:
        server.engine = q35_api.QwenEngine(
            model,
            codec,
            args.max_tokens,
            args.chunk,
            args.stats,
            thinking=args.think_tokens,
            effort=args.effort,
        )
        server.engine.info["idle_minutes"] = args.idle_minutes
        if notice:
            server.engine.info["memory_warning"] = notice
        print(
            f"Open http://127.0.0.1:{server.server_port}  ·  Qwen4 35B  ·  Ctrl+C to stop",
            flush=True,
        )
        if args.open:
            local_api.open_browser(server.server_port)
        local_api.serve(server, args.idle_minutes)


def worker(folder, shape, result, options):
    from nanoquant_mlx import qwen4_chat
    from nanoquant_mlx.mac.common import limits

    args, report, params = allocation(folder, shape, result, options)
    if report["guard"] != int(os.environ.get("NQ_LIMIT_BYTES", "0")) or report[
        "model_sha256"
    ] != os.environ.get("NQ_BUNDLE_SHA256"):
        raise ValueError("Worker needs the guarded model and matching process limit")
    initial = os.environ.get("QWEN_CHAT_WARNING", "")
    notice = next(iter(result["warnings"]), initial)
    if notice and not initial:
        print("Warning. " + notice, file=sys.stderr, flush=True)
    limits()
    with qwen4_chat.store_type(args)(folder, workers=args.workers) as store:
        codec = qwen4_chat.Codec(folder)
        model = qwen4_chat.instantiate(store, args, report, params)
        serve(model, codec, args, notice)


def main(argv, *, raw_plan=False):
    os.umask(0o077)
    is_worker = argv[:1] == ["--worker"]
    options = start.parameters(argv[1:] if is_worker else argv)
    if options.rank:
        raise ValueError("Use the kit ranking command for a measured scorecard")
    if options.pick:
        folder = start.choose_folder()
        if not folder:
            return
    else:
        folder = options.folder[0]
    prepare.verified(KIT)
    folder, shape, result = inspect(folder, options)
    row = result["selected"]
    if not is_worker:
        if options.json and not raw_plan:
            print(json.dumps(result, indent=2, allow_nan=False))
        elif not raw_plan:
            display(result)
        if options.plan:
            if raw_plan:
                report = allocation(folder, shape, result, options)[1]
                print(json.dumps(report, indent=2, allow_nan=False))
            return
    if not row:
        reasons = sorted({r for option in result["options"] for r in option["blocked"]})
        raise ValueError("Launch blocked by " + ", ".join(reasons))
    if is_worker:
        return worker(folder, shape, result, options)
    env = dict(
        os.environ,
        PYTHONPATH=str(PACKAGE),
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        NQ_BUNDLE_SHA256=row["model"],
        QWEN_CHAT_WARNING=next(iter(row["warnings"]), ""),
    )
    for key in ("NQ_LIMIT_BYTES", "NQ_RUN_DIR", "PYTHONHOME"):
        env.pop(key, None)
    print("Keep the model drive connected. Control-C stops chat.", flush=True)
    os.chdir(ROOT)
    os.execve(sys.executable, guarded_command(row, folder, options), env)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyError, OSError, ValueError, ImportError) as exc:
        raise SystemExit(f"Qwen chat unavailable. {exc}") from None
