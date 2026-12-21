"""Run local Gemma or Qwen4 chat under the macOS memory watchdog."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from nanoquant_mlx.mac.assets import (
    ART,
    HERE,
    GiB,
    assistant_ready,
    draft_folder,
    manifest,
)
from nanoquant_mlx.mac.guard import pressure, sysctl, vm
from nanoquant_mlx.mac.policy import STREAM_V2, stream_v2_placement

# name: (folder, process ceiling in GiB, minimum physical memory in GiB)
MODELS = {
    "12b": ("gemma12-4bit", 10.5, 16),
    "sparse": ("gemma26-sparse", 13.5, 16),
    "blend": ("gemma26-blend", 12.0, 16),
    "pocket": ("gemma26-pocket", 11.5, 16),
    "compact": ("gemma31-compact", 13.0, 16),
    "lite": ("gemma31-lite", 13.5, 16),
    "middle": ("gemma31-middle", 14.5, 24),
    "quality": ("gemma31-quality", 15.2, 24),
    "balanced": ("gemma31-balanced", 16.5, 24),
}


def inventory(root=ART):
    sparse_ready = False
    for label, (name, _, _) in MODELS.items():
        path = root / name
        try:
            cfg = json.loads((path / "config.json").read_text())
            standalone = bool(cfg.get("nq_standalone"))
            if standalone and (label not in ("pocket", "blend") or cfg.get("nq_nested")):
                continue
            if label in ("pocket", "blend") and not standalone:
                if not (
                    cfg.get("nq_nested") and sparse_ready and (path / "tokenizer.json").is_file()
                ):
                    continue
                build = json.loads((path / "build.json").read_text())
                with (root / "gemma26-sparse" / "build.json").open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != build["parent_build_sha256"]:
                        continue
                rows = build["blocks"]
                high = cfg.get("nq_high_layers", [])
                if (
                    bool(high) != (label == "blend")
                    or high != build.get("high_layers", [])
                    or not isinstance(high, list)
                    or any(type(i) != int or not 0 <= i < 30 for i in high)
                    or high != sorted(set(high))
                ):
                    continue
                if build["weight_bytes"] != build["parent_weight_bytes"] - sum(
                    row["savings"] for i, row in enumerate(rows) if i not in high
                ):
                    continue
                if len(rows) == 30 and all(
                    row["index"] == i
                    and row["bytes"] == (path / f"grid-{i:03d}.safetensors").stat().st_size
                    for i, row in enumerate(rows)
                ):
                    yield label, build["weight_bytes"]
                continue
            index = json.loads((path / "model.safetensors.index.json").read_text())
            files = set(index["weight_map"].values())
            if not files or not (path / "tokenizer.json").is_file():
                continue
            if any(
                not isinstance(f, str) or Path(f).name != f or not f.endswith(".safetensors")
                for f in files
            ):
                continue
            sizes = {f: (path / f).stat().st_size for f in files}
            if label == "12b":
                raw = manifest("12b")
                want = {k: v[0] for k, v in raw["files"].items() if k.endswith(".safetensors")}
                if sizes != want:
                    continue
            else:
                build = json.loads((path / "build.json").read_text())
                layers = 30 if label in ("sparse", "pocket", "blend") else 60
                if (
                    not cfg.get("nq_mapped")
                    or cfg.get("num_hidden_layers") != layers
                    or bool(cfg.get("enable_moe_block")) != (layers == 30)
                    or (standalone and build.get("profile") != label)
                    or len(files) != layers + 1
                    or build["weight_bytes"] != sum(sizes.values())
                ):
                    continue
            if label == "sparse":
                sparse_ready = True
            yield label, sum(sizes.values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue


def parser():
    ap = argparse.ArgumentParser(
        prog=os.environ.get("NQ_LAUNCH_NAME", "nanoquant-mac"), description=__doc__
    )
    ap.add_argument(
        "prompt", nargs="?", help="omit for interactive chat, or pipe a prompt on stdin"
    )
    ap.add_argument("-m", "--model", choices=["auto", *MODELS, "qwen35"], default="auto",
                    help="Explicit model choice. Automatic selection uses the Gemma presets.")
    ap.add_argument(
        "--preset",
        choices=["26b-stream", STREAM_V2],
        help="26B Sparse profiles with a 5.875 GiB weight cap and 10 GiB process limit. "
        "The v2 profile uses the measured 25-layer streaming layout when it fits.",
    )
    ap.add_argument(
        "--models",
        type=Path,
        default=ART,
        metavar="DIR",
        help="directory containing the model folders (default ./artifacts)",
    )
    ap.add_argument("--qwen-folder", type=Path, help="Explicit control or packed model folder for -m qwen35")
    ap.add_argument("--placement", type=Path, help="V2 cache placement for -m qwen35")
    ap.add_argument("--prompt-span", type=int, choices=(2048,4096,8192), help="Experimental v2 prompt reuse for -m qwen35")
    ap.add_argument("--stream-embedding", action="store_true", help="Stream input rows from a Qwen35 v2 bundle")
    ap.add_argument("--temporary-local", action="store_true", help="Use temporary internal expert weights until Qwen35 exits")
    ap.add_argument("--prefetch-prompt", action="store_true", help="Read the next Qwen35 bank while processing a long prompt")
    ap.add_argument(
        "--list", action="store_true", help="list checkpoints without loading any weights"
    )
    ap.add_argument(
        "--plan",
        action="store_true",
        help="estimate the current RAM budget without opening the model",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="verify local tokenizer and model checksums without loading the GPU",
    )
    ap.add_argument(
        "--benchmark",
        action="store_true",
        help="run three built-in chat prompts (up to 96 tokens each) and print JSON",
    )
    ap.add_argument(
        "--serve",
        action="store_true",
        help="serve a private browser chat and streaming API on 127.0.0.1",
    )
    ap.add_argument("--port", type=int, help="local port for --serve (default 8765)")
    ap.add_argument("--open", action="store_true", help="open the browser when --serve is ready")
    ap.add_argument(
        "--idle-minutes",
        type=int,
        default=0,
        help="release the server after this many idle minutes (default 0, disabled)",
    )
    ap.add_argument(
        "-n", "--max-tokens", type=int, default=256, help="answer length limit (default 256)"
    )
    ap.add_argument(
        "--context",
        type=int,
        help="total prompt + reply limit (4096 by default, 2048 with a 26B preset)",
    )
    ap.add_argument(
        "--effort", choices=("low", "high", "xhigh"),
        help="Qwen35 reasoning setting for --think-tokens, or for browser requests",
    )
    ap.add_argument(
        "--think-tokens",
        type=int,
        default=0,
        metavar="N",
        help="allow up to N extra private reasoning tokens before each reply (0–2048, default 0)",
    )
    ap.add_argument(
        "--stats", action="store_true", help="show speed, latency and allocation on stderr"
    )
    ap.add_argument(
        "--kv-bits", type=int, choices=(4, 8, 16), help="cache precision for keys and values"
    )
    ap.add_argument(
        "--resident-gib",
        type=float,
        metavar="GIB",
        help="lower the 26B or 31B weight budget and read the rest from disk",
    )
    ap.add_argument(
        "--draft",
        type=int,
        choices=range(9),
        default=0,
        metavar="N",
        help="speculate up to N tokens with the matching assistant (0–8, default 0)",
    )
    ap.add_argument(
        "--lookup",
        type=int,
        choices=range(9),
        default=0,
        metavar="N",
        help="try up to N repeated tokens from this chat before each verified step (0–8)",
    )
    return ap


def choose(ram, available, *, room=None, context=4096, kv_bits=16, draft=0, resident=None):
    """Prefer the 26B text decoder when there is room for its tested cache."""
    if ram < 16:
        return None
    options = {k: v for k, v in available.items() if k in MODELS and ram >= MODELS[k][2]}
    if resident is not None:
        options.pop("12b", None)
    if room is not None:
        allowance = weight_budget(
            ram, min(MODELS["sparse"][1], ram * 0.69), room, context, kv_bits, draft, sparse=True
        )
        if resident is not None:
            allowance = min(allowance, resident)
        if "sparse" in options and allowance >= options["sparse"] / GiB:
            return "sparse"
        if "blend" in options and allowance >= options["blend"] / GiB:
            return "blend"
        if "pocket" in options and allowance >= options["pocket"] / GiB:
            return "pocket"
        if "sparse" in options and allowance >= 7.47:
            return "sparse"
        if "12b" in options and room >= options["12b"] / GiB + cache_gib(
            context, kv_bits, "12b"
        ) + 1.8 + (0.38 if draft else 0):
            return "12b"
    order = ("sparse", "blend", "pocket", "12b", "compact", "middle", "quality", "lite", "balanced")
    return next((k for k in order if k in options), None)


def cache_gib(context, bits, model):
    """Estimate retained KV payload, excluding scratch space and ring padding."""
    if model == "12b":
        local, global_ = 40 * 2048, 8 * 512
    elif model in ("pocket", "blend", "sparse"):
        local, global_ = 25 * 2048, 5 * 1024
    else:
        local, global_ = 50 * 4096, 10 * 2048
    elements = 2 * (local * min(context, 1024) + global_ * context)
    width = 16 if bits == 16 else bits + 32 / 64
    return elements * width / (8 * GiB)


def weight_budget(ram, limit, available, context, kv_bits, draft, *, sparse=False):
    """A conservative foreground-use estimate, separate from the watchdog.

    Account for cache metadata, tokenizer and GPU scratch. Available includes
    reclaimable file pages, so keep an additional reserve for the desktop.
    """
    kv = cache_gib(context, kv_bits, "sparse" if sparse else "compact")
    overhead = (1.4 if sparse else 1.05) + kv + (0.38 if draft else 0)
    reserve = 2.0 if ram >= 24 else 1.6
    return min(limit, available - reserve) - overhead


def configure(ap, args):
    """Apply the explicit Phase 1 profile before the normal live memory planner."""
    os.environ.pop("NQ_CACHE_PROFILE", None)
    if args.context is None:
        args.context = 2048 if args.preset else 4096
    if not args.preset:
        return
    if args.model not in ("auto", "sparse"):
        ap.error(f"The {args.preset} preset uses the sparse checkpoint")
    args.model = "sparse"
    if args.resident_gib is None:
        args.resident_gib = 5.875
    elif args.resident_gib > 5.875:
        ap.error("Omit --preset for a retained-weight budget above 5.875 GiB")
    os.environ.update(
        NQ_EXPERT_IO="online",
        NQ_IO_PENALTY="1.5",
        NQ_HEADER_LOAD="1",
        NQ_PACE_EXPERT_LOAD="1",
        NQ_ROW_CACHE="1",
        NQ_PRIOR_TOKENS="4",
        NQ_SELECTIVE_PREFILL="1",
        NQ_COMPACT_PREFILL="1",
        NQ_DIRECT_SLOTS="off",
        NQ_STREAM_SCHEDULE="defer",
        NQ_PREFILL="auto",
        NQ_CODEC="compact",
        NQ_LOAD_METHOD="owned",
    )


def qwen_arguments(ap, args):
    """Use the same guarded worker and memory planner as the Qwen CLI."""
    if (args.preset or args.draft or args.lookup or
            args.kv_bits not in (None, 16) or args.resident_gib is not None):
        ap.error("Qwen35 uses a 16-bit cache and greedy text decoding. Use ./qwen35 --slots to adjust memory.")
    if args.benchmark:
        ap.error("Use ./qwen35 --json with a prompt to measure Qwen35 generation")
    path = getattr(args, "qwen_folder", None)
    directory = path.expanduser().resolve() if path else args.models.expanduser().resolve() / "phase1/qwen4/control"
    argv = ["--folder", str(directory), "--max-tokens", str(args.max_tokens)]
    if getattr(args, "placement", None):
        argv.extend(["--placement", str(args.placement)])
    if getattr(args,"prompt_span",None) is not None:
        argv.extend(["--prompt-span",str(args.prompt_span)])
    if getattr(args,"stream_embedding",False):
        argv.append("--stream-embedding")
    if getattr(args,"temporary_local",False):
        argv.append("--temporary-local")
    if getattr(args,"prefetch_prompt",False):
        argv.append("--prefetch-prompt")
    if args.think_tokens:
        argv.extend(["--think-tokens", str(args.think_tokens)])
    if args.effort:
        argv.extend(["--effort", args.effort])
    for key in ("context", "port", "idle_minutes"):
        value = getattr(args, key)
        if value is not None:
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    for key in ("open", "serve", "stats", "plan", "check"):
        if getattr(args, key):
            argv.append("--" + key)
    if args.prompt is not None:
        argv.extend(["--", args.prompt])
    return argv


def main():
    ap = parser()
    args = ap.parse_args()
    if args.model == "qwen35" and not args.list:
        from nanoquant_mlx.qwen4_chat import main as qwen

        return qwen(qwen_arguments(ap, args))
    if args.qwen_folder or args.placement or args.prompt_span or args.stream_embedding or args.prefetch_prompt or args.temporary_local:
        ap.error("Choose -m qwen35 with --qwen-folder, --placement, --stream-embedding, --prefetch-prompt, --temporary-local or --prompt-span")
    if args.effort:
        ap.error("--effort requires --model qwen35")
    configure(ap, args)
    if sum((args.list, args.plan, args.serve, args.check, args.benchmark)) > 1:
        ap.error("Choose one of --list, --plan, --serve, --check or --benchmark")
    if (args.benchmark or args.check) and args.prompt is not None:
        ap.error("Omit the prompt with --benchmark or --check")
    if args.benchmark and (args.max_tokens < 8 or args.context < 256):
        ap.error("A benchmark needs at least 8 answer tokens and 256 context positions")
    if not 0 <= args.think_tokens <= 2048 or args.think_tokens + args.max_tokens >= args.context:
        ap.error("Choose 0–2048 reasoning tokens and leave space for the prompt and reply")
    directory = args.models.expanduser().resolve()
    os.environ["NANOQUANT_MODELS"] = str(directory)
    available = dict(inventory(directory))
    if args.list:
        for k, (name, _, _) in MODELS.items():
            status = f"{available[k] / GiB:.2f} GiB" if k in available else "unavailable"
            if k in ("pocket", "blend") and k in available:
                cfg = json.loads((directory / name / "config.json").read_text())
                status += (
                    " standalone"
                    if cfg.get("nq_standalone")
                    else " packed in memory (uses sparse checkpoint and extra grids)"
                )
            print(f"{k:10} {name:22} {status}")
        folder = directory / "phase1/qwen4/control"
        status = "unavailable"
        if (folder / "verified.json").is_file():
            from nanoquant_mlx.qwen4_store import Store

            try:
                with Store(folder) as store:
                    size = sum(f.size for f in store.fields.values())
                    status = f"{size / GiB:.2f} GiB (text, streamed)"
            except (KeyError, ValueError, OSError, TypeError):
                status = "incomplete, run ./qwen35 --check"
        print(f"{'qwen35':10} {'phase1/qwen4/control':22} {status}")
        return
    if args.check and args.model != "auto":
        if args.model not in available:
            ap.error(f"Incomplete or missing checkpoint for {args.model}")
        return verify_local(directory, args.model, available, ap)
    if sys.platform != "darwin":
        ap.error("This launcher uses Apple silicon and macOS memory counters")
    if args.serve:
        if args.prompt is not None:
            ap.error("Omit the prompt when using --serve")
        if args.port is None:
            args.port = 8765
        if not 1024 <= args.port <= 65535:
            ap.error("Choose a local port between 1024 and 65535")
        if not 0 <= args.idle_minutes <= 1440:
            ap.error("Choose an idle timeout between 0 and 1440 minutes")
    elif args.port is not None or args.open or args.idle_minutes:
        ap.error("--port, --open and --idle-minutes require --serve")
    ram = sysctl("hw.memsize", "=Q") / GiB
    mem = vm()
    room = (mem["free"] + mem["files"]) / GiB
    if not (1 <= args.max_tokens < args.context <= 8192):
        ap.error("Choose 1 <= max-tokens < context <= 8192")
    if args.resident_gib is not None and (
        not math.isfinite(args.resident_gib) or args.resident_gib < 1
    ):
        ap.error("Use a finite resident budget of at least 1 GiB")
    if args.kv_bits is None:
        args.kv_bits = 16
    candidates = available
    if args.draft and args.model == "auto" and not args.plan:
        candidates = {
            key: size
            for key, size in available.items()
            if assistant_ready(directory / draft_folder(MODELS[key][0]).name)
        }
        if available and not candidates:
            ap.error("No matching assistant is installed. Build with --assistants or omit --draft.")
    model = (
        choose(
            ram,
            candidates,
            room=room,
            context=args.context,
            kv_bits=args.kv_bits,
            draft=args.draft,
            resident=args.resident_gib,
        )
        if args.model == "auto"
        else args.model
    )
    if model not in available:
        ap.error(
            f"No complete checkpoint available in {directory}. Use --list to see the local models."
        )
    if args.check:
        return verify_local(directory, model, available, ap)
    folder, cap, min_ram = MODELS[model]
    if ram < min_ram:
        ap.error(f"{model} requires at least {min_ram} GiB in this launcher")
    limit = min(cap, ram * 0.69)
    if args.preset:
        limit = min(limit, 10.0)
    kv = cache_gib(args.context, args.kv_bits, model)
    budget = available[model] / GiB
    if model == "12b" and args.resident_gib is not None:
        ap.error("The resident-weight control is for 26B and 31B checkpoints")
    if model != "12b":
        budget = weight_budget(
            ram,
            limit,
            room,
            args.context,
            args.kv_bits,
            args.draft,
            sparse=model in ("sparse", "pocket", "blend"),
        )
        if args.resident_gib is not None:
            budget = min(budget, args.resident_gib)
        if budget < {"pocket": 2.5, "blend": 2.5, "sparse": 2.25}.get(model, 1):
            ap.error("Insufficient memory headroom for the model vocabulary and context")
        if budget < available[model] / GiB:
            unit = "experts" if model in ("sparse", "pocket", "blend") else "blocks"
            print(
                f"Up to {budget:.2f} GiB of weights will stay loaded. Reading other "
                f"{unit} from disk can slow replies.",
                file=sys.stderr,
            )
        os.environ["NQ_HOT_GIB"] = str(budget)
        if args.preset == STREAM_V2:
            try:
                layout = stream_v2_placement(directory / folder, int(budget * GiB))
            except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
                ap.error(f"Cannot plan {STREAM_V2}. {exc}")
            if layout is None:
                print(
                    "The v2 cache exceeds the current budget. Using 26b-stream at the lower limit.",
                    file=sys.stderr,
                )
                args.preset = "26b-stream"
            else:
                os.environ["NQ_CACHE_PROFILE"] = STREAM_V2
    elif not args.plan and room < budget + kv + 1.8 + (0.38 if args.draft else 0):
        ap.error("Too little current memory for this fixed 12B checkpoint. See --plan.")
    if args.plan:
        from nanoquant_mlx.mac.policy import preview

        status = "normal" if pressure() == 1 else "elevated"
        full = available[model] / GiB
        try:
            placement = preview(directory / folder, int(budget * GiB))
        except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
            ap.error(f"Cannot plan {model}. {exc}")
        print(f"{folder} on {ram:.0f} GiB of unified memory ({status} pressure)")
        if args.preset:
            print(
                f"  Preset                         {args.preset} (compact, layer-by-layer over 128 tokens)"
            )
        print(f"  Free and file-backed pages    {room:6.2f} GiB")
        print(f"  Packed weights                {full:6.2f} GiB")
        if placement is None:
            print(f"  Retained weights, up to       {min(budget, full):6.2f} GiB")
        else:
            print(f"  Retained weights              {placement['retained_bytes'] / GiB:6.2f} GiB")
            if placement["layers"]:
                print(
                    f"  Weights fetched as needed     {placement['streamed_bytes'] / GiB:6.2f} GiB"
                )
                print(
                    f"  Streaming policy               {placement['policy']} across {placement['layers']} layers"
                )
                if "expert_total" in placement:
                    print(
                        f"  Retained expert codes          {placement['expert_codes']:,} of {placement['expert_total']:,}"
                    )
        print(f"  Estimated KV payload          {kv:6.2f} GiB at {args.context:,} tokens")
        print(f"  Process stop threshold        {limit:6.2f} GiB")
        if model == "12b" and room < budget + kv + 1.8 + (0.38 if args.draft else 0):
            print("  Insufficient current headroom for the 12B checkpoint.")
        print("File pages may be reclaimable. Temporary buffers and other apps also need memory.")
        return
    if args.draft and not assistant_ready(directory / draft_folder(folder).name):
        size = folder.split("-")[0].removeprefix("gemma") + "b"
        ap.error(
            "Missing assistant. Run .venv/bin/python evals/midrange/fetch_assistants.py "
            f"--sizes {size}."
        )
    script = "benchmark.py" if args.benchmark else "local_api.py" if args.serve else "chat.py"
    cmd = [
        sys.executable,
        str(HERE / "guard.py"),
        "--name",
        "mac-bench" if args.benchmark else "mac",
        "--gib",
        str(limit),
        "--swap-mib",
        "192",
        "--quiet",
        str(HERE / script),
        folder,
        str(args.context),
        str(min(args.max_tokens, 96) if args.benchmark else args.max_tokens),
        str(args.draft),
        str(args.kv_bits),
        "1" if args.stats else "0",
    ]
    if args.serve:
        cmd.append(str(args.port))
        os.environ["NQ_OPEN_LOCAL"] = "1" if args.open else "0"
        os.environ["NQ_IDLE_MINUTES"] = str(args.idle_minutes)
        print(f"Loading {folder} for local chat…", file=sys.stderr, flush=True)
    elif args.prompt is not None:
        cmd.append(args.prompt)
    os.environ["NQ_LOOKUP_TOKENS"] = str(args.lookup)
    os.environ["NQ_THINK_TOKENS"] = str(args.think_tokens)
    if args.benchmark:
        from nanoquant_mlx.mac.benchmark import supervise

        return supervise(cmd)
    os.execv(sys.executable, cmd)


def verify_local(directory, model, available, ap):
    from nanoquant_mlx.mac.integrity import check

    try:
        summary = check(directory / MODELS[model][0], inventory_size=available[model])
    except (KeyError, ValueError, TypeError, OSError, AttributeError) as exc:
        ap.error(f"Cannot verify {model}. {exc}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
