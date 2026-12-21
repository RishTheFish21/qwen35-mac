"""Guarded Qwen4 35B text generation with a bounded per-layer expert cache."""

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .active_budget import GIB, GUARD
from .active_deploy import archived, bundled, describe, instantiate, store_type
from .qwen4_store import REVISION

ROOT = (
    Path(os.environ.get("NANOQUANT_MODELS", Path.cwd() / "artifacts"))
    .expanduser()
    .resolve()
    / "phase1/qwen4"
)


class Codec:
    """Qwen4-compatible simple text turns, reasoning off. Escape control IDs in content."""

    def __init__(self, folder):
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        names = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
        controls = tuple(self.tokenizer.token_to_id(s) for s in names)
        if controls != (248044, 248045, 248046, 248068, 248069):
            raise ValueError("Unexpected Qwen4 tokenizer")
        self.start, self.end = controls[1:3]
        self.stop = {controls[0], self.end}
        self.tokenizer.encode_special_tokens = True
        self.prefix = [
            self.start,
            *self.encode("system\nReasoning effort is set to off."),
            self.end,
        ]
        self.suffix = [
            self.end,
            *self.encode("\n"),
            self.start,
            *self.encode("assistant\n"),
            controls[3],
            controls[4],
        ]

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def user(self, text, initial=True):
        return [
            *(self.prefix if initial else []),
            *self.encode("\n"),
            self.start,
            *self.encode("user\n" + text),
            *self.suffix,
        ]

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def generate(model, codec, user, limit, *, show=False, prefix=(), trace=None, chunk=96):
    """A turn returns pending context tokens for the next turn, avoiding duplicate decode."""
    import mlx.core as mx

    inputs = list(prefix) + codec.user(user, initial=model.offset == 0)
    if not limit > 0 or len(inputs) + model.offset + limit > model.context:
        raise ValueError(
            f"Turn requires {len(inputs) + model.offset + limit} tokens with output reserved. Context is {model.context}."
        )
    if not 1 <= chunk <= 128:
        raise ValueError("Prompt chunk must be 1 to 128 tokens")
    stats = model.store.stats
    table = getattr(model, "embedding", None)
    table_start = getattr(table, "requested", 0)
    before = stats.copy()
    read0 = sum(b.read_seconds for b in model.layers)
    stream = DecodeStream(skip_special_tokens=False)
    tokens = []
    start = time.perf_counter()
    logits = model.prefill(inputs, chunk=chunk, trace=trace)
    prompt_stats = stats.copy()
    table_boundary = getattr(table, "requested", 0)
    read1 = sum(b.read_seconds for b in model.layers)
    times = []
    ended = False
    for step in range(limit):
        if step:
            logits = model.run([tokens[-1]], trace=trace)
        token = int(mx.argmax(logits[0, -1, : codec.tokenizer.get_vocab_size()]).item())
        if token in codec.stop:
            ended = True
            break
        times.append(time.perf_counter())
        tokens.append(token)
        if show:
            text = stream.step(codec.tokenizer, token) or ""
            print(
                re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text), end="", flush=True
            )
    end = time.perf_counter()
    if show:
        print()
    pending = [codec.end] if ended else [tokens[-1], codec.end]
    delta = stats - prompt_stats
    events = [t - s for s, t in itertools.pairwise(times)]
    result = {
        "text": codec.decode(tokens),
        "input_tokens": len(inputs),
        "output_tokens": len(tokens),
        "token_ids": tokens,
        "ended": ended,
        "first_seconds": times[0] - start if times else None,
        "decode_tps": len(events) / sum(events) if events else None,
        "seconds": end - start,
        "prompt_expert_bytes": prompt_stats["expert_bytes"] - before["expert_bytes"],
        "decode_expert_bytes": delta["expert_bytes"],
        "prompt_embedding_bytes": table_boundary - table_start,
        "decode_embedding_bytes": getattr(table, "requested", 0) - table_boundary,
        "decode_unique": delta["unique"],
        "decode_hits": delta["hits"],
        "prompt_read_seconds": read1 - read0,
        "decode_read_seconds": sum(b.read_seconds for b in model.layers) - read1,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }
    return result, pending


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument(
        "--think-tokens",
        type=int,
        default=0,
        metavar="N",
        help="Allow up to 2,048 private tokens before the answer. Default 0.",
    )
    parser.add_argument(
        "--effort",
        choices=("low", "high", "xhigh"),
        help="Qwen reasoning setting when a token budget is enabled. Defaults to low.",
    )
    parser.add_argument("--chunk", type=int, default=96)
    parser.add_argument(
        "--slots",
        type=int,
        help="Set a uniform cache (0–88 rows, or up to 256 in v2 bundles)",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--folder", type=Path, default=ROOT / "control")
    parser.add_argument(
        "--stream-embedding",
        action="store_true",
        help="Read input rows on demand in a v2 bundle, retaining a 2,048-row cache.",
    )
    parser.add_argument(
        "--placement",
        type=Path,
        help="Use a saved v2 cache placement for this bundle and context",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output one result, including generated token IDs",
    )
    parser.add_argument("--stats", action="store_true")
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Experimental 2/3/4-bit generation. Rebuild the compact projections from local weights at startup.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Rehash the standalone mixed archive with --check",
    )
    parser.add_argument(
        "--prefill-order",
        choices=(
            "auto",
            "standard",
            "locality",
            "grouped",
            "demand",
            "sorted-exact",
            "sorted-bf16",
            "sorted-fp16",
        ),
        default="auto",
        help="Use grouped to sort calls by expert, or demand to overlap required reads and computation on a v2 prompt (256–960 new tokens). Sorted modes include 256–960 tokens and longer overlapped groups. BF16 and FP16 sorted modes change arithmetic. Locality applies to expanded 4-bit up to 2048 context.",
    )
    parser.add_argument(
        "--policy",
        choices=("auto", "uniform", "direct", "expanded", "baseline", "best"),
        default="auto",
        help="Use a memory-aware cache by default. Baseline and best are experimental local studies.",
    )
    parser.add_argument(
        "--check", action="store_true", help="Check local files without loading the GPU"
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Show the current memory plan without loading the GPU",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start loopback chat with a streaming HTTP API",
    )
    parser.add_argument("--port", type=int, help="Loopback port (default 8765)")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the browser after --serve loads the model",
    )
    parser.add_argument(
        "--idle-minutes",
        type=int,
        default=0,
        help="Close after this many idle minutes (0 disables)",
    )
    parser.add_argument(
        "--prompt-span",
        type=int,
        choices=(2048, 4096, 8192),
        help="Reuse expert rows across prompt windows in a v2 bundle (experimental)",
    )
    parser.add_argument(
        "--prefetch-prompt",
        action="store_true",
        help="Read the next expert bank during long prompts. Requires a v2 model and extra workspace.",
    )
    parser.add_argument(
        "--temporary-local",
        action="store_true",
        help="Copy and verify external v2 experts on internal storage for the session. Requires 64 GiB free afterward.",
    )
    args = parser.parse_args(argv)
    if args.prefetch_prompt and args.prompt_span is None:
        args.prompt_span = next(
            (s for s in (8192, 4096, 2048) if s <= args.context), None
        )
        if args.prompt_span is None:
            parser.error("Use --prefetch-prompt with a context of at least 2048")
    args.folder = args.folder.expanduser().resolve()
    if args.prefill_order in (
        "grouped",
        "demand",
        "sorted-exact",
        "sorted-bf16",
        "sorted-fp16",
    ) and (not bundled(args) or args.mixed or args.check or args.chunk != 96):
        parser.error(
            "Grouped, demand and sorted prefill require a v2 bundle and 96-token chunks for planning or generation."
        )
    if args.temporary_local and (not bundled(args) or args.mixed or args.check):
        parser.error("Use --temporary-local for v2 planning or generation.")
    if args.stream_embedding and (not bundled(args) or args.mixed or args.check):
        parser.error(
            "Use --stream-embedding with a v2 bundle for planning or generation."
        )
    if args.prompt_span is not None and (
        not bundled(args) or args.prompt_span > args.context or args.check or args.mixed
    ):
        parser.error(
            "Use --prompt-span for v2 planning or generation within the context length"
        )
    if args.placement:
        if (
            not bundled(args)
            or args.slots is not None
            or args.policy != "auto"
            or args.mixed
            or args.check
        ):
            parser.error(
                "Use --placement alone with a v2 model folder for planning or generation"
            )
        args.placement = args.placement.expanduser().resolve()
    if args.effort and not args.think_tokens and not args.serve:
        parser.error("Use --think-tokens N with --effort to enable reasoning")
    args.effort = args.effort or "low"
    if (
        not 0 <= args.think_tokens <= 2048
        or args.max_tokens + args.think_tokens >= args.context
    ):
        parser.error(
            "Use 0–2048 reasoning tokens and leave context for the prompt and reply"
        )
    if args.verify and (not args.check or not archived(args)):
        parser.error(
            "--verify requires --check and a packed mixed archive. For control files use evals/qwen4_fetch.py --verify."
        )
    if (
        args.mixed
        and not archived(args)
        and (
            args.slots is not None or args.policy not in ("auto", "direct", "expanded")
        )
    ):
        parser.error("--mixed uses the direct or expanded layouts. Omit --slots.")
    if sum((args.check, args.plan, args.serve)) > 1:
        parser.error("Choose only one of --serve, --check or --plan")
    if (args.serve or args.check or args.plan) and args.prompt is not None:
        parser.error("Omit the prompt with --serve, --check or --plan")
    if args.slots is not None and args.policy not in ("auto", "uniform"):
        parser.error("--slots requires --policy auto or uniform")
    if args.serve:
        if args.port is None:
            args.port = 8765
        if not 1024 <= args.port <= 65535 or not 0 <= args.idle_minutes <= 1440:
            parser.error("Use a port between 1024 and 65535 and 0–1440 idle minutes")
    elif args.port is not None or args.open or args.idle_minutes:
        parser.error("--open, --port and --idle-minutes require --serve")
    bound = 256 if args.slots is not None and args.slots > 88 and bundled(args) else 88
    if (
        (args.slots is not None and not 0 <= args.slots <= bound)
        or not 1 <= args.chunk <= 128
        or not 1 <= args.max_tokens < args.context <= 16384
    ):
        parser.error(
            f"Use 0–{bound} slots, a 1–128 token chunk, and a context up to 16384 tokens"
        )
    if args.json and args.prompt is None and not args.plan:
        parser.error("--json needs a prompt")
    return args


def thought_turn(engine, messages, user, args):
    """Reuse the API implementation. Re-render only public history on the next turn."""
    turns = [*messages, {"role": "user", "content": user}]
    ids = engine.prepare(turns, args.max_tokens, args.think_tokens)
    start = time.perf_counter()
    for part in engine.stream(ids, args.max_tokens, args.think_tokens):
        if not args.json:
            print(
                re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", part), end="", flush=True
            )
    elapsed = time.perf_counter() - start
    if not args.json:
        print()
    reason, usage, timings = engine.result()
    text = engine.codec.decode(engine.answer)
    messages[:] = [*turns, {"role": "assistant", "content": text}]
    return {
        "text": text,
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": timings["answer_tokens"],
        "token_ids": engine.answer,
        "ended": reason == "stop",
        "reasoning_tokens": usage["completion_tokens_details"]["reasoning_tokens"],
        "reasoning_limited": timings["reasoning_limited"],
        "effort": args.effort,
        "first_seconds": timings["time_to_first_token"],
        "decode_tps": timings["tokens_per_second"],
        "seconds": elapsed,
        "weight_read_bytes": timings["weight_read_bytes"],
        "peak_mlx_bytes": timings["peak_mlx_bytes"],
    }


def worker(args):
    guard_limit = int(os.environ.get("NQ_LIMIT_BYTES", "0"))
    report, plan = describe(args, ceiling=min(GUARD, guard_limit), launching=False)
    expected = os.environ.get("NQ_BUNDLE_SHA256")
    if report.get("model_sha256") != expected or report["guard"] > guard_limit:
        raise ValueError("Worker memory ceiling or bundle identity changed")
    capacity = report["slots"]
    from .mac.common import limits

    limits()
    start = time.perf_counter()
    with store_type(args)(args.folder, workers=args.workers) as store:
        codec = Codec(args.folder)
        model = instantiate(store, args, report, plan)
        mode = "4bit" if report["storage"] == "control" else "mixed"
        load_time = time.perf_counter() - start
        if args.serve:
            from .mac.q35_api import run

            return run(model, codec, args)
        pending = ()
        messages = []
        if args.think_tokens:
            from .mac.q35_api import QwenEngine

            engine = QwenEngine(
                model,
                codec,
                args.max_tokens,
                args.chunk,
                thinking=args.think_tokens,
                effort=args.effort,
            )
        interactive = args.prompt is None
        if interactive:
            print("Qwen4 35B · /reset clears the conversation · /quit exits")
        while True:
            try:
                user = input("You > ") if interactive else args.prompt
            except EOFError:
                break
            if interactive and user in ("/quit", "/exit"):
                break
            if interactive and user == "/reset":
                model.reset()
                pending = ()
                messages.clear()
                continue
            try:
                if args.think_tokens:
                    out = thought_turn(engine, messages, user, args)
                else:
                    out, pending = generate(
                        model,
                        codec,
                        user,
                        args.max_tokens,
                        show=not args.json,
                        prefix=pending,
                        chunk=args.chunk,
                    )
            except ValueError as error:
                if not interactive:
                    raise
                print(error, file=sys.stderr)
                model.reset()
                pending = ()
                messages.clear()
                print("Context reset.", file=sys.stderr)
                continue
            out.update(
                model=f"Qwen4-35B-A3B-{mode}-text",
                storage=report["storage"],
                prefill_order=report["prefill_order"],
                stream_embedding=report.get("stream_embedding", False),
                prefetch_prompt=report.get("prefetch_prompt", False),
                temporary_expert_bytes=report.get("temporary_expert_bytes", 0),
                temporary_copy_s=getattr(store, "local_copy", {}).get(
                    "verified_s", 0.0
                ),
                embedding_cache_bytes=report.get("embedding_cache_bytes", 0),
                revision=REVISION,
                policy=report["policy"],
                layers=len(model.layers),
                slots=capacity,
                load_seconds=load_time,
                reserved_expert_bytes=report["expert_bytes"],
            )
            if report["storage"] == "bundle-v2":
                out.update(
                    model_sha256=report["model_sha256"],
                    packed_bytes=report["payload"],
                    lookup_bits=report["lookup_bits"],
                    full_layers=report["full_layers"],
                    layer_slots=report["layer_slots"],
                    estimated_peak=report["estimated_peak"],
                    prompt_span=report["prompt_span"],
                    prompt_workspace=report["prompt_workspace"],
                    guard_bytes=guard_limit,
                )
            if args.json:
                print(json.dumps(out, ensure_ascii=False))
            elif args.stats:
                detail = ""
                if args.think_tokens:
                    state = "budget reached" if out["reasoning_limited"] else "closed"
                    detail = f"{out['reasoning_tokens']} reasoning tokens ({args.effort}, {state}) · "
                print(
                    detail
                    + f"{out['output_tokens']} tokens · {out['first_seconds'] or 0:.2f} s to first token · "
                    f"{out['decode_tps'] or 0:.2f} tokens/s · {mode} · {report['policy']} · {capacity} mean slots/layer",
                    file=sys.stderr,
                )
            if not interactive:
                break


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = options(argv)
    if args.plan:
        try:
            report, _ = describe(args)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        report.update(
            model="Qwen4-35B-A3B-4bit-text"
            if report["storage"] == "control"
            else "Qwen4-35B-A3B-mixed-text",
            revision=REVISION,
            reasoning_tokens=args.think_tokens,
            reasoning_effort=args.effort if args.think_tokens else "off",
            receipt_present=archived(args) or (args.folder / "verified.json").is_file(),
        )
        print(json.dumps(report, indent=None if args.json else 2))
        return
    if not archived(args) and not (args.folder / "verified.json").exists():
        raise SystemExit(
            "Qwen4 weights are incomplete. Run .venv/bin/python evals/qwen4_fetch.py first."
        )
    if args.check:
        kwargs = {"verify": args.verify} if archived(args) else {}
        with store_type(args)(args.folder, **kwargs) as store:
            Codec(args.folder)
            for i in range(40):
                store.expert_fields(i)
            detail = (
                "verified SHA-256 payloads"
                if args.verify
                else "checked receipt and sizes"
            )
            print(
                f"Qwen4 text · 40 layers · {len(store.fields)} tensor descriptors · {detail}"
            )
        return
    logs = ROOT / "runs" if archived(args) else args.folder.parent / "runs"
    logs.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, NQ_RUN_DIR=str(logs), VECLIB_MAXIMUM_THREADS="1")
    env.pop("NQ_BUNDLE_SHA256", None)
    limit, extras = GUARD, []
    if bundled(args):
        try:
            report, _ = describe(args)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        env["NQ_BUNDLE_SHA256"] = report["model_sha256"]
        limit = report["guard"]
        extras = ["--min-headroom", str(report["min_headroom"])]
    command = [
        sys.executable,
        "-B",
        "-m",
        "nanoquant_mlx.mac.guard",
        "--name",
        f"q35-{os.getpid()}",
        "--gib",
        str(limit / GIB),
        *extras,
        "--swap-mib",
        "192",
        "--quiet",
        str(Path(__file__).with_name("qwen4_worker.py")),
        *argv,
    ]
    result = subprocess.run(command, env=env, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
