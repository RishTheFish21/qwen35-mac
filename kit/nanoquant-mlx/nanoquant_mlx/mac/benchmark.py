"""Reproducible local chat measurements without an evaluation corpus or a network."""

import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

from nanoquant_mlx.mac.assets import ART, GiB


CASES = (
    (
        "write",
        "In about 90 words, describe a morning walk through a small town by the sea. Use concrete details.",
    ),
    (
        "code",
        "Write a short Python function to group a sequence of words by first letter. Include a docstring and a test.",
    ),
    (
        "reason",
        "A bus covers 90 km at 45 km/h and then 90 km at 60 km/h. Find the overall average speed. Include the arithmetic and explain the result.",
    ),
)


def combine(data, guard):
    if (
        guard["exit"] != 0
        or guard["stop_reason"]
        or len(data["trials"]) != len(CASES)
        or [r["case"] for r in data["trials"]] != [k for k, _ in CASES]
    ):
        raise ValueError("Incomplete benchmark")
    return dict(
        data,
        memory=dict(
            physical_bytes=guard["ram"],
            process_limit_bytes=guard["limit"],
            process_peak_bytes=guard["peak_footprint"],
            peak_resident_bytes=guard["peak_resident"],
            swap_growth_bytes=guard["peak_swap_growth"],
            worst_pressure=guard["max_pressure"],
        ),
    )


def supervise(command):
    """Wait for the watchdog's final sample after the model process exits."""
    with tempfile.TemporaryDirectory(prefix="nq-bench-") as directory:
        env = dict(os.environ, NQ_RUN_DIR=directory)
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as child:
            try:
                output, _ = child.communicate()
            except KeyboardInterrupt:
                # The terminal also signals the watchdog. Allow its own process
                # group to shut down the Metal child and take the final sample.
                child.wait()
                raise SystemExit(130)
            if child.returncode:
                raise SystemExit(child.returncode)
        summary = json.loads((Path(directory) / "mac-bench-guard.json").read_text())
        result = combine(json.loads(output), summary)
        mem = result["memory"]
        print(
            f"{result['model']}   {result['tokens_per_second']:.2f} tokens/s   "
            f"{mem['process_peak_bytes'] / GiB:.2f} GiB peak   "
            f"{mem['swap_growth_bytes'] / 2**20:.0f} MiB swap growth",
            file=sys.stderr,
        )
        print(json.dumps(result, indent=2, allow_nan=False))


def measure(name, context, limit, depth, bits, verbose):
    import mlx.core as mx
    from nanoquant_mlx.mac.chat import open_session
    from nanoquant_mlx.mac.common import prompt, storage, bytes_requested
    from nanoquant_mlx.mac.policy import options, preview
    from nanoquant_mlx.mac.reasoning import generate

    start = perf_counter()
    session, tok = open_session(name, context, depth, bits, verbose)
    cold = perf_counter() - start
    notes = storage(session.model, ART / name)
    if notes["streamed_weight_bytes"]:
        plan = preview(ART / name, int(float(os.environ["NQ_HOT_GIB"]) * GiB))
        if plan is not None and notes["retained_bytes"] != plan["retained_bytes"]:
            raise ArithmeticError("Retained weights differ from the CLI plan")
        notes["streaming_settings"] = options(ART / name)
        notes["placement"] = plan
    thinking = int(os.getenv("NQ_THINK_TOKENS", "0"))
    list(session.generate(prompt(tok, "Name three colors."), 4))
    trials = []
    total_sec = 0.0
    n = 0
    for label, text in CASES:
        session.reset()
        ids = prompt(tok, text)
        before = bytes_requested(session.model)
        start = perf_counter()
        generated = []
        for token in generate(session, tok, ids, limit, thinking):
            if not generated:
                first = perf_counter()
                prefill = bytes_requested(session.model)
            generated.append(token)
            last = perf_counter()
        if len(generated) < 2:
            raise ValueError("Unexpectedly short benchmark reply")
        n += len(generated) - 1
        total_sec += last - first
        trial = dict(
            case=label,
            input_tokens=session.stats.prompt_tokens,
            output_tokens=len(generated),
            reasoning_tokens=session.stats.reasoning_tokens,
            reasoning_limited=session.stats.reasoning_limited,
            ended=session.stats.ended,
            prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            reply_sha256=hashlib.sha256(json.dumps(generated).encode()).hexdigest(),
            first_token_seconds=first - start,
            tokens_per_second=(len(generated) - 1) / (last - first),
            prompt_read_bytes=prefill - before,
            decode_read_bytes=bytes_requested(session.model) - prefill,
            cache_bytes=None if thinking else sum(entry.nbytes for entry in session.cache),
            predicted=session.stats.proposed,
            accepted=session.stats.accepted,
        )
        trials.append(trial)
        print(
            f"{label}   {trial['tokens_per_second']:.2f} tokens/s   {first - start:.3f}s to first token",
            file=sys.stderr,
            flush=True,
        )
    return dict(
        protocol="mac-chat-think-1" if thinking else "mac-chat-1",
        thinking_budget=thinking,
        model=name,
        device=mx.device_info()["device_name"],
        macos=platform.mac_ver()[0],
        mlx=mx.__version__,
        context=context,
        kv_bits=bits,
        draft=depth,
        lookup=int(os.getenv("NQ_LOOKUP_TOKENS", "0")),
        prefill_chunk=session.chunk,
        limit=limit,
        load_seconds=cold,
        tokens_per_second=n / total_sec,
        median_first_token_seconds=statistics.median(v["first_token_seconds"] for v in trials),
        peak_mlx_bytes=mx.get_peak_memory(),
        trials=trials,
        **notes,
    )


if __name__ == "__main__":
    name, ctx, length, depth, bits, verbose = sys.argv[1:]
    print(
        json.dumps(
            measure(name, int(ctx), int(length), int(depth), int(bits), bool(int(verbose))),
            allow_nan=False,
        )
    )
