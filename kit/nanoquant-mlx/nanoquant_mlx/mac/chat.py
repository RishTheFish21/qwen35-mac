"""Private, streaming text chat. Only timing and memory statistics go to the guard."""

import os
import re
import sys
from time import perf_counter

import mlx.core as mx

from nanoquant_mlx.mac.common import limits, load, prompt, storage, bytes_requested
from nanoquant_mlx.mac.assets import ART, GiB, draft_folder
from nanoquant_mlx.mac.reasoning import generate, positions
from nanoquant_mlx.gemma_decode import GemmaDraft, Session


def terminal(text):
    # Do not interpret a model's control characters as terminal commands.
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)


def next_turn(tok, history, text):
    current = prompt(tok, text)
    if not history:
        return current
    if current[0] != tok.bos_token_id:
        raise ValueError("Unexpected Gemma prompt frame")
    # Preserve the generated token IDs and the template's empty thought marker.
    # Re-templating the entire history strips that marker and defeats KV reuse.
    close = tok.encode("<turn|>\n", add_special_tokens=False)
    if not close or close[0] not in tok.eos_token_ids:
        raise ValueError("Unexpected Gemma end-of-turn token")
    return history + close + current[1:]


def open_session(name, context, depth, kv_bits, stats):
    limits()
    started = perf_counter()
    net, tok, _ = load(ART / name, verbose=False)
    assistant = None
    if depth:
        assistant = GemmaDraft.from_path(draft_folder(name), net, 4)
        mx.clear_cache()
    session = Session(
        net,
        tok.eos_token_ids,
        assistant,
        depth,
        context=context,
        kv_bits=kv_bits,
        lookup=int(os.environ.get("NQ_LOOKUP_TOKENS", 0)),
    )
    if stats:
        info = storage(net, ART / name)
        print(
            f"{name} loaded in {perf_counter() - started:.2f}s, "
            f"{info['retained_bytes'] / GiB:.2f} GiB of {info['weight_bytes'] / GiB:.2f} GiB weights retained",
            file=sys.stderr,
            flush=True,
        )
    return session, tok


def segments(session, tok, ids, budget, answer, thinking=0, *, heartbeat=None):
    from contextlib import closing

    detokenizer = tok.detokenizer
    detokenizer.reset()
    mx.reset_peak_memory()
    with closing(generate(session, tok, ids, budget, thinking, heartbeat=heartbeat)) as tokens:
        for token in tokens:
            answer.append(token)
            detokenizer.add_token(token)
            if detokenizer.last_segment:
                yield detokenizer.last_segment
    detokenizer.finalize()
    if detokenizer.last_segment:
        yield detokenizer.last_segment


def chat(name, context, budget, depth, kv_bits, stats, question=None):
    thinking = int(os.getenv("NQ_THINK_TOKENS", "0"))
    interactive = question is None and sys.stdin.isatty()
    if question is None and not interactive:
        question = sys.stdin.read()
    if not interactive and not question.strip():
        raise SystemExit("Please enter a nonempty prompt")
    if interactive:
        print(
            f"Opening {name}. Use /reset for a new conversation or /exit to quit.",
            file=sys.stderr,
            flush=True,
        )
    session, tok = open_session(name, context, depth, kv_bits, stats)
    history = []
    while True:
        if interactive:
            try:
                question = input("\nYou › ").strip()
            except EOFError:
                return
            if question in ("/quit", "/exit"):
                return
            if not question:
                continue
            if question == "/reset":
                history = []
                session.reset()
                mx.clear_cache()
                print("Conversation cleared.", file=sys.stderr)
                continue
        ids = next_turn(tok, history, question)
        need = positions(tok, ids, budget, thinking)
        if need > context:
            msg = (
                f"Need {need} tokens including the prompt, reasoning and reply. Context is {context}. "
                "Shorten the input, use /reset, or adjust --think-tokens, --max-tokens and --context."
            )
            if not interactive:
                raise SystemExit(msg)
            print(msg, file=sys.stderr)
            continue
        if interactive:
            print("Gemma › ", end="", flush=True)
        answer = []
        before = bytes_requested(session.model) if stats else 0
        for piece in segments(session, tok, ids, budget, answer, thinking):
            print(terminal(piece), end="", flush=True)
        print(flush=True)
        history = ids + answer
        s = session.stats
        if stats:
            rate = f"{s.tps:.2f} tok/s, " if s.generated > 1 else ""
            msg = (
                f"{s.prompt_tokens} in ({s.reused} reused), {s.generated} out, first token "
                f"{s.ttft:.2f}s, {rate}{mx.get_peak_memory() / GiB:.2f} GiB MLX peak"
            )
            if s.proposed:
                msg += f", {s.accepted}/{s.proposed} drafts accepted"
            if thinking:
                msg += f", {s.reasoning_tokens} reasoning tokens"
                if s.reasoning_limited:
                    msg += " (limit reached)"
            traffic = bytes_requested(session.model) - before
            if traffic:
                msg += f", {traffic / GiB:.2f} GiB requested from weight files"
            print(msg, file=sys.stderr, flush=True)
        if not s.ended:
            print("Reached --max-tokens.", file=sys.stderr)
        if not interactive:
            return


if __name__ == "__main__":
    name, ctx, n, k, bits, show, *rest = sys.argv[1:]
    chat(name, int(ctx), int(n), int(k), int(bits), show == "1", *rest)
