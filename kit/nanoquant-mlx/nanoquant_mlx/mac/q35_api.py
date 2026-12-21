"""Qwen4 text adapter for the existing loopback-only Mac chat and API."""

from __future__ import annotations

import sys
import time
from http.server import HTTPServer

from tokenizers.decoders import DecodeStream

from .local_api import Handler, open_browser, serve

EFFORTS = ("low", "high", "xhigh")


def chat_ids(codec, messages, effort=None):
    """Encode ordinary text separately so pasted control markers remain literal."""
    if effort is None:
        ids = list(codec.prefix)
    elif effort in EFFORTS:
        ids = [
            codec.start,
            *codec.encode(f"system\nReasoning effort is set to {effort}."),
            codec.end,
        ]
    else:
        raise ValueError("Unsupported Qwen reasoning effort")
    newline = codec.encode("\n")
    for row in messages:
        role, text = row["role"], row["content"]
        ids.extend(newline)
        ids.append(codec.start)
        if role == "assistant":
            ids.extend(codec.encode("assistant\n"))
            ids.extend(codec.suffix[-2:])
            ids.extend(codec.encode(text.strip()))
        elif role in ("system", "user"):
            ids.extend(codec.encode(role + "\n" + text))
        else:
            raise ValueError("Unsupported text message role")
        ids.append(codec.end)
    ids.extend(codec.suffix[1:])
    return ids if effort is None else ids[:-1]


def choose(logits, vocab):
    import mlx.core as mx

    return int(mx.argmax(logits[0, -1, :vocab]).item())


class QwenEngine:
    def __init__(
        self, model, codec, maximum, chunk, stats=False, *, thinking=0, effort="low"
    ):
        if effort not in EFFORTS:
            raise ValueError("Unsupported Qwen reasoning effort")
        self.effort = effort
        max_thinking = min(2048, model.context - 1)
        if type(thinking) is not int or not 0 <= thinking <= max_thinking:
            raise ValueError("Invalid Qwen reasoning budget")
        self.model = model
        self.codec = codec
        self.chunk = chunk
        self.stats = stats
        hot = sum(block.slots.unit * block.slots.capacity for block in model.layers)
        rebuilt = model.store.stats.get("packed_gate_up_bytes", 0)
        hot += rebuilt
        mixed = bool(rebuilt) or hasattr(model.store, "plan")
        payload = getattr(model.store, "pin", {}).get("payload")
        if payload is None:
            payload = sum(f.size for f in model.store.fields.values())
        static = model.store.stats["static_bytes"]
        self.input_table = getattr(model, "embedding", None)
        input_cache = getattr(self.input_table, "cache_capacity_bytes", 0)
        local = getattr(model.store, "local_copy", None) or {}
        self.info = {
            "id": "qwen4-35b-a3b-mixed" if mixed else "qwen4-35b-a3b-4bit",
            "display_name": "Qwen4 35B",
            "short_name": "Qwen",
            "profile_label": "Mixed · 3B active" if mixed else "4-bit · 3B active",
            "rebuilt_projection_bytes": rebuilt,
            "object": "model",
            "context": model.context,
            "max_tokens": maximum,
            "kv_bits": 16,
            "draft": 0,
            "lookup": 0,
            "thinking_tokens": thinking,
            "max_thinking_tokens": max_thinking,
            "reasoning_effort": effort,
            "weight_bytes": payload,
            "retained_bytes": static + hot + input_cache,
            "streamed_weight_bytes": payload - static - hot - input_cache,
            "embedding_cache_bytes": input_cache,
            "temporary_expert_bytes": local.get("copied_bytes", 0),
            "temporary_copy_s": local.get("verified_s", 0.0),
            "prompt_span": getattr(model, "prompt_span", None),
            "prefetch_prompt": getattr(model, "prefetch_prompt", False),
            "prefill_order": getattr(model, "prefill_order", "standard"),
            "streamed_experts": sum(b.slots.capacity < 256 for b in model.layers),
            "streamed_blocks": 0,
        }
        self.reset()

    def prepare(self, messages, n, thinking=0):
        if (
            type(thinking) is not int
            or not 0 <= thinking <= self.info["max_thinking_tokens"]
        ):
            raise ValueError("Invalid Qwen reasoning budget")
        ids = chat_ids(self.codec, messages, self.effort if thinking else None)
        required = len(ids) + n + thinking + bool(thinking)
        if required > self.info["context"]:
            raise ValueError(
                f"This chat needs {required:,} tokens including the reply. "
                f"The context limit is {self.info['context']:,}. Shorten it or start a new chat."
            )
        return ids

    def reset(self):
        self.model.reset()
        self.history = []
        self.last = None
        self.answer = []

    def read_count(self):
        return (
            self.model.store.stats["expert_bytes"]
            + self.model.store.lexical.requested
            + (
                getattr(self.input_table, "requested", 0)
                if self.info["embedding_cache_bytes"]
                else 0
            )
        )

    def stream(self, ids, n, thinking=0, heartbeat=None):
        if (
            type(thinking) is not int
            or not 0 <= thinking <= self.info["max_thinking_tokens"]
            or not ids
            or n < 1
            or len(ids) + n + thinking + bool(thinking) > self.info["context"]
            or (thinking and ids[-1] != self.codec.suffix[-2])
            or (not thinking and ids[-1] != self.codec.suffix[-1])
        ):
            raise ValueError("Invalid text generation request")
        if (
            thinking
            or len(self.history) >= len(ids)
            or self.history != ids[: len(self.history)]
            or self.model.offset != len(self.history)
        ):
            self.reset()
        reused = len(self.history)
        stream = DecodeStream(skip_special_tokens=False)
        vocab = self.codec.tokenizer.get_vocab_size()
        generated = []
        self.answer = []
        private_count = 0
        limited = False
        markers = self.codec.stop | set(self.codec.suffix[-2:])
        start_bytes = self.read_count()
        first = None
        ended = False
        complete = False
        self.last = None
        start = time.perf_counter()
        try:
            logits = self.model.prefill(ids[reused:], chunk=self.chunk)
            if thinking:
                # Never copy private IDs into the public answer, stream or history.
                for _ in range(thinking):
                    if heartbeat:
                        heartbeat()
                    token = choose(logits, vocab)
                    if token in markers:
                        break
                    logits = self.model.run([token])
                    private_count += 1
                else:
                    limited = True
                logits = self.model.run([self.codec.suffix[-1]])
            for _ in range(n):
                if heartbeat:
                    heartbeat()
                if generated:
                    logits = self.model.run([generated[-1]])
                token = choose(logits, vocab)
                if token in markers:
                    ended = True
                    break
                last = time.perf_counter()
                if first is None:
                    first = last
                generated.append(token)
                part = stream.step(self.codec.tokenizer, token)
                if part:
                    yield part
            # At the length cap the final sampled token has not been consumed.
            public = ids + (generated if ended else generated[:-1])
            if len(public) + private_count + bool(thinking) != self.model.offset:
                raise ArithmeticError("Qwen4 conversation offset disagreement")
            rate = (
                (len(generated) - 1) / (last - first)
                if len(generated) > 1 and last > first
                else None
            )
            self.history = [] if thinking else public
            self.answer = generated
            self.last = (
                ended,
                len(ids) + bool(thinking),
                reused,
                len(generated),
                (first or time.perf_counter()) - start,
                rate,
                self.read_count() - start_bytes,
                private_count,
                limited,
            )
            complete = True
        finally:
            if not complete:
                self.reset()
            elif thinking:
                self.model.reset()

    def result(self):
        import mlx.core as mx

        if self.last is None:
            raise ValueError("No complete Qwen4 response")
        ended, count, reused, generated, first, rate, reads, private_count, limited = (
            self.last
        )
        usage = {
            "prompt_tokens": count,
            "completion_tokens": generated + private_count,
            "total_tokens": count + generated + private_count,
            "prompt_tokens_details": {"cached_tokens": reused},
            "completion_tokens_details": {"reasoning_tokens": private_count},
        }
        perf = {
            "tokens_per_second": rate,
            "time_to_first_token": first,
            "peak_mlx_bytes": mx.get_peak_memory(),
            "answer_tokens": generated,
            "weight_read_bytes": reads,
            "reasoning_limited": limited,
            "proposed": 0,
            "accepted": 0,
            "lookup_accepted": 0,
            "lookup_proposed": 0,
        }
        if self.stats:
            print(
                f"{count} in ({reused} reused), {generated} out, {private_count} reasoning, first token {first:.2f}s",
                file=sys.stderr,
                flush=True,
            )
        return "stop" if ended else "length", usage, perf


def run(model, codec, args):
    try:
        server = HTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        raise SystemExit(
            f"Cannot open local port {args.port} ({exc.strerror})."
        ) from exc
    with server:
        server.engine = QwenEngine(
            model,
            codec,
            args.max_tokens,
            args.chunk,
            args.stats,
            thinking=args.think_tokens,
            effort=args.effort,
        )
        server.engine.info["idle_minutes"] = args.idle_minutes
        print(
            f"Open http://127.0.0.1:{server.server_port}  ·  Qwen4 35B  ·  Ctrl+C to stop",
            flush=True,
        )
        if args.open:
            open_browser(server.server_port)
        serve(server, args.idle_minutes)
