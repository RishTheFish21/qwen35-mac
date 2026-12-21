"""Score only freely completed answers. No private token or text is serialized."""

from __future__ import annotations

import codecs
import math
import re
import time
import unicodedata
from collections import Counter, deque
from dataclasses import dataclass
from decimal import Decimal

DEADLINES = (15, 30, 60, 180, 300)
EFFORTS = ("off", "low", "high", "xhigh", "on")
CAPABILITY = 8192


@dataclass(frozen=True)
class Request:
    key: str
    effort: str
    cap: int
    context: int
    prompt_tokens: int
    timeout_s: float
    deadlines: tuple[int, ...] = DEADLINES

    def __post_init__(self):
        if (
            not self.key
            or self.effort not in EFFORTS
            or any(
                type(n) is not int or n <= 0
                for n in (self.prompt_tokens, self.cap, self.context)
            )
            or self.prompt_tokens + self.cap > self.context
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
            or not self.deadlines
            or tuple(sorted(set(self.deadlines))) != self.deadlines
            or any(type(d) is not int or d < 1 for d in self.deadlines)
        ):
            raise ValueError("Invalid request or too little output room")


def parse_answer(text, labels):
    """Accept one unambiguous final response. Never extract I from a sentence."""
    text = unicodedata.normalize("NFKC", text).strip()
    prompt = r"(?:(?:final\s+)?answer\s*(?:is\s+|[:=]\s*))?"
    if labels:
        key = r"([A-J])"
    else:
        key = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    pattern = prompt + rf"(?:\\boxed\{{{key}\}}|\({key}\)|\*\*{key}\*\*|{key})[.!]?"
    found = re.fullmatch(pattern, text, flags=re.IGNORECASE | re.ASCII)
    if not found:
        return None
    raw = next(x for x in found.groups() if x is not None)
    if labels:
        return raw.upper() if raw.upper() in labels else None
    return str(Decimal(raw.replace(",", "")).normalize()) if len(raw) <= 50 else None


def declared_answer(text, labels):
    """Secondary diagnostic only. Require a single explicit, terminal answer line."""
    if not labels:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    if len(lines) == 1:
        return parse_answer(lines[0], labels)
    marked = [
        i
        for i, line in enumerate(lines)
        if re.match(
            r"^(?:(?:final\s+)?answer\s*(?:is\b|[:=])|\\boxed\{)", line, re.IGNORECASE
        )
    ]
    if marked != [len(lines) - 1]:
        return None
    if any(parse_answer(line, labels) is not None for line in lines[:-1]):
        return None
    return parse_answer(lines[-1], labels)


class Completion:
    """Consume one event per sampled token, including natural marker and EOS tokens."""

    def __init__(self, request, *, known_counts=True):
        self.req = request
        self.known_counts = known_counts
        self.private = request.effort != "off"
        self.count = self.hidden = self.visible = self.markers = 0
        self.first_visible = self.first_token = self.closed = None
        self.first_class = None
        self.end = None
        self.reason = None
        self.last_tick = 0.0
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self.parts = []

    def _time(self, t):
        if self.reason is not None or not math.isfinite(t) or t < self.last_tick:
            raise ValueError("Invalid event clock or finished stream")
        self.last_tick = t

    def finish(self, reason, t):
        self._time(t)
        if reason not in {
            "timeout",
            "cancelled",
            "error",
            "truncated",
            "forced",
            "invalid",
            "eos",
            "eos_in_thought",
            "unexpected_marker",
        }:
            raise ValueError("Unknown finish reason")
        if t > self.req.timeout_s and reason not in ("error", "cancelled"):
            reason = "timeout"
        if reason == "eos":
            if self.private:
                reason = "eos_in_thought"
            else:
                try:
                    self.parts.append(self.decoder.decode(b"", final=True))
                except UnicodeDecodeError:
                    reason = "invalid"
        self.reason, self.end = reason, t

    def feed(self, kind, t, piece=b""):
        self._time(t)
        if t > self.req.timeout_s:
            self.finish("timeout", t)
            return
        if kind not in {"token", "close", "eos", "marker", "forced"}:
            raise ValueError("Unknown token event")
        self.count += 1
        if self.first_token is None:
            self.first_token = t
        if kind != "token":
            self.markers += 1
            if kind == "close" and self.private:
                self.closed = t
                self.private = False
            elif kind == "eos":
                self.finish("eos", t)
            elif kind == "forced":
                self.finish("forced", t)
            else:
                self.finish("unexpected_marker", t)
        elif self.private:
            self.hidden += 1
        else:
            self.visible += 1
            try:
                body = self.decoder.decode(
                    piece.encode() if isinstance(piece, str) else piece
                )
            except UnicodeDecodeError:
                self.finish("invalid", t)
                return
            if body:
                self.parts.append(body)
                if body.strip() and self.first_visible is None:
                    self.first_visible = t
                    s = body.lstrip()
                    self.first_class = (
                        "letter"
                        if re.fullmatch(r"[A-J]\b.*", s, re.DOTALL)
                        else "number"
                        if s[0].isdigit()
                        else "other"
                    )
        if self.reason is None and self.known_counts and self.count >= self.req.cap:
            self.finish("truncated", t)

    def score(self, labels, gold, *, grader=None):
        if self.reason is None:
            raise ValueError("Cannot grade an unfinished stream")
        if (
            self.known_counts
            and self.hidden + self.visible + self.markers != self.count
        ):
            raise ValueError("Token accounting failed")
        public = "".join(self.parts) if self.reason == "eos" else ""
        if grader is None:
            answer = parse_answer(public, labels)
            declared = declared_answer(public, labels)
            expected = parse_answer(str(gold), labels)
        else:
            # A custom grader sees the visible text only at a natural stop.
            # Retain only its verdict. Missing or malformed replies stay invalid.
            answer = grader(public) if self.reason == "eos" and public.strip() else None
            if answer is not None and type(answer) is not bool:
                raise ValueError("Expected a strict Boolean verdict or invalid format")
            labels = declared = None
            expected = True
        if expected is None:
            raise ValueError("Invalid grading key")
        correct = answer is not None and answer == expected
        return {
            "key": self.req.key,
            "effort": self.req.effort,
            "prompt_tokens": self.req.prompt_tokens,
            "total_tokens": self.count if self.known_counts else None,
            "reasoning_tokens": self.hidden if self.known_counts else None,
            "visible_tokens": self.visible if self.known_counts else None,
            "marker_tokens": self.markers if self.known_counts else None,
            "first_token_s": self.first_token,
            "natural_close_s": self.closed,
            "first_visible_s": self.first_visible,
            "first_class": self.first_class,
            "finish_s": self.end,
            "reason": "invalid"
            if self.reason == "eos" and answer is None
            else self.reason,
            "answer": answer,
            "diagnostic_declared": declared,
            "diagnostic_declared_correct": declared == expected if labels else None,
            "diagnostic_repeated_line": any(
                n >= 3
                for n in Counter(
                    line.strip() for line in public.splitlines() if line.strip()
                ).values()
            ),
            "correct": correct,
            "cap_correct": correct
            if self.known_counts
            and self.reason != "timeout"
            and self.req.cap >= CAPABILITY
            else None,
            "deadline_correct": {
                str(d): (correct and self.end <= d)
                if (self.req.timeout_s >= d or self.reason == "eos" and self.end <= d)
                else None
                for d in self.req.deadlines
            },
        }


class Periods:
    """Bounded streaming exact-cycle diagnostic. Only aggregate lengths leave the worker."""

    def __init__(self, width=128):
        if type(width) is not int or not 1 <= width <= 512:
            raise ValueError("Invalid repetition window")
        self.recent = deque(maxlen=width)
        self.streak = [0] * width
        self.longest = self.period = self.count = self.repeated = 0

    def add(self, token):
        self.count += 1
        recurring = False
        for j, other in enumerate(reversed(self.recent)):
            length = j + 1
            self.streak[j] = self.streak[j] + 1 if token == other else 0
            matched = self.streak[j]
            if matched >= 8:
                recurring = True
            if matched >= 3 * length and matched + length > self.longest:
                self.longest = matched + length
                self.period = length
        self.repeated += int(recurring)
        self.recent.append(token)

    def summary(self):
        return {
            "longest_cycle_tokens": self.longest,
            "period": self.period,
            "local_repeated_8gram_fraction": self.repeated / max(1, self.count - 7),
        }


def run_mlx(
    model,
    codec,
    ids,
    request,
    *,
    labels,
    gold,
    chunk=96,
    clock=time.perf_counter,
    cancelled=lambda: False,
    progress=None,
    grader=None,
):
    """Greedy, no prefix reuse. Start timing before prefill, count every sampled token."""
    from nanoquant_mlx.mac.guard import disk_io
    from nanoquant_mlx.mac.q35_api import choose
    from tokenizers.decoders import DecodeStream

    if (
        len(ids) != request.prompt_tokens
        or model.context != request.context
        or request.effort == "on"
        or ids[-1] != codec.suffix[-1 if request.effort == "off" else -2]
    ):
        raise ValueError("Wrong Qwen template, effort or context")
    out = Completion(request)
    repetition = Periods()
    stream = DecodeStream(skip_special_tokens=False)
    vocab = codec.tokenizer.get_vocab_size()
    model.reset()

    def reads():
        return model.store.stats["expert_bytes"] + model.store.lexical.requested

    before = reads()
    physical_before = disk_io()[0]
    initial_fetch = sum(block.read_seconds for block in model.layers)
    start = clock()
    prefill = None
    next_update = 0
    try:
        logits = model.prefill(ids, chunk=chunk)
        prompt_reads = reads() - before
        os_prompt = disk_io()[0] - physical_before
        prefill_fetch = (
            sum(block.read_seconds for block in model.layers) - initial_fetch
        )
        while out.reason is None:
            if cancelled():
                out.finish("cancelled", clock() - start)
                break
            if clock() - start > request.timeout_s:
                out.finish("timeout", clock() - start)
                break
            token = choose(logits, vocab)
            if prefill is None:
                prefill = clock() - start
            if token in codec.stop:
                kind = "eos"
            elif token == codec.suffix[-1]:
                kind = "close"
            elif token in (codec.start, codec.suffix[-2]):
                kind = "marker"
            else:
                kind = "token"
            # Only decode visible tokens. Never decode or persist the hidden prefix.
            if kind == "token" and out.private:
                repetition.add(token)
            piece = (
                (stream.step(codec.tokenizer, token) or "")
                if kind == "token" and not out.private
                else ""
            )
            out.feed(kind, clock() - start, piece)
            if (
                progress is not None
                and out.reason is None
                and out.last_tick >= next_update
            ):
                progress(
                    {
                        "key": request.key,
                        "tokens": out.count,
                        "cap": request.cap,
                        "elapsed_s": round(out.last_tick, 3),
                        "logical_reads": reads() - before,
                    }
                )
                next_update = out.last_tick + 10
            if out.reason is None:
                logits = model.run([token])
        return dict(
            out.score(labels, gold, grader=grader),
            reasoning_repetition=repetition.summary(),
            prefill_to_sample_s=prefill,
            logical_prompt_reads=prompt_reads,
            os_prompt_reads=os_prompt,
            os_read_bytes=disk_io()[0] - physical_before,
            prefill_fetch_s=prefill_fetch,
            decode_fetch_s=sum(block.read_seconds for block in model.layers)
            - initial_fetch
            - prefill_fetch,
            logical_reads=reads() - before,
        )
    finally:
        model.reset()
