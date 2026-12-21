"""Ask independent questions about one local text file with Qwen4 on Apple silicon."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shlex
import stat
import sys
import time
from pathlib import Path

import q35_branch as branch
from nanoquant_mlx import active_budget as budget
from nanoquant_mlx import qwen4_chat as chat
from nanoquant_mlx.mac.guard import pressure, sysctl, vm
from nanoquant_mlx.mac.q35_api import QwenEngine

MAX_FILE = 1 << 20
THINK = 2048
ANSWER = 2048
EXTRA = branch.STATE_LIMIT + 64 * budget.MIB
IDLE_S = 1200


def safe(text):
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", "", text)


def document(name):
    raw = name.strip()
    if not raw:
        raise ValueError("Choose a local plain text file.")
    path = Path(raw).expanduser()
    if not path.exists():
        try:
            parts = shlex.split(raw)
        except ValueError:
            parts = []
        if len(parts) == 1:
            path = Path(parts[0]).expanduser()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_FILE:
                raise ValueError("Use a regular text file up to 1 MiB.")
            with os.fdopen(fd, "rb", closefd=False) as f:
                data = f.read(MAX_FILE + 1)
            if (
                len(data) != info.st_size
                or os.fstat(fd).st_mtime_ns != info.st_mtime_ns
            ):
                raise ValueError("The document changed. Reopen it.")
            text = data.decode("utf-8-sig")
        finally:
            os.close(fd)
    except (OSError, UnicodeError) as exc:
        raise ValueError(
            "Could not open the file. Use a local UTF-8 text file."
        ) from exc
    if "\x00" in text or not text.strip():
        raise ValueError("The document must contain plain text.")
    return text


class DocumentView:
    """The private generation state stays in the engine and is discarded every turn."""

    def __init__(self, net):
        self.net = net
        self.saved = None
        self.clear()

    def __getattr__(self, k):
        return getattr(self.net, k)

    def clear(self):
        if self.saved is not None:
            self.saved.close()
        self.saved = None
        self.scope = object()
        self.common = ()
        self.reused = 0
        self.net.reset()

    def open(self, document_ids):
        self.clear()
        if branch.pipeline.MINIMUM <= len(document_ids) <= branch.MAX_LENGTH:
            self.common = tuple(document_ids[: branch.boundary(len(document_ids))])

    def prefill(self, ids, *, chunk):
        self.reused = 0
        cut = len(self.common)
        if (
            not cut
            or not cut < len(ids) <= branch.MAX_LENGTH
            or chunk != branch.CHUNK
            or len(ids) < branch.pipeline.MINIMUM
            or tuple(ids[:cut]) != self.common
        ):
            if self.saved:
                self.saved.close()
                self.saved = None
            return self.net.prefill(ids, chunk=chunk)
        try:
            if self.saved is None:
                self.saved = branch.Checkpoint(self.net, self.scope, "low")
                return self.saved.capture(
                    self.net, self.scope, "low", ids, chunk=chunk, cut=cut
                )
            output = self.saved.branch(self.net, self.scope, "low", ids, chunk=chunk)
            self.reused = cut
            return output
        except BaseException:
            self.clear()
            raise


class Reader:
    def __init__(self, net, codec):
        self.view = DocumentView(net)
        self.engine = QwenEngine(
            self.view, codec, ANSWER, branch.CHUNK, thinking=THINK, effort="low"
        )
        self.text = None

    def close(self):
        self.engine.reset()
        self.view.clear()
        self.text = None

    def prompt(self, text):
        return self.engine.prepare([{"role": "user", "content": text}], ANSWER, THINK)

    def open(self, text):
        self.close()
        ids = self.prompt(text)
        self.view.open(ids)
        self.text = text
        return len(ids)

    def ask(self, question, emit):
        if self.text is None or not question.strip():
            raise ValueError("Open a document and enter a question.")
        ids = self.prompt(self.text + "\n" + question)
        start = time.perf_counter()
        try:
            for value in self.engine.stream(ids, ANSWER, THINK):
                emit(safe(value))
            elapsed = time.perf_counter() - start
            status, _, info = self.engine.result()
            return {
                "ended": status == "stop",
                "tokens": len(ids),
                "reused": self.view.reused,
                "saved": self.view.saved.nbytes if self.view.saved else 0,
                "visible_tokens": info["answer_tokens"],
                "limited": info["reasoning_limited"],
                "seconds": elapsed,
            }
        except BaseException:
            self.close()
            raise
        finally:
            self.engine.reset()


def line(prompt):
    print(prompt, end="", flush=True)
    if sys.stdin.isatty() and not select.select([sys.stdin], [], [], IDLE_S)[0]:
        print("\nClosing after 20 idle minutes.")
        raise EOFError
    return input()


def interactive(reader):
    print(
        "Each question uses only this document. /open switches file, /reset clears memory, /quit exits."
    )
    while True:
        if reader.text is None:
            path = line("Drop a UTF-8 text file here and press Return > ")
            if path.strip() == "/quit":
                return
            try:
                n = reader.open(document(path))
            except (ValueError, OSError) as exc:
                print(safe(str(exc)))
                continue
            print(f"Loaded {n:,} tokens including chat markers.")
            if not reader.view.common:
                print(
                    "Document outside the 1,920–8,192 token reuse range. Each answer will read it in full."
                )
        q = line("Question > ").strip()
        if q == "/quit":
            return
        if q in ("/open", "/reset"):
            reader.close()
            print("Document and saved state cleared.")
            continue
        if not q:
            continue
        try:
            r = reader.ask(q, lambda t: print(t, end="", flush=True))
        except ValueError as exc:
            print(safe(str(exc)))
            continue
        print(f"\n{r['seconds']:.1f} seconds · {r['reused']:,} input tokens reused")
        if not r["ended"]:
            print("Answer limit reached.")
        if r["limited"]:
            print("Thinking limit reached before the visible answer.")


def check(reader, n):
    import q35_reader_fixture as items
    from nanoquant_mlx.mac.q35_api import chat_ids

    def render(text):
        return chat_ids(reader.engine.codec, [{"role": "user", "content": text}], "low")

    cases = items.questions(items.ledger(0 if n == 4096 else 1, render))
    texts = [t["prompt"].rsplit("\n", 1) for t in cases]
    if len({s for s, _ in texts}) != 1:
        raise ValueError("Different synthetic document")
    reader.open(texts[0][0])
    cut = len(reader.view.common)
    results = []
    for i, ((_, q), task) in enumerate(zip(texts, cases, strict=True)):
        pieces = []
        row = reader.ask(q, pieces.append)
        row["correct"] = items.grade(task, "".join(pieces)) is True
        if (
            not cut
            or row["tokens"] != n
            or not row["correct"]
            or row["reused"] != (cut if i else 0)
            or not row["ended"]
            or row["limited"]
            or reader.view.net.offset
            or reader.engine.answer
        ):
            raise ArithmeticError("Reader self-test did not match expected outcome")
        results.append(row)
    reader.close()
    if reader.text or reader.view.saved or reader.view.common:
        raise ArithmeticError("Failed to clear reader")
    print(json.dumps({"self_test": n, "visits": results, "cleared": True}), flush=True)


def plan(folder, *, worker=False):
    argv = [
        "--folder",
        str(folder),
        "--stream-embedding",
        "--temporary-local",
        "--prefetch-prompt",
        "--slots",
        "8",
        "--context",
        "16384",
        "--max-tokens",
        str(ANSWER),
        "--think-tokens",
        str(THINK),
        "--effort",
        "low",
    ]
    args = chat.options(argv)
    if not chat.bundled(args):
        raise ValueError("Connect the SSD and select a verified v2 text bundle.")
    cap = (
        min(budget.GUARD, int(os.environ.get("NQ_LIMIT_BYTES", "0")))
        if worker
        else budget.GUARD
    )
    model, params = chat.describe(args, ceiling=cap, launching=not worker)
    estimate = model["estimated_peak"] + EXTRA
    m = vm()
    checked = budget.study_budget(
        estimate_bytes=estimate,
        headroom=m["free"] + m["files"],
        ram=sysctl("hw.memsize", "=Q"),
        pressure=pressure(),
        current_ceiling=cap,
    )
    if worker and (
        checked["limit"] != cap
        or model["model_sha256"] != os.getenv("NQ_BUNDLE_SHA256")
    ):
        raise ValueError("Changed model or memory limit in the reader")
    return args, model, params, checked


def launch(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--self-test", type=int, choices=(4096, 8192))
    a = p.parse_args(argv)
    args, model, params, limits = plan(a.folder, worker=a.worker)
    if a.plan:
        print(
            json.dumps(
                {
                    "sha256": model["model_sha256"],
                    "memory": limits,
                    "expert_scratch": model["temporary_expert_bytes"],
                    "document_state_cap": branch.STATE_LIMIT,
                },
                indent=2,
            )
        )
        return
    if a.worker:
        from nanoquant_mlx.mac.common import limits as set_limits

        set_limits()
        with chat.store_type(args)(args.folder, workers=args.workers) as store:
            codec = chat.Codec(args.folder)
            net = chat.instantiate(store, args, model, params)
            session = Reader(net, codec)
            try:
                if a.self_test:
                    check(session, a.self_test)
                else:
                    interactive(session)
            except EOFError:
                if a.self_test:
                    raise
            finally:
                session.close()
        return

    if not a.self_test:
        print("Qwen4 35B · Local document reader")
        print("Loading on this Mac. Keep the SSD connected. No web server is started.")
        print(
            f"Using {model['temporary_expert_bytes'] / budget.GIB:.2f} GiB of temporary internal storage."
        )
        print(
            "The first answer can take a minute. Press Control-C to stop.", flush=True
        )
    command = [
        sys.executable,
        "-B",
        "-m",
        "nanoquant_mlx.mac.guard",
        "--name",
        f"q35-reader-{os.getpid()}",
        "--study",
        "--require-ac",
        "--min-headroom",
        str(limits["min_headroom"]),
        "--swap-mib",
        "192",
        "--gib",
        str(limits["limit"] / budget.GIB),
        "--quiet",
    ]
    if a.self_test:
        command.extend(["--timeout-s", "900"])
    command.extend(
        [str(Path(__file__).resolve()), "--worker", "--folder", str(args.folder)]
    )
    if a.self_test:
        command.extend(["--self-test", str(a.self_test)])
    env = dict(os.environ, NQ_BUNDLE_SHA256=model["model_sha256"])
    # Keep a single foreground controller so an interrupt reaches the guard.
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    try:
        launch()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(safe(str(exc))) from exc
