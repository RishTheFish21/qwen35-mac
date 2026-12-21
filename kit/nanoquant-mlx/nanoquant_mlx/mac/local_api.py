"""Single-model local web chat. One active generation, no accounts or history files."""

from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

WEB = Path(__file__).with_name("web")
ROUTES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/chat.js": ("chat.js", "text/javascript"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
}
LIMIT = 256 << 10
MODEL_PREFIX = "<|turn>model\n<|channel>thought\n<channel|>"


def validate(data, info):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    fields = {
        "messages",
        "model",
        "stream",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "stream_options",
        "thinking_tokens",
    }
    if data.keys() - fields:
        raise ValueError("Unsupported option. This endpoint supports greedy text chat.")
    if data.get("model", info["id"]) != info["id"]:
        raise ValueError(f"The loaded model is {info['id']}.")
    if data.get("temperature", 0) != 0:
        raise ValueError("Use temperature 0 for greedy decoding.")
    if "max_tokens" in data and "max_completion_tokens" in data:
        raise ValueError("Specify a single output limit.")
    n = data.get("max_tokens", data.get("max_completion_tokens", info["max_tokens"]))
    if type(n) is not int or not 1 <= n <= info["max_tokens"]:
        raise ValueError(f"Choose a reply limit from 1 to {info['max_tokens']} tokens.")
    thinking = data.get("thinking_tokens", info.get("thinking_tokens", 0))
    maximum = info.get("max_thinking_tokens", 0)
    if type(thinking) is not int or not 0 <= thinking <= maximum:
        raise ValueError(f"Choose a reasoning limit from 0 to {maximum} tokens.")
    stream = data.get("stream", False)
    opts = data.get("stream_options", {})
    if (
        type(stream) is not bool
        or not isinstance(opts, dict)
        or opts.keys() - {"include_usage"}
        or type(opts.get("include_usage", False)) is not bool
    ):
        raise ValueError("Invalid streaming options.")
    messages = data.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 127:
        raise ValueError("Provide between one and 127 text messages.")
    expected = "user"
    for i, row in enumerate(messages):
        if (
            not isinstance(row, dict)
            or row.keys() != {"role", "content"}
            or not isinstance(row["content"], str)
            or not row["content"].strip()
        ):
            raise ValueError("Each message needs a role and nonempty text content.")
        # Unpaired JSON surrogate escapes are not valid UTF-8 tokenizer input.
        row["content"].encode("utf-8")
        if not i and row["role"] == "system":
            continue
        if row["role"] != expected:
            raise ValueError("Alternate user and assistant turns after an optional system message.")
        expected = "assistant" if expected == "user" else "user"
    if expected != "assistant":
        raise ValueError("The last message must be a user turn.")
    return messages, n, stream, opts.get("include_usage", False), thinking


def chat_ids(tok, messages):
    """Keep the same empty model thought marker as interactive CLI history."""
    parts = ["<bos>"]
    for row in messages:
        role, content = row["role"], row["content"]
        if role == "assistant":
            parts.extend([MODEL_PREFIX, content])
        else:
            parts.extend([f"<|turn>{role}\n", content.strip()])
        parts.append("<turn|>\n")
    parts.append(MODEL_PREFIX)
    return tok.encode("".join(parts), add_special_tokens=False)


class Engine:
    def __init__(self, model, context, maximum, depth, bits, stats):
        from nanoquant_mlx.mac.chat import open_session
        from nanoquant_mlx.mac.assets import ART
        from nanoquant_mlx.mac.common import storage

        self.session, self.tok = open_session(model, context, depth, bits, stats)
        self.stats = stats
        path = ART / model
        net = self.session.model
        thinking = int(os.getenv("NQ_THINK_TOKENS", "0"))
        self.info = dict(
            id=model,
            object="model",
            context=context,
            max_tokens=maximum,
            kv_bits=bits,
            draft=depth,
            lookup=self.session.lookup,
            thinking_tokens=thinking,
            max_thinking_tokens=min(2048, context - 1),
            **storage(net, path),
        )

    def prepare(self, messages, n, thinking=0):
        from nanoquant_mlx.mac.reasoning import positions

        ids = chat_ids(self.tok, messages)
        needed = positions(self.tok, ids, n, thinking)
        if needed > self.info["context"]:
            raise ValueError(
                f"This chat needs {needed:,} tokens including reasoning and reply. "
                f"The limit is {self.info['context']:,}. Shorten it or start a new chat."
            )
        return ids

    def stream(self, ids, n, thinking=0, heartbeat=None):
        from nanoquant_mlx.mac.chat import segments
        from nanoquant_mlx.mac.common import bytes_requested

        self.initial_reads = bytes_requested(self.session.model)
        return segments(self.session, self.tok, ids, n, [], thinking, heartbeat=heartbeat)

    def reset(self):
        import mlx.core as mx

        self.session.reset()
        self.tok.detokenizer.reset()
        mx.clear_cache()

    def result(self):
        import mlx.core as mx
        from nanoquant_mlx.mac.common import bytes_requested

        s = self.session.stats
        completion = s.generated + s.reasoning_tokens
        usage = dict(
            prompt_tokens=s.prompt_tokens,
            completion_tokens=completion,
            total_tokens=s.prompt_tokens + completion,
            prompt_tokens_details=dict(cached_tokens=s.reused),
            completion_tokens_details=dict(reasoning_tokens=s.reasoning_tokens),
        )
        perf = dict(
            tokens_per_second=s.tps if s.generated > 1 else None,
            time_to_first_token=s.ttft,
            peak_mlx_bytes=mx.get_peak_memory(),
            accepted=s.accepted,
            proposed=s.proposed,
            lookup_accepted=s.lookup_accepted,
            lookup_proposed=s.lookup_proposed,
            answer_tokens=s.generated,
            reasoning_limited=s.reasoning_limited,
            weight_read_bytes=bytes_requested(self.session.model) - self.initial_reads,
        )
        if self.stats:
            rate = f", {s.tps:.2f} tok/s" if s.generated > 1 else ""
            print(
                f"{s.prompt_tokens} in ({s.reused} reused), {s.reasoning_tokens} reasoning, "
                f"{s.generated} out, "
                f"first token {s.ttft:.2f}s{rate}",
                file=sys.stderr,
                flush=True,
            )
        return ("stop" if s.ended else "length"), usage, perf


class Handler(BaseHTTPRequestHandler):
    # Finish each request on this thread before the next generation can start.
    timeout = 3
    server_version = "NanoQuant"
    sys_version = ""

    def log_message(self, *args):
        pass

    def allowed(self):
        authority = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get_all("Host") == [authority]
            and self.headers.get_all("Origin", []) in ([], ["http://" + authority])
            and self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin")
        )

    def start(self, status, mime, size=None):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()

    def reply(self, obj, code=200):
        body = json.dumps(obj, allow_nan=False).encode()
        self.start(code, "application/json", len(body))
        self.wfile.write(body)

    def error(self, message, status=400):
        self.reply({"error": {"message": message}}, status)

    def do_GET(self):
        if not self.allowed():
            return self.error("Use the local URL printed by ./mac.", 403)
        if self.path == "/v1/models":
            return self.reply({"object": "list", "data": [self.server.engine.info]})
        if self.path not in ROUTES:
            return self.error("Unknown route.", 404)
        name, mime = ROUTES[self.path]
        data = (WEB / name).read_bytes()
        self.start(200, mime, len(data))
        self.wfile.write(data)

    def event(self, obj):
        data = (
            json.dumps(obj, separators=(",", ":"), allow_nan=False) if obj is not None else "[DONE]"
        )
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def body(self):
        if (
            "Transfer-Encoding" in self.headers
            or len(self.headers.get_all("Content-Length", [])) != 1
            or self.headers.get_content_type() != "application/json"
        ):
            raise ValueError("Send application/json with a content length.")
        length = int(self.headers["Content-Length"])
        if not 0 < length <= LIMIT:
            raise ValueError("Request size must be between 1 byte and 256 KiB.")
        buf = self.rfile.read(length)
        if len(buf) != length:
            raise ValueError("Incomplete request.")
        return json.loads(buf.decode("utf-8"))

    def do_POST(self):
        if not self.allowed():
            return self.error("Use the local URL printed by ./mac.", 403)
        if self.path not in ("/v1/chat/completions", "/api/reset"):
            return self.error("Unknown route.", 404)
        engine = self.server.engine
        try:
            request = self.body()
            if self.path == "/api/reset":
                if request != {}:
                    raise ValueError("Send an empty object to reset.")
                engine.reset()
                return self.reply({"cleared": True})
            messages, n, stream, include, thinking = validate(request, engine.info)
            ids = engine.prepare(messages, n, thinking)
        except (UnicodeError, RecursionError, json.JSONDecodeError):
            return self.error("Invalid JSON or text.")
        except ValueError as exc:
            return self.error(str(exc))
        meta = dict(
            id="chatcmpl-" + uuid.uuid4().hex,
            model=engine.info["id"],
            created=int(time.time()),
            object="chat.completion.chunk" if stream else "chat.completion",
        )

        def chunk(delta, reason=None):
            self.event(dict(**meta, choices=[dict(index=0, delta=delta, finish_reason=reason)]))

        last_ping = time.monotonic()

        def heartbeat():
            # Detect a browser stop during the private phase without sending
            # any tokens, intermediate text, or internal cache contents.
            nonlocal last_ping
            if time.monotonic() - last_ping >= 0.75:
                self.wfile.write(b": pending\n\n")
                self.wfile.flush()
                last_ping = time.monotonic()

        try:
            pieces = []
            if stream:
                self.start(200, "text/event-stream")
                chunk({"role": "assistant"})
            with closing(engine.stream(ids, n, thinking, heartbeat if stream else None)) as parts:
                for part in parts:
                    if stream:
                        chunk({"content": part})
                    else:
                        pieces.append(part)
            reason, usage, timing = engine.result()
            if stream:
                chunk({}, reason)
                if include:
                    self.event(dict(**meta, choices=[], usage=usage, timings=timing))
                self.event(None)
            else:
                message = dict(role="assistant", content="".join(pieces))
                self.reply(
                    dict(
                        **meta,
                        choices=[dict(index=0, message=message, finish_reason=reason)],
                        usage=usage,
                        timings=timing,
                    )
                )
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            engine.reset()
        except Exception:
            engine.reset()
            error = "Generation failed. The local cache was reset."
            if stream:
                self.event({"error": {"message": error}})
                self.event(None)
            else:
                self.error(error, 500)


def serve(server, minutes):
    """Close a desktop session after a full interval with no requests.

    An active generation always completes before the idle timer starts.
    """
    if not minutes:
        return server.serve_forever()
    server.timeout = minutes * 60
    expired = False

    def stop():
        nonlocal expired
        expired = True

    server.handle_timeout = stop
    while not expired:
        server.handle_request()
    print("Idle timeout reached. Closing the model and releasing memory.", flush=True)


def open_browser(port):
    """Use the exact bound server address. Never open a user-supplied URL."""
    try:
        subprocess.run(["/usr/bin/open", f"http://127.0.0.1:{int(port)}/"], check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        print("Could not start the browser. Use the local URL above.", file=sys.stderr)


def main():
    model, ctx, n, depth, bits, stats, port = sys.argv[1:]
    try:
        server = HTTPServer(("127.0.0.1", int(port)), Handler)
    except OSError as exc:
        raise SystemExit(
            f"Cannot open local port {port} ({exc.strerror}). Try --port with another number."
        )
    with server:
        server.engine = Engine(model, int(ctx), int(n), int(depth), int(bits), stats == "1")
        idle = int(os.environ.get("NQ_IDLE_MINUTES", "0"))
        server.engine.info["idle_minutes"] = idle
        print(f"Open http://127.0.0.1:{port}  ·  {model}  ·  Ctrl+C to stop", flush=True)
        if idle:
            print(f"The server closes after {idle} idle minutes.", flush=True)
        if os.environ.get("NQ_OPEN_LOCAL") == "1":
            open_browser(server.server_port)
        serve(server, idle)


if __name__ == "__main__":
    main()
