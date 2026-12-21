# SPDX-License-Identifier: Apache-2.0
"""Use a running Qwen 35B server from the terminal or from Python. Standard library only."""

from __future__ import annotations

import argparse
import http.client
import json
import sys
from contextlib import contextmanager

PORT = 8765
LIMIT = 256 * 1024


def _json(line):
    data = json.loads(line)
    if "error" in data:
        raise ValueError(data["error"]["message"])
    return data


@contextmanager
def _reply(messages, *, port=PORT, max_tokens=None, thinking_tokens=0, stream=False):
    """Contact loopback directly. No proxy, redirect, credential or remote fallback."""
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Use the local server's port between 1024 and 65535.")
    request = {"messages": messages, "stream": stream, "temperature": 0}
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    if thinking_tokens is not None:
        request["thinking_tokens"] = thinking_tokens
    body = json.dumps(request, ensure_ascii=False, allow_nan=False).encode()
    if len(body) > LIMIT:
        raise ValueError(
            "Shorten the input. The complete JSON request must fit in 256 KiB."
        )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        # A loopback connection should be immediate. Generation can take minutes.
        try:
            conn.connect()
        except TimeoutError as exc:
            raise ConnectionRefusedError("Local server unavailable.") from exc
        conn.sock.settimeout(1800)
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            if response.status != 200:
                if response.headers.get_content_type() == "application/json":
                    _json(response.read(8192))
                raise ValueError(
                    f"Local API returned HTTP {response.status}. Check the port."
                )
            expected = "text/event-stream" if stream else "application/json"
            if response.headers.get_content_type() != expected:
                raise ValueError(
                    "Unexpected reply from the local service. Check the port."
                )
            yield response
    finally:
        conn.close()


def chat(messages, *, port=PORT, max_tokens=None, thinking_tokens=0):
    """Return one complete Chat Completions response, including usage and finish reason."""
    with _reply(
        messages, port=port, max_tokens=max_tokens, thinking_tokens=thinking_tokens
    ) as r:
        return _json(r.read())


def stream_text(messages, *, port=PORT, max_tokens=None, thinking_tokens=0):
    """Yield visible text only. A broken stream raises instead of reporting success."""
    with _reply(
        messages,
        port=port,
        max_tokens=max_tokens,
        thinking_tokens=thinking_tokens,
        stream=True,
    ) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            for choice in _json(data)["choices"]:
                content = choice["delta"].get("content")
                if content:
                    yield content
        raise ValueError("The local server closed before the response finished.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="./qwen-mac ask")
    p.add_argument(
        "prompt", nargs="?", help="One question. Omit to read UTF-8 text from stdin."
    )
    p.add_argument(
        "--port", type=int, default=PORT, help=f"Local server port (default {PORT})."
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        help="Visible reply limit. Defaults to the server maximum.",
    )
    p.add_argument(
        "--thinking-tokens",
        type=int,
        default=0,
        help="Reasoning budget (default 0 for direct answers).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print the complete JSON response instead of streaming text.",
    )
    args = p.parse_args(argv)
    if args.prompt is None and sys.stdin.isatty():
        p.error("Supply a question or pipe text into this command.")
    try:
        text = (
            args.prompt
            if args.prompt is not None
            else sys.stdin.buffer.read(LIMIT + 1).decode("utf-8")
        )
        if not text.strip():
            p.error("Supply a nonempty question.")
        messages = [{"role": "user", "content": text}]
        opts = {
            "port": args.port,
            "max_tokens": args.max_tokens,
            "thinking_tokens": args.thinking_tokens,
        }
        if args.json:
            print(
                json.dumps(chat(messages, **opts), ensure_ascii=False, allow_nan=False)
            )
        else:
            for part in stream_text(messages, **opts):
                print(part, end="", flush=True)
            print()
    except ConnectionRefusedError:
        p.exit(
            1,
            f'No local server on port {args.port}. Start ./qwen-mac serve "$BASE" --port {args.port} and wait for the URL.\n',
        )
    except (
        http.client.HTTPException,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        p.exit(1, f"Local request failed. {exc}\n")


if __name__ == "__main__":
    main()
