"""Portable subset of the measured service audit."""
from __future__ import annotations
import json
import os
import selectors
import socket
import subprocess
from http.client import HTTPConnection
from time import monotonic
from types import SimpleNamespace
from nanoquant_mlx.mac import guard
from nanoquant_mlx.mac.local_api import ROUTES, WEB
from q35_protocol import digest
from q35_trials import read

def plan(command):
    return json.loads(subprocess.check_output([*command, "--plan", "--json"],timeout=90))


def request(port, endpoint, payload):
    connection = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        if payload is None:
            connection.request("GET", endpoint)
        else:
            connection.request(
                "POST",
                endpoint,
                json.dumps(payload),
                {"Content-Type": "application/json"},
            )
        reply = connection.getresponse()
        body = reply.read().decode()
        if reply.status != 200:
            raise ValueError((reply.status, body[:256]))
        if reply.headers.get_content_type() == "text/event-stream":
            lines = [x[6:] for x in body.splitlines() if x.startswith("data: ")]
            if lines[-1] != "[DONE]":
                raise ValueError("Stream did not terminate")
            rows = [json.loads(s) for s in lines[:-1]]
            content = "".join(
                choice["delta"].get("content", "")
                for row in rows
                for choice in row["choices"]
            )
            return {
                "usage": rows[-1]["usage"],
                "content": content,
                "timings": rows[-1]["timings"],
            }
        return json.loads(body)
    finally:
        connection.close()

def ready(pipe, port, timeout=150):
    end = monotonic() + timeout
    match = f"Open http://127.0.0.1:{port} ".encode()
    response = b""
    with selectors.DefaultSelector() as selector:
        selector.register(pipe, selectors.EVENT_READ)
        while monotonic() < end:
            if not selector.select(max(end - monotonic(), 0)):
                break
            data = os.read(pipe.fileno(), 4096)
            if not data:
                raise RuntimeError(
                    "Launcher stopped: " + response.decode(errors="replace")[-320:]
                )
            response = (response + data)[-8192:]
            if match in response:
                return
    raise TimeoutError("Local Qwen server did not announce readiness")

def web_files(port):
    checks = {}
    for route, (name, _) in ROUTES.items():
        conn = HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            conn.request("GET", route)
            response = conn.getresponse()
            data = response.read()
            if response.status != 200 or data != (WEB / name).read_bytes():
                raise ValueError("Unexpected web client asset")
            checks[route] = digest(WEB / name)
        finally:
            conn.close()
    return checks

app=SimpleNamespace(request=request,ready=ready,web_files=web_files)
package=SimpleNamespace(COMMANDS=('qwen35-chat', 'Qwen-35B-Chat.command'))


def conversation(port, model, thinking):
    """Direct turns can reuse visible text. Thinking turns must start clean."""
    msgs = []
    reused = []
    counts = []
    correct = []
    times = []
    for i, (prompt, gold) in enumerate(
        (
            ("What is 17 times 24? Answer with just the number.", "408"),
            ("Add one to your answer. Just the number.", "409"),
        )
    ):
        msgs.append({"role": "user", "content": prompt})
        args = {
            "model": model,
            "messages": msgs,
            "thinking_tokens": thinking,
            "max_tokens": 12,
        }
        if i:
            args.update(stream=True, stream_options={"include_usage": True})
        r = app.request(port, "/v1/chat/completions", args)
        text = r["content"] if i else r["choices"][0]["message"]["content"]
        if not text.strip() or "<think>" in text or "</think>" in text:
            raise ValueError("Missing or non-public response")
        usage = r["usage"]
        cache = usage["prompt_tokens_details"]["cached_tokens"]
        n = usage["completion_tokens_details"]["reasoning_tokens"]
        if (
            type(cache) is not int
            or cache < 0
            or (cache > 0) != (i == 1 and thinking == 0)
            or type(n) is not int
            or not 0 <= n <= thinking
        ):
            raise ValueError("Unexpected prefix reuse or thinking count")
        reused.append(cache)
        counts.append(n)
        correct.append(text.strip() == gold)
        times.append(r["timings"]["time_to_first_token"])
        msgs.append({"role": "assistant", "content": text})
    if app.request(port, "/api/reset", {}) != {"cleared": True}:
        raise ValueError("Conversation reset failed")
    return {
        "reused": reused,
        "reasoning_tokens": counts,
        "correct": correct,
        "first_s": times,
    }

def session(kit, folder, workspace, storage):
    if not guard.on_ac():
        raise ValueError("Need AC power")
    folder = folder.resolve(strict=True)
    cmd = [
        str(kit / package.COMMANDS[1]),
        "--folder",
        str(folder),
        "--workspace",
        workspace,
        "--storage",
        storage,
    ]
    row = plan(cmd)["selected"]
    if row is None or row["workspace"] != workspace or row["storage"] != storage:
        raise ValueError("Requested launch unavailable")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    start = monotonic()
    with subprocess.Popen(
        [*cmd, "--no-open", "--port", str(port), "--idle-minutes", "1"],
        cwd=kit.parent,
        env={k: v for k, v in os.environ.items() if k != "NANOQUANT_MODELS"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as proc:
        try:
            app.ready(proc.stdout, port, timeout=240)
            load = monotonic() - start
            info = app.request(port, "/v1/models", None)["data"][0]
            if (
                info["idle_minutes"] != 1
                or info["context"] != 16384
                or info["max_tokens"] != 2048
                or info["thinking_tokens"] != row["thinking"]
                or info["reasoning_effort"] != "low"
                or info["prefetch_prompt"] is not (workspace == "standard")
                or info["prompt_span"] != (8192 if workspace == "standard" else 2048)
                or info["weight_bytes"] != row["payload"]
                or info["temporary_expert_bytes"] != row["temporary"]
                or info["prefill_order"] != "sorted-fp16"
                or not info["embedding_cache_bytes"]
            ):
                raise ValueError("Portable launch drift")
            assets = app.web_files(port)
            active = conversation(port, info["id"], row["thinking"])
            direct = conversation(port, info["id"], 0)
            idle = monotonic()
        finally:
            proc.wait(timeout=1500)
    stopped = monotonic() - idle
    gpath = kit / "artifacts/phase1/qwen4/runs" / f"q35-{proc.pid}-guard.json"
    g = read(gpath)
    if (
        proc.returncode
        or not 58 <= stopped <= 105
        or g["exit"]
        or g["stop_reason"]
        or not guard.on_ac()
        or g["max_pressure"] != 1
        or g["peak_swap_growth"]
        or g["limit"] != row["limit"]
        or not 0 < max(g["peak_resident"], g["peak_footprint"]) <= row["limit"]
    ):
        raise ValueError("Unhealthy guard or shutdown")
    return {
        "profile": row["profile"],
        "model": row["model"],
        "workspace": workspace,
        "storage": storage,
        "startup_s": load,
        "idle_s": stopped,
        "correct": all(active["correct"] + direct["correct"]),
        "reset": True,
        "cached_tokens": direct["reused"][1],
        "reasoning": active,
        "direct": direct,
        "assets": assets,
        "footprint": g["peak_footprint"],
        "resident": g["peak_resident"],
        "guard": digest(gpath),
        "pressure": g["max_pressure"],
        "swap_growth": g["peak_swap_growth"],
        "scope": "The same two-turn arithmetic conversation with and without reasoning, including streaming, separate resets and idle exit. Reasoning resets state between requests. No browser or folder picker opened.",
    }
