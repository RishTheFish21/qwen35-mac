# SPDX-License-Identifier: Apache-2.0
"""Lifetime bridge between the Mac window and the existing guarded chat command."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


def busy():
    root = Path(tempfile.gettempdir()) / f"nanoquant-{os.getuid()}"
    lock = root / "nanoquant.lock"
    if not lock.exists():
        return False
    if root.is_symlink() or root.stat().st_uid != os.getuid() or lock.is_symlink():
        raise OSError("Untrusted lock location")
    # An advisory check only. The actual guard must acquire this lock again.
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


LOW_MEMORY = b"Warning. Low available memory. "


def problem(log):
    # A startup advisory is not the reason a later operation failed.
    s = "\n".join(
        line for line in log.splitlines() if not line.startswith(LOW_MEMORY.decode())
    ).lower()
    for code, options in (
        ("busy", ("another nanoquant", "another model")),
        ("power", ("ac power", "low battery", "connect power")),
        ("memory", ("pressure", "memory", "footprint", "swap", "headroom")),
        (
            "drive",
            ("insufficient disk", "disk reserve", "temporary disk", "storage space"),
        ),
        (
            "model",
            ("modellab", "model folder", "model directory", "bundle", "no such file",
             "model file", "unrecognized model", "directory of the finished model"),
        ),
        ("port", ("cannot open local port", "address already in use")),
        ("setup", ("no module named", "complete the setup", "virtual environment")),
    ):
        if any(value in s for value in options):
            return code
    return "failed"


def command(config):
    launcher = Path(config["launcher"])
    if (
        not launcher.is_absolute()
        or launcher.is_symlink()
        or not launcher.is_file()
        or not os.access(launcher, os.X_OK)
        or hashlib.sha256(launcher.read_bytes()).hexdigest() != config["sha256"]
    ):
        raise ValueError("Launcher unavailable")
    base = config["base"]
    if base is not None:
        if launcher.name != "qwen-mac" or not Path(base).is_absolute():
            raise ValueError("Wrong chat command")
        return [str(launcher), "chat", base, "--workspace", "small", "--no-open"]
    if launcher.name != "Qwen 35B C6 Chat.command":
        raise ValueError("Unknown development command")
    return [str(launcher), "--no-open"]


def model_command(config, selection):
    default = command(config)
    if selection is None:
        if config["base"] and not (Path(config["base"]) / "c6/packed.json").is_file():
            return None
        return default
    # A picked location supplies data only. Always run the installed session.
    folder = Path(selection)
    if not folder.is_absolute() or folder.is_symlink() or not folder.is_dir():
        return None
    if not (folder / "packed.json").is_file():
        folder = folder / "c6"
    manifest = folder / "packed.json"
    if folder.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        return None
    runtime = Path(config["launcher"]).parent
    if config["base"] is None:
        runtime = runtime / "release/qwen35-mac"
    return [
        config["python"], "-IB", str(runtime / "session.py"), "--folder",
        str(folder), "--workspace", "small", "--no-open",
    ]


def end_session(proc):
    # Only this process group belongs to the window. The normal guard owns
    # the worker in a separate session and performs its own teardown.
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=8)
    except ProcessLookupError:
        proc.wait()


def supervise(argv, control, send):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ready = f"Open http://127.0.0.1:{port}  ·  Qwen4 35B  ·  Ctrl+C to stop".encode()
    env = dict(
        os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        QWEN_DESKTOP_CHAT="1",
    )
    for k in (
        "PYTHONPATH",
        "PYTHONHOME",
        "NQ_RUN_DIR",
        "NQ_LIMIT_BYTES",
        "NQ_BUNDLE_SHA256",
    ):
        env.pop(k, None)
    with (
        subprocess.Popen(
            [*argv, "--port", str(port)],
            cwd=Path(argv[0]).parent,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        ) as proc,
        selectors.DefaultSelector() as selector,
    ):
        announced = False
        warned = False
        tail = b""
        try:
            selector.register(control, selectors.EVENT_READ)
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                for key, _ in selector.select():
                    # The window closes its write end on quit. EOF also covers
                    # an unexpected app crash. Never use a global process kill.
                    if key.fileobj is control:
                        return "closed"
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        code = proc.wait(timeout=10)
                        if code == 0 and announced:
                            return "idle"
                        return problem(tail.decode("utf-8", errors="replace"))
                    tail = (tail + chunk)[-8192:]
                    if (
                        not warned
                        and not announced
                        and any(
                            line.startswith(LOW_MEMORY) for line in tail.splitlines()
                        )
                    ):
                        warned = True
                        send("caution")
                    if not announced and ready in tail.splitlines():
                        announced = True
                        send(f"ready {port}")
        finally:
            end_session(proc)


def say(message):
    print(message, flush=True)


def main():
    os.umask(0o077)
    cfg = json.loads(Path(__file__).with_name("Host.json").read_bytes())
    argv = model_command(cfg, sys.argv[1] if len(sys.argv) == 2 else None)
    if argv is None:
        return "model"
    if busy():
        return "busy"
    return supervise(argv, sys.stdin.buffer, say)


if __name__ == "__main__":
    try:
        result = main()
    except (KeyError, ValueError, OSError, subprocess.SubprocessError):
        result = "setup"
    if result != "closed":
        say(result)
