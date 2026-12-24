# Generated from kit guard.py for the Mac app.
"""Watch a single local experiment from a separate, lightweight macOS process."""

import argparse
import ctypes
import fcntl
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GIB = 1 << 30
LIBC = ctypes.CDLL(None, use_errno=True)


def sysctl(name, fmt):
    buf = ctypes.create_string_buffer(128)
    size = ctypes.c_size_t(len(buf))
    if LIBC.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), name)
    return struct.unpack_from(fmt, buf)[0]


def pressure():
    return sysctl("kern.memorystatus_vm_pressure_level", "=i")


def swap():
    return sysctl("vm.swapusage", "=16xQ")


def memory(pid):
    # Darwin rusage_info_v0: UUID, user/system time, wakes, pageins,
    # wired size, resident size, physical footprint. Reserve the full struct.
    buf = ctypes.create_string_buffer(512)
    if LIBC.proc_pid_rusage(pid, 0, buf):
        if ctypes.get_errno() == 3:
            return 0, 0
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return struct.unpack_from("=64xQQ", buf)


def footprint(pid):
    return memory(pid)[1]


def members(pgid):
    """Darwin libproc, PROC_PGRP_ONLY. Only the guarded private session is counted."""
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError("Invalid worker process group")
    buf = (ctypes.c_int * 2048)()
    n = LIBC.proc_listpids(2, pgid, buf, ctypes.sizeof(buf))
    if n < 0 or n >= ctypes.sizeof(buf) or n % ctypes.sizeof(ctypes.c_int):
        raise OSError("Could not enumerate the full worker group")
    return {p for p in buf[: n // ctypes.sizeof(ctypes.c_int)] if p > 1}


def disk_io(pid=None):
    """Darwin rusage_info_v2 byte counters. Neither means on-media USB traffic."""
    buf = ctypes.create_string_buffer(512)
    if LIBC.proc_pid_rusage(os.getpid() if pid is None else pid, 2, buf):
        if ctypes.get_errno() == 3:
            return 0, 0
        raise OSError(ctypes.get_errno(), "proc_pid_rusage version 2")
    return struct.unpack_from("=144xQQ", buf)


def group_memory(pgid, counters=None):
    """Conservatively add resident and footprint totals separately, including helpers."""
    pids = members(pgid) | {pgid}
    if counters is not None:
        for pid in pids:
            before = counters.get(pid, (0, 0))
            counters[pid] = tuple(
                max(x, y) for x, y in zip(before, disk_io(pid), strict=True)
            )
    samples = [memory(pid) for pid in pids]
    return sum(r for r, _ in samples), sum(f for _, f in samples), len(pids)


def stop_helpers(pgid):
    """Reap workers remaining in our session even if their parent already exited."""
    if not members(pgid):
        return False
    try:
        os.killpg(pgid, signal.SIGTERM)
        for _ in range(20):
            if not members(pgid):
                return True
            time.sleep(0.05)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return True


def battery_low():
    report = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    percent = re.search(r"(\d+)%", report)
    return bool(percent and int(percent[1]) <= 20 and "discharging" in report)


def on_ac():
    return "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True)


def vm():
    """Sample global counters separately, including clean mapped pages."""
    report = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+) bytes", report)[1])
    rows = dict(re.findall(r"^([^:\n]+):\s+(\d+)\.", report, re.MULTILINE))
    labels = {
        "free": "Pages free",
        "wired": "Pages wired down",
        "files": "File-backed pages",
        "anon": "Anonymous pages",
        "compressor": "Pages occupied by compressor",
    }
    return {k: int(rows[v]) * page for k, v in labels.items()}


def stop(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        except ProcessLookupError:
            child.wait()


def rule(
    pressure_level, added_swap, peak, limit, max_swap, free, disk_reserve=11 * GIB
):
    if pressure_level != 1:
        return "macOS memory pressure is above normal"
    if added_swap > max_swap:
        return "system swap growth limit reached"
    if peak > limit:
        return "process footprint limit reached"
    if free < disk_reserve:
        return "disk reserve reached"
    return None


def job_lock(folder):
    """One model at a time across chat, the browser service and evaluations."""
    folder.mkdir(exist_ok=True, parents=True)
    handle = (folder / "nanoquant.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(
            "Another NanoQuant model is running. Wait for it to finish or close its chat."
        )
    return handle


def main(root=None):
    private = Path(tempfile.gettempdir()) / f"nanoquant-{os.getuid()}"
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    if private.is_symlink() or private.stat().st_uid != os.getuid():
        raise SystemExit("Invalid temporary directory for the NanoQuant lock")
    logs = root / "tmp" if root else Path(os.getenv("NQ_RUN_DIR", str(private)))
    root = root or Path.cwd()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gib", type=float, required=True)
    ap.add_argument("--swap-mib", type=int, default=640)
    ap.add_argument(
        "--request-sha256", help="Bind a Phase 1 receipt to a unique attempt"
    )
    ap.add_argument("--require-ac", action="store_true")
    ap.add_argument(
        "--study",
        action="store_true",
        help="Monitor the full process group and both project volumes",
    )
    ap.add_argument(
        "--min-headroom",
        type=int,
        default=0,
        help="Required free + file-backed bytes at launch",
    )
    ap.add_argument("--timeout-s", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    ap.add_argument("--desktop-battery", action="store_true",
                    help="The Mac window monitors battery and warns the user")
    args = ap.parse_args()
    if args.desktop_battery and (
        args.require_ac or args.study or args.request_sha256 is not None
        or not args.name.startswith("q35-chat-")
    ):
        ap.error("Battery advisory mode is only for desktop chat")
    if not args.command or not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        ap.error("Supply a job label and a Python script")
    if args.timeout_s < 0 or (
        args.request_sha256 is not None
        and not re.fullmatch("[a-f0-9]{64}", args.request_sha256)
    ):
        ap.error("Invalid timeout or request hash")
    if args.min_headroom < 0:
        ap.error("Negative memory requirement")
    disk_reserve = (12 if args.request_sha256 or args.study else 11) * GIB
    disk = None
    if args.study:
        from nanoquant_mlx.mac.volumes import binding

        try:
            disk = binding(root)
        except ValueError as exc:
            ap.error(str(exc))
    ram = sysctl("hw.memsize", "=Q")
    if not 0 < args.gib * GIB <= ram * 0.70 or not 0 < args.swap_mib <= 1024:
        ap.error(
            "Limit process footprint to 70% of memory and swap growth to at most 1 GiB"
        )
    lock = job_lock(private)
    state = {
        "name": args.name,
        "ram": ram,
        "limit": int(args.gib * GIB),
        "swap_start": swap(),
        "swap_growth_limit": args.swap_mib << 20,
        "peak_swap_growth": 0,
        "peak_footprint": 0,
        "peak_resident": 0,
        "first_pressure_s": None,
        "max_pressure": pressure(),
        "elapsed": 0,
        "exit": None,
        "stop_reason": None,
    }
    state["vm_start"] = vm()
    state["vm_min"] = dict(state["vm_start"])
    state["vm_max"] = dict(state["vm_start"])
    if args.study:
        state.update(
            min_headroom=args.min_headroom,
            peak_processes=0,
            volume_uuid=str(disk.volume_id) if disk else None,
            disk_reserve=disk_reserve,
            require_ac=args.require_ac,
            timeout_s=args.timeout_s,
        )
    state["retained_weight_budget_gib"] = os.getenv("NQ_HOT_GIB")
    file = logs / f"{args.name}-guard.json"
    file.parent.mkdir(exist_ok=True)
    if args.request_sha256 or args.study:
        state.update(
            request=args.request_sha256,
            require_ac=args.require_ac,
            timeout_s=args.timeout_s,
        )
        try:
            with file.open("x") as initial:
                json.dump(state, initial)
        except BaseException:
            lock.close()
            raise

    def available():
        if disk:
            disk.verify()
        free = shutil.disk_usage(logs).free
        if args.study:
            free = min(free, shutil.disk_usage(root).free)
            if disk:
                free = min(free, shutil.disk_usage(disk.mount).free)
            state["min_disk_free"] = min(free, state.get("min_disk_free", free))
        return free

    def save():
        def write(target):
            partial = target.with_suffix(".partial")
            partial.write_text(json.dumps(state, indent=2) + "\n")
            partial.replace(target)

        try:
            if disk:
                disk.verify()
            write(file)
        except (OSError, ValueError):
            if not args.study:
                raise
            state["stop_reason"] = (
                state["stop_reason"] or "project drive or receipt unavailable"
            )
            write(private / f"{args.name}-{os.getpid()}-emergency.json")
            if state["exit"] is None:
                raise

    try:
        if state["max_pressure"] != 1 or (not args.desktop_battery and battery_low()):
            raise SystemExit("Postponed because of pressure or low battery")
        if args.require_ac and not on_ac():
            raise SystemExit("Postponed until connected to AC power")
        if state["vm_start"]["free"] + state["vm_start"]["files"] < args.min_headroom:
            raise SystemExit("Postponed for insufficient free and file-backed memory")
        if available() < disk_reserve:
            raise SystemExit("Insufficient disk reserve for a guarded run")
        if footprint(os.getpid()) <= 0:
            raise SystemExit("Footprint accounting is unavailable")
    except BaseException as exc:
        if args.request_sha256 or args.study:
            state["stop_reason"] = str(exc) or "preflight failed"
            save()
        lock.close()
        raise
    threads = os.environ.get("VECLIB_MAXIMUM_THREADS", "3")
    env = dict(
        os.environ,
        NQ_LIMIT_BYTES=str(state["limit"]),
        TOKENIZERS_PARALLELISM="false",
        VECLIB_MAXIMUM_THREADS=threads if threads in ("1", "2") else "3",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        PYTHONFAULTHANDLER="1",
    )
    start = time.monotonic()
    try:
        child = subprocess.Popen(
            [sys.executable, *args.command],
            env=env,
            cwd=root,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        )
    except BaseException:
        state["stop_reason"] = "worker launch failed"
        lock.close()
        save()
        raise
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    last_battery = start
    last_save = start - 1
    last_vm = start
    counters = {}
    try:
        while child.poll() is None:
            now = time.monotonic()
            level, used = pressure(), swap()
            if args.study:
                resident, mem, count = group_memory(child.pid, counters)
                state["os_read_bytes"] = sum(v[0] for v in counters.values())
                state["os_write_bytes"] = sum(v[1] for v in counters.values())
                state["peak_processes"] = max(count, state["peak_processes"])
            else:
                resident, mem = memory(child.pid)
            state.update(
                elapsed=round(now - start, 4),
                max_pressure=max(level, state["max_pressure"]),
                peak_swap_growth=max(
                    used - state["swap_start"], state["peak_swap_growth"]
                ),
                peak_footprint=max(mem, state["peak_footprint"]),
                swap_end=used,
                peak_resident=max(resident, state["peak_resident"]),
            )
            if level != 1 and state["first_pressure_s"] is None:
                state["first_pressure_s"] = round(now - start, 2)
            reason = rule(
                level,
                state["peak_swap_growth"],
                max(mem, resident),
                state["limit"],
                state["swap_growth_limit"],
                available(),
                disk_reserve,
            )
            if args.timeout_s and now - start >= args.timeout_s and not reason:
                reason = "job time limit reached"
            if now - last_battery > (10 if args.require_ac else 60) and not reason:
                last_battery = now
                if not args.desktop_battery and battery_low():
                    reason = "low battery"
                elif args.require_ac and not on_ac():
                    reason = "AC power disconnected"
            if now - last_vm >= 1.0 and not reason:
                last_vm = now
                state["vm_last"] = vm()
                for k, v in state["vm_last"].items():
                    state["vm_min"][k] = min(state["vm_min"][k], v)
                    state["vm_max"][k] = max(state["vm_max"][k], v)
            if reason:
                state["stop_reason"] = reason
                print("Stopping", args.name, reason, file=sys.stderr, flush=True)
                break
            if now - last_save >= 0.5:
                save()
                last_save = now
            try:
                child.wait(timeout=0.10)
            except subprocess.TimeoutExpired:
                pass
    except KeyboardInterrupt:
        state["stop_reason"] = "interrupted"
    except SystemExit:
        state["stop_reason"] = "interrupted"
        raise
    except BaseException as exc:
        state["stop_reason"] = (
            state["stop_reason"] or f"watchdog failed ({type(exc).__name__})"
        )
        raise
    finally:
        stop(child)
        if args.study and stop_helpers(child.pid):
            state["stop_reason"] = (
                state["stop_reason"] or "worker left background processes"
            )
        state.update(
            exit=child.returncode,
            elapsed=round(time.monotonic() - start, 4),
            swap_end=swap(),
        )
        state["peak_swap_growth"] = max(
            state["peak_swap_growth"], state["swap_end"] - state["swap_start"]
        )
        final_level = pressure()
        state["max_pressure"] = max(final_level, state["max_pressure"])
        if final_level != 1 and state["first_pressure_s"] is None:
            state["first_pressure_s"] = state["elapsed"]
        if not state["stop_reason"]:
            state["stop_reason"] = rule(
                final_level,
                state["peak_swap_growth"],
                max(state["peak_resident"], state["peak_footprint"]),
                state["limit"],
                state["swap_growth_limit"],
                available(),
                disk_reserve,
            )
        if (
            not state["stop_reason"]
            and args.timeout_s
            and state["elapsed"] >= args.timeout_s
        ):
            state["stop_reason"] = "job time limit reached"
        if not state["stop_reason"] and args.require_ac and not on_ac():
            state["stop_reason"] = "AC power disconnected"
        try:
            save()
        finally:
            lock.close()
        if not args.quiet:
            print(json.dumps(state), file=sys.stderr)
    if state["stop_reason"] == "interrupted":
        raise SystemExit(130)
    raise SystemExit(1 if state["stop_reason"] else child.returncode)


if __name__ == "__main__":
    main()
