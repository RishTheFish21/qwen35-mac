"""Public fields and offline validation for Qwen device reports.

Accept no prompts, answers, paths, drive labels, identifiers or error text.
A valid report describes a single device visit, never an independent device count.
"""

from __future__ import annotations

import math
import re
import statistics

from q35_protocol import fingerprint

PREVIOUS = "q35-mac-run-v1"
EXTENDED = "q35-mac-run-v2"
LOCAL = "q35-mac-run-v3"
FORMAT = "q35-mac-run-v4"
MODES = ("smoke", "standard", "sustained")
LOADS = ("desktop", "dedicated", "unspecified")
PROTOCOLS = ("USB", "Thunderbolt", "PCI-Express", "Apple Fabric", "Other")
OUTCOMES = (
    "ok",
    "unavailable",
    "memory",
    "pressure",
    "power",
    "storage",
    "timeout",
    "worker",
    "swap",
    "incomplete",
)
MAX_TURNS = 4096
TARGET = (512, 128)
MIN_SECONDS = 1800
SCHEDULE = {
    "smoke": ((64, 16),),
    "standard": (TARGET,) * 3,
    "sustained": (TARGET, (128, 64), (1024, 64), (64, 128), TARGET, (2048, 128)),
}
COUNTERS = (
    "limit",
    "peak_footprint",
    "peak_resident",
    "max_pressure",
    "peak_swap_growth",
    "os_read_bytes",
    "os_write_bytes",
)
ITEMS = (
    "prompt",
    "limit",
    "generated",
    "chunks",
    "first_visible_s",
    "first_token_s",
    "p95_gap_s",
    "decode_tps",
    "turn_s",
    "weight_bytes",
    "bytes_read_os",
    "peak_mlx",
    "stopped",
    "input_sha256",
    "output_sha256",
)
HOST = (
    "chip",
    "memory_bytes",
    "os",
    "mlx",
    "python",
    "tokenizers",
    "internal",
    "protocol",
    "ac",
    "load",
)
PROFILE = (
    "storage",
    "model_sha256",
    "preset_sha256",
    "decoder_sha256",
    "worker_sha256",
    "policy",
    "context",
    "prompt_span",
    "embedding_cache_bytes",
    "prefetch_prompt",
    "prefill_order",
    "temporary_expert_bytes",
    "slot_counts",
    "static_bytes",
    "expert_bytes",
    "estimate_bytes",
)
ROOT = (
    "format",
    "mode",
    "outcome",
    "machine",
    "profile",
    "sensors",
    "load_s",
    "session_s",
    "turns",
)


def schedule(mode, context):
    if mode not in MODES or type(context) is not int or not 2048 <= context <= 16384:
        raise ValueError("Unsupported device workload")
    return tuple((a, b) for a, b in SCHEDULE[mode] if a + b <= context)


def number(v):
    return type(v) in (int, float) and 0 <= v <= 2**60 and math.isfinite(v)


def io_count(value):
    """An invalid unsigned disk counter cannot represent a usable byte count."""
    return value if type(value) is int and number(value) else None


def counters(guard):
    # Disk counters are diagnostic only. Never mask a missing guard signal.
    return {
        k: io_count(guard.get(k))
        if k in ("os_read_bytes", "os_write_bytes")
        else guard[k]
        for k in COUNTERS
    }


def hash64(v):
    return type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) is not None


def exact(x, keys):
    if type(x) is not dict or x.keys() != set(keys):
        raise ValueError("Unrecognized report fields")


def validate(r):
    exact(r, ROOT)
    if (
        r["format"] not in (FORMAT, LOCAL, EXTENDED, PREVIOUS)
        or r["mode"] not in MODES
        or r["outcome"] not in OUTCOMES
    ):
        raise ValueError("Invalid report status")
    h = r["machine"]
    exact(h, HOST)
    if not (
        isinstance(h["chip"], str)
        and re.fullmatch(r"Apple M[0-9]{1,2}(?: Pro| Max| Ultra)?|Other", h["chip"])
        and all(
            isinstance(h[k], str)
            and re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,5}){0,4}|unknown", h[k])
            for k in ("os", "python", "mlx", "tokenizers")
        )
        and type(h["ac"]) is bool
        and h["protocol"] in PROTOCOLS
        and h["load"] in LOADS
        and (h["internal"] is None or type(h["internal"]) is bool)
        and type(h["memory_bytes"]) is int
        and number(h["memory_bytes"])
    ):
        raise ValueError("Unrecognized platform")
    p = r["profile"]
    if p is not None:
        expected = list(PROFILE)
        if r["format"] != FORMAT:
            expected.remove("prefill_order")
        if r["format"] in (EXTENDED, PREVIOUS):
            expected.remove("temporary_expert_bytes")
        if r["format"] == PREVIOUS:
            expected.remove("embedding_cache_bytes")
            expected.remove("prefetch_prompt")
        exact(p, expected)
        order = p.get("prefill_order", "standard")
        if (
            order
            not in (
                "standard",
                "locality",
                "grouped",
                "demand",
                "sorted-exact",
                "sorted-bf16",
                "sorted-fp16",
            )
            or (
                order
                in ("grouped", "demand", "sorted-exact", "sorted-bf16", "sorted-fp16")
                and p["storage"] != "bundle-v2"
            )
            or (
                order == "locality"
                and (
                    p["storage"] != "control"
                    or p["policy"] != "expanded"
                    or p["context"] != 2048
                )
            )
        ):
            raise ValueError("Invalid prompt ordering")
        local = p.get("temporary_expert_bytes", 0)
        if (
            type(local) is not int
            or local < 0
            or local
            and (
                p["storage"] != "bundle-v2"
                or h["internal"] is True
                or type(p["expert_bytes"]) is not int
                or not max(p["expert_bytes"], 9600 << 20) <= local <= 17280 << 20
                or local % (32 << 20)
            )
        ):
            raise ValueError("Invalid local expert allocation")
        memory = p.get("embedding_cache_bytes", 0)
        fetch = p.get("prefetch_prompt", False)
        if (
            type(fetch) is not bool
            or fetch
            and (p["storage"] != "bundle-v2" or p["prompt_span"] is None)
        ):
            raise ValueError("Invalid full-bank prefetch")
        if (
            type(memory) is not int
            or memory not in (0, *(2048 * n for n in (1152, 1408, 1664, 2176, 4096)))
            or memory
            and p["storage"] != "bundle-v2"
        ):
            raise ValueError("Invalid input embedding cache")
        if not (
            p["storage"] in ("control", "bundle-v2")
            and p["policy"]
            in (
                "placement",
                "adaptive-placement",
                "uniform",
                "auto",
                "expanded",
                "direct",
            )
            and all(
                hash64(p[k])
                for k in (
                    "model_sha256",
                    "preset_sha256",
                    "decoder_sha256",
                    "worker_sha256",
                )
            )
            and type(p["slot_counts"]) is list
            and len(p["slot_counts"]) == 40
            and all(type(n) is int and 0 <= n <= 256 for n in p["slot_counts"])
            and (
                p["prompt_span"] is None
                or type(p["prompt_span"]) is int
                and p["prompt_span"] in (2048, 4096, 8192)
                and p["prompt_span"] <= p["context"]
            )
            and all(
                type(p[k]) is int and number(p[k])
                for k in ("context", "static_bytes", "expert_bytes", "estimate_bytes")
            )
        ):
            raise ValueError("Invalid preset")
        if p["preset_sha256"] != fingerprint(
            {k: v for k, v in p.items() if k != "preset_sha256"}
        ):
            raise ValueError("Preset fingerprint does not match")
        cycles = schedule(r["mode"], p["context"])
    s = r["sensors"]
    if s is not None:
        exact(s, COUNTERS)
        for k, v in s.items():
            if (
                r["format"] != PREVIOUS
                and k in ("os_read_bytes", "os_write_bytes")
                and v is None
            ):
                continue
            if type(v) is not int or not number(v):
                raise ValueError("Invalid sensor " + k)
    if not all(t is None or number(t) for t in (r["load_s"], r["session_s"])):
        raise ValueError("Invalid duration")
    rows = r["turns"]
    if type(rows) is not list or len(rows) > MAX_TURNS or rows and not p:
        raise ValueError("Invalid visit length")
    for j, row in enumerate(rows):
        exact(row, ITEMS)
        if (
            not all(hash64(row[k]) for k in ("input_sha256", "output_sha256"))
            or type(row["stopped"]) is not bool
            or any(
                type(row[k]) is not int or not number(row[k])
                for k in (
                    "prompt",
                    "limit",
                    "generated",
                    "chunks",
                    "weight_bytes",
                    "peak_mlx",
                )
            )
            or not (
                (r["format"] != PREVIOUS and row["bytes_read_os"] is None)
                or io_count(row["bytes_read_os"]) is not None
            )
            or not number(row["turn_s"])
            or not all(
                row[k] is None or number(row[k])
                for k in ("first_visible_s", "first_token_s", "p95_gap_s", "decode_tps")
            )
        ):
            raise ValueError("Unexpected reply metric")
        if (
            (row["prompt"], row["limit"]) != cycles[j % len(cycles)]
            or not row["chunks"] <= row["generated"] <= row["limit"]
            or row["stopped"] != (row["generated"] < row["limit"])
            or (row["first_visible_s"] is None) != (row["chunks"] == 0)
            or (row["first_token_s"] is None) != (row["generated"] == 0)
            or (row["decode_tps"] is None) != (row["generated"] < 2)
            or (row["p95_gap_s"] is None) != (row["chunks"] < 2)
            or any(
                row[k] is not None and row[k] > row["turn_s"]
                for k in ("first_visible_s", "first_token_s", "p95_gap_s")
            )
        ):
            raise ValueError("Inconsistent reply metrics")
    if r["outcome"] == "ok" and (
        not p
        or not s
        or not rows
        or not h["ac"]
        or not r["session_s"]
        or r["load_s"] is None
        or s["peak_swap_growth"]
        or s["max_pressure"] != 1
        or not 0
        < max(s["peak_footprint"], s["peak_resident"])
        <= s["limit"]
        <= h["memory_bytes"] * 7 // 10
        or any(v["first_visible_s"] is None for v in rows)
        or r["session_s"] < sum(t["turn_s"] for t in rows) - 1e-6
        or (
            r["mode"] == "sustained"
            and (r["session_s"] < MIN_SECONDS or len(rows) < len(cycles))
        )
        or (r["mode"] != "sustained" and len(rows) != len(cycles))
    ):
        raise ValueError("Insufficient evidence of a successful device run")
    return r


def percentile(values, p=0.95):
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)]


def summary(r):
    validate(r)
    rows = [t for t in r["turns"] if (t["prompt"], t["generated"]) == TARGET]

    def median(k):
        vals = [v[k] for v in rows if v[k] is not None]
        return statistics.median(vals) if vals else None

    return {
        "outcome": r["outcome"],
        "mode": r["mode"],
        "turns": len(r["turns"]),
        "session_s": r["session_s"],
        "full_512_128_turns": len(rows),
        "median_visible_s": median("first_visible_s"),
        "median_decode_tps": median("decode_tps"),
        "median_of_turn_p95_gaps_s": median("p95_gap_s"),
        "sustained_visit_complete": r["mode"] == "sustained" and r["outcome"] == "ok",
    }


def compare(a, b):
    """Only match the common prefix of sustained workloads from the same software."""
    validate(a)
    validate(b)
    if a["outcome"] != "ok" or b["outcome"] != "ok":
        raise ValueError("Successful reports required")
    if any(a[k] != b[k] for k in ("machine", "mode")) or any(
        a["profile"][k] != b["profile"][k]
        for k in ("context", "decoder_sha256", "worker_sha256")
    ):
        raise ValueError("Different workload, hardware class or software")
    n = min(len(a["turns"]), len(b["turns"]))
    pairs = list(zip(a["turns"][:n], b["turns"][:n], strict=True))
    if not n or any(u["input_sha256"] != v["input_sha256"] for u, v in pairs):
        raise ValueError("Unmatched prompts")
    complete = [
        (u, v)
        for u, v in pairs
        if u["prompt"] == TARGET[0] and u["generated"] == v["generated"] == TARGET[1]
    ]

    def difference(k):
        values = [
            v[k] - u[k] for u, v in complete if v[k] is not None and u[k] is not None
        ]
        return statistics.median(values) if values else None

    return {
        "paired_prompts": n,
        "full_512_128_pairs": len(complete),
        "equal_outputs": sum(
            u["generated"] == v["generated"]
            and u["output_sha256"] == v["output_sha256"]
            for u, v in pairs
        ),
        "median_change_in_full_pairs": {
            k: difference(k)
            for k in ("first_visible_s", "decode_tps", "p95_gap_s", "weight_bytes")
        },
        "whole_visit_peak_change": {
            k: b["sensors"][k] - a["sensors"][k]
            for k in ("peak_footprint", "peak_resident")
        },
        "scope": "Second minus first. Equal outputs indicate reproducibility only. No task grades or device identifiers. Use consecutive runs on one Mac.",
    }


def preview():
    return {
        "format": FORMAT,
        "fields": {
            k: list(v)
            for k, v in (
                ("report", ROOT),
                ("machine", HOST),
                ("profile", PROFILE),
                ("sensors", COUNTERS),
                ("each_turn", ITEMS),
            )
        },
        "modes": SCHEDULE,
        "minimum_sustained_seconds": MIN_SECONDS,
        "optional_io": "An unavailable OS disk counter is null. Resource guard counters are mandatory for successful runs.",
        "privacy": "No upload. Only built-in tasks. No raw text, local paths, serial numbers, usernames, volume IDs, or error messages. Input and output hashes describe the built-in fixtures only.",
    }
