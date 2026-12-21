# SPDX-License-Identifier: Apache-2.0
"""Check the arithmetic in RESULTS.json without weights, dependencies or a network."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 1 << 30
FIELDS = {
    "n",
    "bf16_correct",
    "c6_correct",
    "same_letter",
    "c6_gains",
    "c6_losses",
    "different_both_wrong",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def distribution(groups):
    """Count equally likely draws by total change in correct answers.

    Each question contributes -1 for a loss, 0 for a tie or +1 for a gain.
    Draw n times with replacement in each subject of n questions. The
    coefficient at index i counts ways to get i - total_questions. Integer
    arithmetic keeps the full distribution without Monte Carlo noise.
    """
    counts, mass = [1], 1
    for n, losses, gains in groups:
        tied = n - losses - gains
        require(n > 0 and min(losses, gains, tied) >= 0, "Invalid resampling group")
        for _ in range(n):
            nxt = [0] * (len(counts) + 2)
            for i, c in enumerate(counts):
                nxt[i] += losses * c
                nxt[i + 1] += tied * c
                nxt[i + 2] += gains * c
            counts = nxt
        mass *= n**n
    require(sum(counts) == mass and len(counts) > 1, "Invalid resampling mass")
    return counts


def endpoints(counts):
    n = (len(counts) - 1) // 2
    mass = sum(counts)
    low = high = None
    cumulative = 0
    for i, c in enumerate(counts):
        cumulative += c
        if low is None and 40 * cumulative >= mass:
            low = (i - n) * 100 / n
        if 40 * cumulative >= 39 * mass:
            high = (i - n) * 100 / n
            break
    return [low, high]


def quality(data):
    groups = []
    totals = Counter()
    require(len(data["by_subject"]) == 14, "Expected 14 subjects")
    for row in data["by_subject"].values():
        require(
            row.keys() == FIELDS
            and row["n"] == 20
            and all(type(x) is int and 0 <= x <= 20 for x in row.values()),
            "Invalid subject counts",
        )
        gains, losses = row["c6_gains"], row["c6_losses"]
        both = row["bf16_correct"] - losses
        require(
            0 <= both <= row["same_letter"]
            and both == row["c6_correct"] - gains
            and row["same_letter"] + gains + losses + row["different_both_wrong"] == 20,
            "Impossible paired outcomes",
        )
        groups.append((20, losses, gains))
        totals.update(row)
    require(dict(totals) == data["counts"], "Totals differ from the subject counts")
    delta = 100 * (totals["c6_gains"] - totals["c6_losses"]) / totals["n"]
    require(
        math.isclose(delta, data["difference_points_c6_minus_bf16"], abs_tol=1e-10),
        "Inconsistent score difference",
    )
    interval = endpoints(distribution(groups))
    require(interval == data["interval_points"], "Different percentile endpoints")
    return totals, delta, interval


def verify(data, source, model):
    require(data["schema"] == "qwen4-bf16-c6-v1", "Unknown results format")
    weights = data["text_weight_bytes"]
    require(
        source == data["original"]
        and model["sha256"] == data["c6_sha256"]
        and weights["c6"]
        == model["payload"]
        == sum(r["bytes"] for r in model["files"].values()),
        "Results do not match the model recipes",
    )
    reduction = 100 * (1 - weights["c6"] / weights["bf16"])
    require(math.isclose(reduction, data["reduction_percent"]), "Storage mismatch")
    totals, delta, interval = quality(data["choices"])
    ram = data["c6_memory"]
    run = ram["small_workspace"]
    minimum = ram["min_headroom"]
    require(
        run["peak_footprint"] > 0
        and run["peak_resident"] > 0
        and max(run["peak_footprint"], run["peak_resident"]) <= run["worker_limit"]
        and minimum["small"] == run["worker_limit"] + 5 * GIB // 2
        and minimum["standard"] == minimum["small"] + 768 * (1 << 20)
        and run["attempts"] == sum(run["outcomes"].values())
        and run["outcomes"]["complete"] == 4
        and run["peak_swap_growth"] == 0,
        "Inconsistent chat memory figures",
    )
    require(
        ram["context"] == 16384 and ram["native_positions"] == 1048576, "Wrong capacity"
    )
    for n in (ram["context"], ram["native_positions"]):
        sizes = ram["cache_size_calculations"][str(n)]
        require(
            sizes["kv_bytes"] == 10 * 2 * 2 * 256 * 2 * n
            and sizes["index_bytes"] == 10 * 128 * 2 * (n // 4),
            "Incorrect cache size",
        )
    lines = [
        f"Text weights in GiB     BF16 {weights['bf16'] / GIB:.2f}   C6 {weights['c6'] / GIB:.2f}   reduction {reduction:.2f}%",
        f"C6 suggested RAM in GiB small {minimum['small'] / GIB:.3f}   standard {minimum['standard'] / GIB:.3f}",
        f"C6 chat peaks in GiB    footprint {run['peak_footprint'] / GIB:.2f}   resident {run['peak_resident'] / GIB:.2f}",
        f"Valid choices correct   BF16 {totals['bf16_correct']}/{totals['n']}   C6 {totals['c6_correct']}/{totals['n']}",
        f"Changed choices         {totals['n'] - totals['same_letter']}   gains {totals['c6_gains']}   losses {totals['c6_losses']}   both wrong {totals['different_both_wrong']}",
        f"C6 minus BF16           {delta:+.2f} points   paired 95% interval [{interval[0]:+.2f}, {interval[1]:+.2f}]",
    ]
    for key, lengths in (
        ("direct_comparison", (64, 16)),
        ("long_comparison", (512, 128)),
    ):
        obs = data[key]
        require(
            (obs["prompt_tokens"], obs["generated_tokens"]) == lengths
            and obs["context"] == 4096
            and obs["expert_slots_per_layer"] == 0,
            "Different direct workload",
        )
        for k in ("bf16", "c6"):
            m = obs[k]
            require(
                0 < m["first_visible_s"] <= m["turn_s"] < math.inf
                and 0 < m["decode_tps"] < math.inf
                and m["max_pressure"] == 1
                and m["peak_swap_growth"] == 0,
                "Invalid direct timing or memory condition",
            )
        lines.append(
            f"USB turn {lengths[0]}/{lengths[1]} tokens   BF16 {obs['bf16']['turn_s']:.2f} s   C6 {obs['c6']['turn_s']:.2f} s"
        )
        for field in ("peak_footprint", "peak_resident"):
            a, b = (obs[model][field] for model in ("bf16", "c6"))
            require(
                0 < a < math.inf and 0 < b < math.inf, "Invalid measured process peak"
            )
            lines.append(
                f"  {field:22}BF16 {a / GIB:.2f} GiB   C6 {b / GIB:.2f} GiB   C6 change {(b / a - 1) * 100:+.1f}%"
            )
    staged = data["c6_staged"]
    require(
        staged["turns"] == 3
        and staged["prompt_tokens"] == 512
        and staged["generated_tokens"] == 128
        and staged["expert_slots_per_layer"] == 8
        and 0 < staged["median_decode_tps"] < math.inf,
        "Unexpected short staged test",
    )
    lines.append(
        f"Staged C6, three turns  {staged['median_decode_tps']:.2f} tokens/s median after load"
    )
    visits = data["c6_sustained"]
    require(
        visits and len({v["receipt"] for v in visits}) == len(visits),
        "Missing or duplicated sustained visit",
    )
    for v in visits:
        counts = v["turn_counts_by_input_output"]
        swap = v["system_peak_swap_growth"]
        require(
            v["receipt"] in data["source_receipts_sha256"]
            and v["context"] == 4096
            and v["expert_slots_per_layer"] == 8
            and v["temporary_expert_bytes"] == 18119393280
            and 1800 <= v["session_s"] < math.inf
            and all(type(n) is int and n > 0 for n in counts.values())
            and sum(counts.values()) == v["turns"]
            and 3 <= v["full_512_128_turns"] == counts["512/128"]
            and 0 < v["median_decode_tps"] < math.inf
            and 0 < v["median_first_visible_s"] < v["median_turn_s"] < v["session_s"],
            "Inconsistent sustained workload",
        )
        require(
            v["system_max_pressure"] == 1
            and type(swap) is int
            and swap >= 0
            and v["guard_outcome"] == ("swap" if swap else "ok")
            and v["sustained_visit_complete"] is (swap == 0),
            "Incorrect sustained guard result",
        )
        label = "passed guard" if not swap else "failed guard, observed timing only"
        lines.append(
            f"Sustained C6            {v['median_decode_tps']:.2f} tokens/s median on "
            f"{counts['512/128']} target turns out of {v['turns']}, "
            f"{swap / 2**20:.3f} MiB system swap growth ({label})"
        )
    return lines


if __name__ == "__main__":
    try:
        recipes = HERE / "kit/convert/data"
        results = json.loads((HERE / "RESULTS.json").read_bytes())
        source = json.loads((recipes / "catalog.json").read_bytes())["source"]
        c6 = json.loads((recipes / "c6.json").read_bytes())
        print(*verify(results, source, c6), sep="\n")
        print(
            "Checked published arithmetic only. No model or individual questions were loaded."
        )
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"Check failed. {exc}") from None
