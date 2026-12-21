"""CPU-only streaming plan. The CLI and the decoder share the same decisions."""

import json
import math
import os
from types import SimpleNamespace

from nanoquant_mlx.mac.assets import weight_stats

ROUTED = ("frequency", "adaptive", "online", "learned")

# The all-three-bit finalist from the eight-round Gemma v2 timing comparison.
# Capacities count individual expert rows. The full banks avoid a stream call.
STREAM_V2 = "26b-stream-v2"
STREAM_V2_ROWS = (
    128, 128, 128, 49, 45, 52, 50, 56, 51, 45,
    31, 44, 40, 41, 38, 52, 51, 42, 50, 45,
    42, 41, 40, 45, 47, 45, 53, 55, 128, 128,
)


def stream_v2_placement(folder, budget):
    """Validate the measured Gemma grid and price its exact rows without MLX."""
    from nanoquant_mlx.expert_choice import counts_for, resolve_rows

    cfg = json.loads((folder / "config.json").read_text())
    geometry = {
        "num_hidden_layers": 30,
        "num_experts": 128,
        "top_k_experts": 8,
        "hidden_size": 2816,
        "moe_intermediate_size": 704,
    }
    if (
        folder.name != "gemma26-sparse"
        or not cfg.get("enable_moe_block")
        or not cfg.get("nq_mapped")
        or cfg.get("nq_nested")
        or cfg.get("nq_projection_mix")
        or any(cfg.get(k) != v for k, v in geometry.items())
    ):
        raise ValueError(f"{STREAM_V2} requires a Gemma 26B Sparse checkpoint")
    for i in range(len(STREAM_V2_ROWS)):
        for proj, group in (("gate", 128), ("up", 128), ("down", 64)):
            grid = cfg["quantization"][f"model.layers.{i}.experts.switch_glu.{proj}_proj"]
            if (grid["bits"], grid["group_size"], grid["mode"]) != (3, group, "affine"):
                raise ValueError(f"{STREAM_V2} requires three-bit affine expert matrices")
    rows = resolve_rows(STREAM_V2_ROWS, counts_for(folder, SimpleNamespace(**cfg)))
    total = weight_stats(folder)["weight_bytes"]
    unit = 3 * cfg["hidden_size"] * cfg["moe_intermediate_size"] * 3 // 8
    streamed = sum(cfg["num_experts"] - len(ids) for ids in rows.values()) * unit
    if total <= streamed:
        raise ValueError("Incomplete Gemma 26B checkpoint")
    if total - streamed > budget:
        return None
    return {
        "retained_bytes": total - streamed,
        "streamed_bytes": streamed,
        "layers": len(rows),
        "expert_codes": sum(STREAM_V2_ROWS),
        "expert_total": cfg["num_experts"] * cfg["num_hidden_layers"],
        "policy": "online",
        "cache_profile": STREAM_V2,
        "cache_rule": {"gain": 16, "decay": 0.96875},
    }


def expert_policy(path):
    policy = os.getenv("NQ_EXPERT_IO", "auto")
    if policy == "auto":
        return "frequency" if (path / "expert-usage.json").is_file() else "active"
    if policy not in ("active", *ROUTED, "blocks"):
        raise ValueError(
            "Choose auto, active, frequency, adaptive, online, learned or blocks for NQ_EXPERT_IO"
        )
    return policy


def access_penalty(policy):
    return float(os.getenv("NQ_IO_PENALTY", "0.75" if policy == "learned" else "1.5"))


def options(folder):
    policy = expert_policy(folder)
    return {
        **({"cache_profile": STREAM_V2} if os.getenv("NQ_CACHE_PROFILE") == STREAM_V2 else {}),
        "expert_policy": policy,
        "access_penalty": access_penalty(policy),
        "schedule": os.getenv("NQ_STREAM_SCHEDULE", "sync"),
        "row_cache": os.getenv("NQ_ROW_CACHE", "0") == "1",
        "selective_prefill": os.getenv("NQ_SELECTIVE_PREFILL", "0") == "1",
        "compact_prefill": os.getenv("NQ_COMPACT_PREFILL", "0") == "1",
        "direct_slots": os.getenv("NQ_DIRECT_SLOTS", "off"),
        "paced_expert_load": os.getenv("NQ_PACE_EXPERT_LOAD", "0") == "1",
        "header_load": os.getenv("NQ_HEADER_LOAD", "0") == "1",
        "prefill_mode": os.getenv("NQ_PREFILL", "sequence"),
        "prior_tokens": float(os.getenv("NQ_PRIOR_TOKENS", "4"))
        if policy in ("adaptive", "online", "learned")
        else None,
    }


def profiles(folder, config):
    """Check placement metadata against this build before trusting a plan."""
    usage = (folder / "expert-usage.json").is_file()
    learned = (folder / "expert-curve.json").is_file()
    if not usage and not learned:
        return []
    if not usage or not config.get("enable_moe_block"):
        raise ValueError("Expert metadata needs a sparse checkpoint and usage counts")
    from nanoquant_mlx.expert_choice import choose, choose_curve, counts_for, curve_file

    counts = counts_for(folder, SimpleNamespace(**config))
    choose(counts, config["top_k_experts"], 0)
    modes = ["frequency", "adaptive", "online"]
    if learned:
        if config["top_k_experts"] != 8:
            raise ValueError("This placement table requires eight routing choices")
        choose_curve(counts, curve_file(folder), 0)
        modes.append("learned")
    return modes


def preview(folder, budget, *, settings=None):
    """Derive exact retained bytes from the config without reading any weights."""
    total = weight_stats(folder)["weight_bytes"]
    config = json.loads((folder / "config.json").read_text())
    if budget >= total:
        return {"retained_bytes": total, "streamed_bytes": 0, "layers": 0, "policy": "resident"}
    if config.get("nq_nested") or config.get("nq_projection_mix") or not config.get("nq_mapped"):
        return None
    layers = config["num_hidden_layers"]
    if config.get("enable_moe_block"):
        policy = options(folder) if settings is None else settings
        mode = policy["expert_policy"]
        if policy.get("cache_profile") == STREAM_V2:
            plan = stream_v2_placement(folder, budget)
            if mode != "online" or plan is None:
                raise ValueError("The selected online layout no longer fits the budget")
            return plan
        if mode not in ("active", *ROUTED, "blocks"):
            raise ValueError("Unknown expert placement")
    else:
        mode = "blocks"
    if mode == "blocks":
        retained = total
        for i in range(layers):
            retained -= (folder / f"model-{i:03d}.safetensors").stat().st_size
            if retained <= budget:
                return {
                    "retained_bytes": retained,
                    "streamed_bytes": total - retained,
                    "layers": i + 1,
                    "policy": mode,
                }
        raise ValueError("Insufficient memory for the shared vocabulary")
    count = config["num_experts"]
    quant = config["quantization"]
    fields = [
        quant[f"model.layers.{layer}.experts.switch_glu.{op}_proj"]
        for layer in range(layers)
        for op in ("gate", "up", "down")
    ]
    if len({f["bits"] for f in fields}) != 1:
        return None
    row_bits = 3 * config["hidden_size"] * config["moe_intermediate_size"] * fields[0]["bits"]
    if row_bits <= 0 or row_bits % 8:
        raise ValueError("Unexpected packed expert dimensions")
    unit = row_bits // 8
    release = (total - budget + unit - 1) // unit
    if not 0 < release <= layers * count:
        raise ValueError("Too little space for shared parameters and grids")
    if mode == "active":
        streamed = math.ceil(release / count)
        released = streamed * count
    else:
        from nanoquant_mlx.expert_choice import (
            choose,
            choose_curve,
            counts_for,
            curve_file,
        )

        counts = counts_for(folder, SimpleNamespace(**config))
        if mode == "learned":
            if config["top_k_experts"] != 8 or policy["prior_tokens"] != 4:
                raise ValueError(
                    "Learned placement needs eight routing choices and a four-token prior"
                )
            plan = choose_curve(counts, curve_file(folder), release, policy["access_penalty"])
        else:
            plan = choose(counts, config["top_k_experts"], release, policy["access_penalty"])
        streamed = len(plan)
        released = sum(count - len(ids) for ids in plan.values())
    cold = released * unit
    return {
        "retained_bytes": total - cold,
        "streamed_bytes": cold,
        "layers": streamed,
        "policy": mode,
        "expert_codes": layers * count - released,
        "expert_total": layers * count,
    }
