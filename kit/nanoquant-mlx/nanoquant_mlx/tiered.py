"""Mix sparse Gemma layers from the shared three- and two-bit checkpoints."""

import json
from types import SimpleNamespace

import mlx.core as mx

from .expert_stream import PROJECTIONS, install
from .mapped import own_shard
from .nested import install_nested_stream, nested_layer, prepare_nested


def validate(cfg, build):
    """Return the set of layers using the original 3-bit experts."""
    indices = cfg.get("nq_high_layers")
    rows = build["blocks"]
    if (
        not isinstance(indices, list)
        or not 0 < len(indices) < len(rows)
        or any(type(i) != int or not 0 <= i < len(rows) for i in indices)
        or indices != sorted(set(indices))
        or indices != build["high_layers"]
    ):
        raise ValueError("Invalid mixed layer selection")
    selected = set(indices)
    expected = build["parent_weight_bytes"]
    for i, row in enumerate(rows):
        if row["index"] != i or row["savings"] <= 0:
            raise ValueError("Inconsistent nested block")
        if i not in selected:
            expected -= row["savings"]
        for name in PROJECTIONS:
            key = f"model.layers.{i}.experts.switch_glu.{name}"
            grid = cfg["quantization"][key]
            if grid["bits"] != (3 if i in selected else 2) or grid["group_size"] != (
                64 if name == "down_proj" else 128
            ):
                raise ValueError("Mixed operator and packed precision differ")
    if expected != build["weight_bytes"]:
        raise ValueError("Mixed model size mismatch")
    return selected


def prepare(path, budget=None, *, expert_rows=None, online=False, schedule="sync"):
    model, cfg, parent, _, kept = prepare_nested(path)
    high = validate(cfg, json.loads((path / "build.json").read_text()))
    count = 0
    if expert_rows is not None:
        from .expert_choice import counts_for, mixed_placement

        counts = counts_for(parent, SimpleNamespace(**cfg))
        chosen, expected = mixed_placement(cfg, kept, expert_rows, counts, budget, tile=1)
        for i, ids in chosen.items():
            block = model.layers[i]
            block.set_dtype(mx.bfloat16)
            install(
                block,
                parent / f"model-{i:03d}.safetensors",
                i,
                ids,
                prior=counts[i] if online and ids else None,
                strength=4,
                schedule=schedule,
                online=online,
            )
            # Loading touches one token and may immediately replace a row.
            # Preserve the original IDs for the supervised trial's audit.
            block.experts.initial_resident = tuple(block.experts.resident)
            kept -= block.experts.released_bytes
        if kept != expected:
            raise ArithmeticError("Installed expert rows differ from the frozen plan")
        return model, cfg, parent, len(chosen), kept
    if budget is not None:
        for i, block in enumerate(model.layers):
            if kept <= budget:
                break
            shard = parent / f"model-{i:03d}.safetensors"
            if i in high:
                # prepare_nested creates shape-only FP32 placeholders. Align
                # their floating types before the strict three-bit check.
                block.set_dtype(mx.bfloat16)
                install(block, shard, i)
                kept -= block.experts.released_bytes
            else:
                kept -= install_nested_stream(block, shard, path / f"grid-{i:03d}.safetensors", i)
            count += 1
        if kept > budget:
            raise ValueError(f"Shared weights require at least {kept / 2**30:.2f} GiB")
    return model, cfg, parent, count, kept


def load_tier(path):
    model, cfg, parent, _, _ = prepare(path)
    own_shard(model, parent, -1)
    for i in range(len(model.layers)):
        if i in cfg["nq_high_layers"]:
            own_shard(model, parent, i)
        else:
            nested_layer(model, path, i)
    return model, cfg
