"""Recheck a local checkpoint against its original build and tokenizer receipts.

This checks accidental changes, including truncation and a wrong parent.
A build file stored next to the weights cannot authenticate a third party.
"""

import hashlib
import json

from nanoquant_mlx.mac.assets import manifest, verify


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(folder, *, inventory_size=None):
    config = read(folder / "config.json")
    if folder.name == "gemma12-4bit":
        pinned = manifest("12b")
        for name, (size, checksum) in pinned["files"].items():
            verify(folder / name, size, checksum)
        files = {
            name: entry for name, entry in pinned["files"].items() if name.endswith(".safetensors")
        }
        payload = sum(v[0] for v in files.values())
        if {p.name for p in folder.glob("model*.safetensors")} != set(files):
            raise ValueError("Unexpected weight shard")
        if inventory_size is not None and payload != inventory_size:
            raise ValueError("Wrong 12B size")
        return dict(
            name=folder.name,
            shards=len(files),
            weight_bytes=payload,
            stored_bytes=payload,
            source=pinned["revision"],
        )
    meta = read(folder / "build.json")
    sparse = bool(config.get("enable_moe_block"))
    source = manifest("26b" if sparse else "31b")
    for key in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        verify(folder / key, *source["files"][key])
    if (
        config.get("model_type") != "gemma4_text"
        or not config.get("nq_mapped")
        or len(meta["blocks"]) != (30 if sparse else 60)
        or config["num_hidden_layers"] != len(meta["blocks"])
    ):
        raise ValueError("Checkpoint has incompatible layer count or type")
    shards = 0
    if config.get("nq_nested"):
        base = folder.parent / "gemma26-sparse"
        if (
            not sparse
            or folder.name == base.name
            or meta["parent"] != base.name
            or sha256(base / "build.json") != meta["parent_build_sha256"]
        ):
            raise ValueError("Mismatched Sparse checkpoint")
        parent = check(base)
        if meta["parent_weight_bytes"] != parent["weight_bytes"]:
            raise ValueError("Incorrect base weight count")
        payload = parent["weight_bytes"]
        stored = parent["stored_bytes"]
        shards = parent["shards"]
        high = config.get("nq_high_layers", [])
        if (
            high != meta.get("high_layers", [])
            or not isinstance(high, list)
            or any(type(x) != int or not 0 <= x < len(meta["blocks"]) for x in high)
            or high != sorted(set(high))
        ):
            raise ValueError("Invalid layer selection")
        for i, row in enumerate(meta["blocks"]):
            if row["index"] != i or row["savings"] <= 0:
                raise ValueError("Grid order or size changed")
            verify(folder / f"grid-{i:03d}.safetensors", row["bytes"], row["sha256"])
            shards += 1
            stored += row["bytes"]
            if i not in high:
                payload -= row["savings"]
            for p in ("gate_proj", "up_proj", "down_proj"):
                q = config["quantization"][f"model.layers.{i}.experts.switch_glu.{p}"]
                if q["bits"] != (3 if i in high else 2) or q["group_size"] != (
                    64 if p == "down_proj" else 128
                ):
                    raise ValueError("Layer precision differs from the selected grids")
        if "nq_high_experts" in config:
            from nanoquant_mlx.expert_choice import precision_cost

            if high or config["nq_high_experts"] != meta["high_experts"]:
                raise ValueError("Inconsistent expert selection")
            payload = parent["weight_bytes"] - precision_cost(
                meta["blocks"], config["num_experts"], meta["high_experts"]
            )
        if (
            stored != meta["combined_storage_bytes"]
            or stored - parent["stored_bytes"] != meta["tables_bytes"]
        ):
            raise ValueError("Nested folder size mismatch")
    else:
        lookup = read(folder / "model.safetensors.index.json")
        embedding = meta["settings"]["embedding"]
        if embedding["source"] != source["revision"]:
            raise ValueError("Unknown source revision")
        entries = {"model-embed.safetensors": embedding}
        for i, row in enumerate(meta["blocks"]):
            if row["index"] != i:
                raise ValueError("Wrong layer order")
            entries[f"model-{i:03d}.safetensors"] = row
        if set(lookup["weight_map"].values()) != set(entries) or {
            f.name for f in folder.glob("model*.safetensors")
        } != set(entries):
            raise ValueError("Unexpected or missing shard")
        payload = 0
        for name, info in entries.items():
            size = info.get("bytes", info.get("weight_bytes"))
            verify(folder / name, size, info["sha256"])
            payload += size
            shards += 1
        if payload != lookup["metadata"]["total_size"]:
            raise ValueError("Incorrect total in index")
        stored = payload
    if payload != meta["weight_bytes"] or (
        inventory_size is not None and payload != inventory_size
    ):
        raise ValueError("Checkpoint weight count changed")
    from nanoquant_mlx.mac.policy import profiles

    routing = profiles(folder, config)
    return dict(
        name=folder.name,
        shards=shards,
        source=source["revision"],
        weight_bytes=payload,
        stored_bytes=stored,
        **({"routing_policies": routing} if routing else {}),
    )
