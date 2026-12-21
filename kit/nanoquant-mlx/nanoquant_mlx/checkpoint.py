"""Local checkpoints only. On disk, bit 1 means negative, as in Samsung's packer."""
import json
from pathlib import Path
import shutil
import time

import mlx.core as mx
import numpy as np

from .solver import factorize, rank_for

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pack(x):
    neg = np.asarray(x < 0)
    padded = np.pad(neg, ((0, 0), (0, -neg.shape[1] % 32)))
    return mx.array(np.packbits(padded, axis=1, bitorder="little").view("<u4"))


def read_state(path):
    path = Path(path)
    if path.suffix == ".pt":
        import torch
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        return {k: mx.array((v.float() if v.dtype == torch.bfloat16 else v).numpy())
                for k, v in state.items()}
    data = {}
    for file in sorted(path.glob("model*.safetensors")) if path.is_dir() else [path]:
        part = mx.load(str(file))
        if data.keys() & part.keys():
            raise ValueError("Duplicate tensor in checkpoint")
        data.update(part)
    if not data:
        raise ValueError(f"No model tensors at {path}")
    return data


def import_factors(state):
    """Translate upstream packed state dict into MLX tensors and layer metadata."""
    layers = {}
    for key in sorted(state):
        if not key.endswith(".V_packed"):
            continue
        name = key.removesuffix(".V_packed")
        dims = {}
        for side in ("U", "V"):
            root = name + "." + side
            if root + "_shape" not in state or root + "_packed" not in state:
                raise ValueError(f"Incomplete factor {root}")
            rows, cols = state.pop(root + "_shape").tolist()
            words = state.pop(root + "_packed")
            if (min(rows, cols) < 1 or words.dtype not in (mx.int32, mx.uint32)
                    or words.shape != (rows, (cols + 31) // 32)):
                raise ValueError(f"Invalid packed tensor {root}")
            state[root] = words.astype(mx.uint32)
            dims[side] = (rows, cols)
        out, rank = dims["U"]
        r, inp = dims["V"]
        if rank != r:
            raise ValueError(f"Inconsistent ranks for {name}")
        for field, width in (("scale_pre", inp), ("scale_post", out), ("scale_mid", r), ("bias", out)):
            k = name + "." + field
            if k not in state and field in ("scale_mid", "bias"):
                continue
            if k not in state or state[k].size != width:
                raise ValueError(f"Missing or invalid vector {k}")
            state[k] = state[k].reshape(width).astype(mx.float16)
        layers[name] = [rank, name + ".scale_mid" in state]
    if not layers or any(k.endswith("_packed") for k in state):
        raise ValueError("Expected paired Samsung U_packed and V_packed tensors")
    return layers


def build(base, dest, *, checkpoint=None, bits=2., steps=32, blocks=None,
          seed=0, calibration=None, baseline=False, affine_bits=4, group_size=64):
    base, dest = Path(base), Path(dest)
    if dest.exists():
        raise ValueError(f"Choose a new output directory, {dest} exists")
    config = json.loads((base / "config.json").read_text())
    if config.get("quantization") or config.get("quantization_config"):
        raise ValueError("Use an unquantized base configuration")
    if config["model_type"] not in ("qwen2", "qwen3", "llama", "gemma2", "gemma3_text", "gemma4_text"):
        raise ValueError("Expected a supported text-only transformer")
    if blocks is not None and not 0 < blocks <= config["num_hidden_layers"]:
        raise ValueError("Invalid block count")
    if not 0.1 <= bits <= 8:
        raise ValueError("Invalid projection bit budget")
    if affine_bits not in (2, 3, 4, 8) or group_size not in (32, 64, 128):
        raise ValueError("Unsupported affine quantization parameters")
    mx.random.seed(seed)
    start = time.monotonic()
    stats = {}
    if calibration:
        from .calibration import collect
        stats = collect(base, Path(calibration).read_text(), blocks)
    state = read_state(checkpoint or base)
    layers = import_factors(state) if checkpoint else {}
    sizes = [0, 0]
    affine = {}
    for key in sorted(state):
        w = state[key]
        if w.ndim != 2 or not key.endswith(".weight"):
            if w.dtype == mx.bfloat16:
                state[key] = w.astype(mx.float16)
            continue
        name = key[:-7]
        projection = name.endswith(PROJECTIONS) and ".layers." in name
        if not projection and name not in ("model.embed_tokens", "lm_head"):
            continue
        if not mx.issubdtype(w.dtype, mx.floating):
            raise ValueError(f"Expected floating weights for {key}")
        if projection and not checkpoint and not baseline and (
                blocks is None or int(name.split(".layers.")[1].split(".")[0]) < blocks):
            rank = rank_for(*w.shape, bits)
            u, v, pre, post = factorize(w, rank, steps, *stats.get(name, ()))
            state.pop(key)
            parts = dict(U=pack(u), V=pack(v), scale_pre=pre, scale_post=post)
            for field, tensor in parts.items():
                state[name + "." + field] = tensor
            layers[name] = [rank, False]
            sizes[0] += sum(x.nbytes for x in parts.values())
            sizes[1] += w.size
            if len(layers) % 7 == 0:
                print(f"{len(layers)} projections in {time.monotonic()-start:.1f}s", flush=True)
        elif w.shape[-1] % 64 == 0 or (baseline and projection):
            # Hold the embedding and output head constant across comparisons.
            width, group = (affine_bits, group_size) if baseline and projection else (4,64)
            if w.shape[-1] % group:
                raise ValueError(f"{name} input width must be divisible by {group}")
            if (width, group) != (4,64):
                affine[name] = dict(bits=width, group_size=group, mode="affine")
            q, scales, biases = mx.quantize(w.astype(mx.float16), group_size=group, bits=width)
            mx.eval(q, scales, biases)
            state[key], state[name + ".scales"], state[name + ".biases"] = q, scales, biases
    if not baseline and not layers:
        raise ValueError("No matching projections")
    config["quantization"] = dict(bits=4, group_size=64, mode="affine")
    config["quantization"].update(affine)
    if layers:
        config["nanoquant"] = dict(version=1, layers=layers, source="import" if checkpoint else "lb_admm")
    dest.mkdir(parents=True)
    for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
        if (base / name).is_file():
            shutil.copyfile(base / name, dest / name)
    mx.save_safetensors(str(dest / "model.safetensors"), state)
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    report = dict(seconds=time.monotonic()-start, projections=len(layers),
                  weight_bytes=(dest / "model.safetensors").stat().st_size,
                  device=mx.device_info()["device_name"])
    if baseline:
        report.update(affine_bits=affine_bits, group_size=group_size)
    if sizes[1]:
        report.update(steps=steps, seed=seed, requested_bits=bits,
                      effective_projection_bits=8*sizes[0]/sizes[1], calibrated=bool(stats))
    (dest / "build.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
