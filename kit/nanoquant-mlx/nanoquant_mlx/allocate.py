"""Allocate a fixed storage budget using measured, isolated block errors."""
import hashlib
import json
from pathlib import Path
import shutil
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .checkpoint import pack
from .runtime import NanoQuantLinear, load, unpack


def choose(options, reserve=0, unit=1024):
    """Multiple-choice knapsack with conservative rounding of byte differences.

    Each row contains (byte delta from unchanged, cost) choices. Pick exactly
    one per row. Each local delta rounds *up*, even for negative savings.
    """
    shifts = [[-(-size // unit) for size, _ in row] for row in options]
    floor = [min(row) for row in shifts]
    capacity = -sum(floor) - (reserve + unit - 1)//unit
    if capacity < 0:
        raise ValueError("Insufficient savings to meet the requested budget")
    costs = np.full(capacity+1, np.inf)
    costs[0] = 0.
    history = []
    for row, offsets, lo in zip(options, shifts, floor):
        nxt = np.full_like(costs, np.inf)
        index = np.zeros(len(costs), dtype=np.int16)
        for j, ((_, loss), offset) in enumerate(zip(row, offsets)):
            delta = offset-lo
            if delta > capacity:
                continue
            new = costs[:len(costs)-delta] + loss
            better = new < nxt[delta:]
            nxt[delta:][better] = new[better]
            index[delta:][better] = j
        history.append(index)
        costs = nxt
    remaining = int(np.argmin(costs))
    if not np.isfinite(costs[remaining]):
        raise ValueError("No finite candidate found")
    result = []
    for row, offsets, lo in zip(reversed(history), reversed(shifts), reversed(floor)):
        j = int(row[remaining])
        result.append(j)
        remaining -= offsets[j]-lo
    return result[::-1]


def layer_bytes(layer):
    return sum(t.nbytes for _, t in tree_flatten(layer.parameters()))


def shrink(layer, keep):
    """Remove selected rank coordinates, preserving paired U columns and V rows."""
    n = len(keep)
    out, rank = layer.U.shape[0], layer.V.shape[0]
    result = NanoQuantLinear(layer.scale_pre.size, out, n, "bias" in layer, "scale_mid" in layer)
    result.U = pack(unpack(layer.U, rank)[:, keep])
    result.V = layer.V[keep]
    result.scale_pre, result.scale_post = layer.scale_pre, layer.scale_post
    if "bias" in layer:
        result.bias = layer.bias
    if "scale_mid" in layer:
        result.scale_mid = layer.scale_mid[keep]
    return result


class Capture(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def __call__(self, x):
        self.inputs = x
        return self.layer(x)


def candidates(packed, original, inputs):
    rank = packed.V.shape[0]
    yield "keep", packed
    # All binary columns of U have the same scaled norm. Intermediate
    # energy therefore measures each rank-one term's output energy.
    hidden = (inputs * packed.scale_pre) @ unpack(packed.V, inputs.shape[-1]).T
    if "scale_mid" in packed:
        hidden = hidden * packed.scale_mid
    order = mx.argsort(-mx.mean(mx.square(hidden), axis=(0, 1)))
    for n in sorted({int(rank*f)//32*32 for f in (.75, .875)}, reverse=True):
        if 0 < n < rank:
            yield f"rank-{n}", shrink(packed, mx.sort(order[:n]))
    yield "affine4", original.to_quantized(group_size=64, bits=4)


def allocate(base, source, dest, calibration, samples=4, chunk=128, bits=None):
    """Upgrade sensitive projections with bytes saved by trimming others."""
    base, source, dest = map(Path, (base, source, dest))
    if dest.exists():
        raise FileExistsError(dest)
    if samples < 1 or chunk < 1:
        raise ValueError("Expected positive samples and chunk length")
    if bits is not None and not 0 < bits <= 4.5:
        raise ValueError("Expected a projection bit budget in (0, 4.5]")
    start = time.monotonic()
    teacher, tok = load(base)
    student, student_tok = load(source, backend="reference")
    config = json.loads((source/"config.json").read_text())
    if (config["model_type"] not in ("qwen2", "llama") or teacher.args != student.args
            or tok.get_vocab() != student_tok.get_vocab()):
        raise ValueError("Expected matching Qwen2 or Llama models and tokenizers")
    spec = config["nanoquant"]["layers"]
    teacher.set_dtype(mx.float16)
    text = Path(calibration).read_text()
    ids = tok.encode(text)
    if not ids:
        raise ValueError("Empty calibration text")
    width = min(chunk, len(ids))
    starts = np.linspace(0, len(ids)-width, min(samples, len(ids)//width), dtype=int)
    seq = mx.array([ids[i:i+width] for i in starts])
    x = teacher.model.embed_tokens(seq)
    rows, records = [], []
    for i, (t, s) in enumerate(zip(teacher.layers, student.layers, strict=True)):
        submodules = dict(t.named_modules())
        inputs = {}
        for name, layer in s.named_modules():
            if isinstance(layer, NanoQuantLinear):
                parent, key = name.rsplit(".", 1)
                inputs[name] = Capture(submodules[name])
                submodules[parent][key] = inputs[name]
        target = t(x, mask="causal")
        mx.eval(target)
        for name in inputs:
            parent, key = name.rsplit(".", 1)
            submodules[parent][key] = submodules[name]
        residual = mx.mean(mx.square((target-x).astype(mx.float32))).item()
        for name, layer in s.named_modules():
            if name not in inputs:
                continue
            parent, key = name.rsplit(".", 1)
            full = f"model.layers.{i}.{name}"
            group, metrics = [], []
            for label, choice in candidates(layer, submodules[name], inputs[name].inputs):
                submodules[parent][key] = choice
                prediction = t(x, mask="causal")
                error = mx.mean(mx.square(prediction.astype(mx.float32)-target.astype(mx.float32)))
                score = error.item()/max(1e-12, residual)
                delta = layer_bytes(choice)-layer_bytes(layer)
                group.append(choice)
                metrics.append(dict(option=label, delta=delta, error=score))
                submodules[parent][key] = submodules[name]
            rows.append((dict(s.named_modules())[parent], key, group))
            records.append(dict(name=full, options=metrics))
        x = target
    if not rows:
        raise ValueError("No packed projections found")
    options = [[(c["delta"], c["error"]) for c in row["options"]] for row in records]
    budget = source_bytes = sum(f.stat().st_size for f in source.glob("model*.safetensors"))
    if bits is not None:
        n = sum(g[0].scale_pre.size * g[0].scale_post.size for _, _, g in rows)
        original = sum(layer_bytes(g[0]) - (g[0].bias.nbytes if "bias" in g[0] else 0)
                       for _, _, g in rows)
        budget += int(n * bits / 8) - original
    # Leave headroom for different safetensors key counts and offsets.
    selected = choose(options, reserve=min(65536, source_bytes//4096)+source_bytes-budget)
    parameters = packed_bytes = 0
    for record, (owner, key, group), j in zip(records, rows, selected):
        layer = group[j]
        owner[key] = layer
        parameters += group[0].scale_pre.size * group[0].scale_post.size
        packed_bytes += layer_bytes(layer) - (layer.bias.nbytes if "bias" in layer else 0)
        record["selected"] = record["options"][j]["option"]
        if isinstance(layer, NanoQuantLinear):
            spec[record["name"]][0] = layer.V.shape[0]
        else:
            del spec[record["name"]]
    dest.mkdir(parents=True)
    for file in source.iterdir():
        if file.suffix in (".json",".model",".txt",".jinja") and not file.name.endswith(".index.json"):
            shutil.copyfile(file,dest/file.name)
    (dest/"config.json").write_text(json.dumps(config, indent=2))
    student.save_weights(str(dest/"model.safetensors"))
    weight_bytes = (dest/"model.safetensors").stat().st_size
    if weight_bytes > budget:
        raise ValueError("Serialized output exceeds requested byte budget")
    (dest/"allocation.json").write_text(json.dumps(records, indent=2))
    report = json.loads((source/"build.json").read_text())
    report.update(weight_bytes=weight_bytes, projections=len(spec),
                  effective_projection_bits=8*packed_bytes/parameters,
                  allocation=dict(source=source.name, budget=budget, bits=bits, chunk=chunk, samples=len(starts),
                      upgraded=sum(r["selected"]=="affine4" for r in records),
                      reduced=sum(r["selected"].startswith("rank-") for r in records),
                      seconds=time.monotonic()-start,
                      corpus_sha256=hashlib.sha256(text.encode()).hexdigest()))
    (dest/"build.json").write_text(json.dumps(report, indent=2))
    print(report["allocation"], weight_bytes, flush=True)
