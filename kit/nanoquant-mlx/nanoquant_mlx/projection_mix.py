"""Select complete quantized projections from two existing dense checkpoints.

Each tensor and its scale/offset pair come from the same source. The selected
ranges are copied into private page-aligned allocations, so neither donor bank
needs to be kept in unified memory. Includes a per-layer paging mode.
"""

import fcntl
import hashlib
import json

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .expert_stream import _index, _static
from .mapped import own_shard, PagedLayer
from .runtime import classes

DONORS = ("gemma31-compact", "gemma31-balanced")


def read(file):
    return json.loads(file.read_text())


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class ProjectionReader:
    def __init__(self, path, index, high):
        self.prefix = f"model.layers.{index}."
        self.paths = [path.parent / name / f"model-{index:03d}.safetensors" for name in DONORS]
        base, fine = [_index(p, self.prefix) for p in self.paths]
        projected = {k.removesuffix(".scales") for k in base if k.endswith(".scales")}
        if (
            base.keys() != fine.keys()
            or not isinstance(high, list)
            or sorted(set(high)) != high
            or not set(high) <= projected
        ):
            raise ValueError("Incompatible projection sources")
        selected = {k + suffix for k in high for suffix in (".weight", ".scales", ".biases")}
        if not selected <= set(fine):
            raise ValueError("Missing projection weights")
        self.parts = [
            {k: s for k, s in base.items() if k not in selected},
            {k: fine[k] for k in selected},
        ]
        self.fields = {**self.parts[0], **self.parts[1]}
        self.payload = sum(v.size for v in self.fields.values())
        header = min(v.start for v in base.values())
        if header != min(v.start for v in fine.values()):
            raise ValueError("Unequal header sizes")
        self.shard_size = self.payload + header

    def validate(self, layer):
        params = dict(tree_flatten(layer.parameters()))
        if params.keys() != self.fields.keys() or any(
            v.shape != params[k].shape or v.dtype != params[k].dtype for k, v in self.fields.items()
        ):
            raise ValueError("Donor projection layout differs from selected operators")

    def __call__(self):
        values = {}
        for src, part in zip(self.paths, self.parts):
            if part:
                with src.open("rb", buffering=0) as f:
                    if hasattr(fcntl, "F_NOCACHE"):
                        fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
                    state = _static(f.fileno(), part, exclude=())
                values.update({self.prefix + k: v for k, v in state.items()})
        return values

    def assign(self, layer):
        layer.load_weights(
            [(k.removeprefix(self.prefix), v) for k, v in self().items()], strict=True
        )


def prepare(path, budget=None):
    cfg = read(path / "config.json")
    meta = read(path / "build.json")
    if (
        not cfg.get("nq_projection_mix")
        or cfg.get("enable_moe_block")
        or cfg.get("num_kv_shared_layers")
        or cfg.get("nq_nested")
        or cfg["model_type"] != "gemma4_text"
        or not cfg.get("nq_mapped")
        or cfg["num_hidden_layers"] != len(meta["blocks"])
    ):
        raise ValueError("Expected a dense Gemma projection mixture")
    if meta["sources"] != [digest(path.parent / p / "build.json") for p in DONORS]:
        raise ValueError("Donor manifests have changed")
    model_class, args = classes(cfg)
    net = model_class(args.from_dict(cfg))
    net.set_dtype(mx.bfloat16)
    quant = cfg["quantization"]

    def predicate(name, module):
        if name == "model.embed_tokens":
            return True
        return quant.get(name, False)

    nn.quantize(
        net,
        bits=quant["bits"],
        group_size=quant["group_size"],
        mode=quant["mode"],
        class_predicate=predicate,
    )
    net.eval()
    readers = []
    total = (path / "model-embed.safetensors").stat().st_size
    if budget is not None and total > budget:
        raise ValueError("Budget below vocabulary size")
    for i, row in enumerate(meta["blocks"]):
        loader = ProjectionReader(path, i, row["higher"])
        loader.validate(net.layers[i])
        if row["index"] != i or row["bytes"] != loader.shard_size:
            raise ValueError("Incorrect selected projection size")
        readers.append(loader)
        total += loader.shard_size
    if total != meta["weight_bytes"]:
        raise ValueError("Selected weight count is inconsistent")
    count = 0
    if budget is not None:
        for i, loader in enumerate(readers):
            if total <= budget:
                break
            streamed = PagedLayer(net.layers[i], loader.paths[0], i, loader=loader)
            streamed.shard_size = loader.shard_size
            net.model.layers[i] = streamed
            count += 1
            total -= loader.shard_size
    return net, cfg, readers, count, total


def load(path):
    net, cfg, readers, _, _ = prepare(path)
    own_shard(net, path, -1)
    for reader, layer in zip(readers, net.layers):
        reader.assign(layer)
    return net, cfg
