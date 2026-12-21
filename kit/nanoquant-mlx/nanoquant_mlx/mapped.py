"""Page-backed MLX safetensors for large Apple silicon decoders.

We use a private copy-on-write mapping so the model file cannot be modified by
an in-place operation. Mapping a checkpoint does not guarantee it fits in RAM.
"""

from contextlib import contextmanager
import json
import math
import mmap
from pathlib import Path
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from .runtime import classes

_TYPES = {
    "U8": (mx.uint8, 1),
    "U32": (mx.uint32, 4),
    "I32": (mx.int32, 4),
    "F16": (mx.float16, 2),
    "BF16": (mx.bfloat16, 2),
    "F32": (mx.float32, 4),
}


def _load_buffer(path, *, owned=False, limit=None):
    """Perform the host I/O. No MLX calls, suitable for one-layer read-ahead."""
    path = Path(path)
    with safe_open(path, framework="numpy") as file:
        # Validate the complete header, tensor lengths and extents before mapping.
        keys = file.keys()
    total = path.stat().st_size
    if limit is not None and total > limit:
        raise ValueError("Shard exceeds the read-ahead limit")
    with path.open("rb") as f:
        offset = struct.unpack("<Q", f.read(8))[0]
        if offset > min(total - 8, 64 << 20):
            raise ValueError("Invalid safetensors header length")
        desc = json.loads(f.read(offset))
    offset += 8
    # Use a wider base element for embeddings >2 GiB. MLX dimensions are int32.
    size = 1 if total < 2**31 else 2 if total < 2**32 else 4
    if total % size or offset % size or total // size >= 2**31:
        raise ValueError("Repack large unaligned shards into smaller safetensors")
    storage = {1: np.uint8, 2: np.uint16, 4: np.uint32}[size]
    if owned:
        # A GPU accessing a private file mapping can generate a second, wired
        # copy alongside the filesystem cache. For retained blocks, read once
        # directly into a page-aligned anonymous allocation instead.
        import fcntl

        buf = mmap.mmap(-1, total)
        with path.open("rb", buffering=0) as f:
            if hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
            done = 0
            while done < total:
                got = f.readinto(memoryview(buf)[done : min(done + (256 << 20), total)])
                if not got:
                    raise IOError(f"Short read in {path}")
                done += got
        raw = np.frombuffer(buf, dtype=storage)
    else:
        raw = np.memmap(path, dtype=storage, mode="c")
    return keys, desc, offset, size, raw


def _views(buffer):
    keys, desc, offset, size, raw = buffer
    data = mx.asarray(raw, copy=False)
    result = {}
    for k in keys:
        field = desc[k]
        dtype, width = _TYPES[field["dtype"]]
        a, b = field["data_offsets"]
        if a % size or b % size or b - a != width * math.prod(field["shape"]):
            raise ValueError(f"Invalid or misaligned tensor {k}")
        view = data[(offset + a) // size : (offset + b) // size]
        result[k] = mx.view(view, dtype).reshape(field["shape"])
    mx.eval(result)
    return result


def mapped_file(path, *, owned=False):
    """Return a dictionary of typed MLX views on a single local shard."""
    return _views(_load_buffer(path, owned=owned))


def write_shard(path, state):
    """Emit ordinary safetensors aligned for typed zero-copy views on Apple."""
    desc = {"__metadata__": {"format": "mlx"}}
    names = {v[0]: (k, v[1]) for k, v in _TYPES.items()}
    offset = 0
    # Put scalar layer gains last, keeping every matrix naturally aligned.
    order = sorted(state, key=lambda name: (-(state[name].nbytes % 16 == 0), name))
    mx.eval(state)
    for k in order:
        a = state[k]
        dtype, width = names[a.dtype]
        if offset % width or k == "__metadata__":
            raise ValueError(f"Invalid tensor alignment or name {k}")
        desc[k] = dict(dtype=dtype, shape=list(a.shape), data_offsets=[offset, offset + a.nbytes])
        offset += a.nbytes
    header = json.dumps(desc, separators=(",", ":")).encode()
    header += b" " * (-(8 + len(header)) % 16384)
    with Path(path).open("xb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        for k in order:
            a = state[k]
            # NumPy has no native BF16. Preserve its bit pattern exactly.
            if a.dtype == mx.bfloat16:
                a = mx.view(a, mx.uint16)
            np.asarray(a).tofile(out)
        if out.tell() != offset + 8 + len(header):
            raise IOError("Unexpected file length")


def _schema(path):
    """Validate a safetensors header without mapping its payload into MLX.

    Shape-only broadcast views occupy one scalar per parameter. The owned
    loader must install each shard or a streaming wrapper before using it.
    """
    with safe_open(path, framework="numpy") as file:
        result = {}
        for k in file.keys():
            item = file.get_slice(k)
            dtype = item.get_dtype()
            if dtype not in _TYPES or not item.get_shape() or min(item.get_shape()) <= 0:
                raise ValueError(f"Unsupported tensor in {path.name}: {k}")
            result[k] = mx.broadcast_to(mx.zeros((), _TYPES[dtype][0]), tuple(item.get_shape()))
        return result


def load_mapped(path, *, _defer=False):
    """Build the known text-only Gemma architecture without a second weight copy."""
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("model_type") != "gemma4_text" or cfg.get("model_file") or "nanoquant" in cfg:
        raise ValueError("Expected a text-only, mixed-affine Gemma 4 decoder")
    if cfg.get("nq_projection_mix"):
        from .projection_mix import load

        return load(path)
    if cfg.get("nq_nested"):
        if "nq_high_experts" in cfg:
            from .mixed_experts import load_mixed

            return load_mixed(path)
        if cfg.get("nq_high_layers"):
            from .tiered import load_tier

            return load_tier(path)
        from .nested import load_nested

        return load_nested(path)
    quant = cfg["quantization"]
    model_class, args = classes(cfg)
    net = model_class(args.from_dict(cfg))
    weights = {}
    for file in sorted(path.glob("model*.safetensors")):
        shard = _schema(file) if _defer else mapped_file(file)
        if _defer:
            if file.name == "model-embed.safetensors":
                if any(not k.startswith(("model.norm.", "model.embed_tokens.")) for k in shard):
                    raise ValueError("Found a decoder tensor in the vocabulary shard")
            else:
                index = int(file.stem.removeprefix("model-"))
                if any(not k.startswith(f"model.layers.{index}.") for k in shard):
                    raise ValueError("Mismatched decoder shard")
        if weights.keys() & shard.keys():
            raise ValueError(f"Duplicate tensors in {file}")
        weights.update(shard)

    def predicate(name, layer):
        if not hasattr(layer, "to_quantized") or name + ".scales" not in weights:
            return False
        return quant.get(name, True)

    nn.quantize(
        net,
        bits=quant["bits"],
        group_size=quant["group_size"],
        mode=quant["mode"],
        class_predicate=predicate,
    )
    net.eval()
    net.load_weights(list(weights.items()), strict=True)
    if _defer:
        expected = {f"model-{i:03d}.safetensors" for i in range(len(net.layers))}
        expected.add("model-embed.safetensors")
        if {p.name for p in path.glob("model*.safetensors")} != expected:
            raise ValueError("Expected one Gemma file per layer plus the vocabulary shard")
    return net, cfg


class PagedLayer:
    """Release one decoder block after its Metal work has completed.

    Only for inference. Keep the quantized layer's operators and replace the
    numerical parameters for each call. The model file remains read-only. A
    layer never owns two populated copies and the OS may evict clean pages.
    """

    def __init__(self, block, path, index, loader=None):
        from mlx.utils import tree_flatten, tree_unflatten

        self.layer_type = block.layer_type
        self.block = block
        self.path = Path(path)
        self.shard_size = self.path.stat().st_size
        self.loader = loader
        self.bytes_read = 0
        self.calls = 0
        self.prefix = f"model.layers.{index}."
        self.names = [name for name, _ in tree_flatten(block.parameters())]
        self.blank = tree_unflatten([(k, mx.zeros((0,), mx.uint32)) for k in self.names])
        self.block.update(self.blank)

    def parameters(self):
        return {}

    def prefetch(self, worker, limit):
        if self.loader or self.shard_size > limit or self.path.stat().st_size != self.shard_size:
            return None
        return self, worker.submit(_load_buffer, self.path, owned=True, limit=limit)

    @contextmanager
    def materialized(self, ticket=None):
        """Keep one paged layer live for one or more bounded prompt chunks."""
        from mlx.utils import tree_unflatten

        # Keep streamed layers out of the filesystem cache too. Otherwise
        # a single pass can evict the resident suffix before it is used.
        if ticket is not None:
            if self is not ticket[0] or self.loader:
                raise ValueError("Incorrect prefetched layer")
            weights = _views(ticket[1].result())
        else:
            weights = self.loader() if self.loader else mapped_file(self.path, owned=True)
        self.calls += 1
        self.bytes_read += getattr(self.loader, "payload", self.shard_size)
        if len(weights) != len(self.names):
            raise ValueError("Unexpected tensors in paged block")
        self.block.update(tree_unflatten([(k, weights[self.prefix + k]) for k in self.names]))
        try:
            yield self.block
        finally:
            self.block.update(self.blank)

    def __call__(self, *args, **kwargs):
        with self.materialized() as block:
            result = block(*args, **kwargs)
            cache = kwargs.get("cache", args[2] if len(args) > 2 else None)
            mx.eval(result, cache.state if cache is not None else [])
            return result


def page_prefix(net, path, budget):
    """Keep the head and a suffix of the model resident within a byte budget.

    Returns the number of blocks paged and the byte size of the retained shards.
    All positions still run through every layer at exactly its original precision.
    """
    path = Path(path)
    if budget <= 0 or net.args.model_type != "gemma4_text" or net.args.num_kv_shared_layers:
        raise ValueError("Expected a positive budget and a Gemma 4 text model with independent KV")
    files = [path / f"model-{i:03d}.safetensors" for i in range(len(net.layers))]
    head = (path / "model-embed.safetensors").stat().st_size
    if budget < head:
        raise ValueError("Budget is smaller than the vocabulary")
    total = head + sum(f.stat().st_size for f in files)
    n = 0
    for i, f in enumerate(files):
        if total <= budget:
            break
        net.model.layers[i] = PagedLayer(net.layers[i], f, i)
        total -= f.stat().st_size
        n += 1
    return n, total


def own_shard(net, path, index):
    """Replace cold file views by directly read pages, one verified block at a time."""
    from mlx.utils import tree_unflatten

    path = Path(path)
    if index == -1:
        values = mapped_file(path / "model-embed.safetensors", owned=True)
        net.update(tree_unflatten(list(values.items())))
    else:
        prefix = f"model.layers.{index}."
        values = mapped_file(path / f"model-{index:03d}.safetensors", owned=True)
        net.layers[index].load_weights(
            [(k.removeprefix(prefix), v) for k, v in values.items()], strict=True
        )
