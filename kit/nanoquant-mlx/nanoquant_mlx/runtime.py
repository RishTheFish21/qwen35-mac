"""Packed MLX inference and an explicit unpacking path for numerical checks."""
import json
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
from mlx_lm.utils import _get_classes, load_model, load_tokenizer


def unpack(words, width, dtype=mx.float32):
    bits = (words[..., None] >> mx.arange(32, dtype=mx.uint32)) & 1
    bits = bits.reshape(words.shape[0], -1)[:, :width]
    return (1 - 2 * bits.astype(dtype)).astype(dtype)


def _sign_parameters(rows, width, dtype):
    group = next(g for g in (128, 64, 32) if width % g == 0)
    shape = (rows, width // group)
    # MLX affine codes decode as code*scale+bias. Here 0 -> +1, 1 -> -1.
    return mx.full(shape, -2, dtype), mx.ones(shape, dtype), group


class _SignTables:
    """Model-local constants. Keep them outside the trainable/saved tensor tree."""
    def __init__(self, layers, budget=8 << 20):
        self.entries = {}
        self.nbytes = 0
        arrays = []
        for layer in layers:
            for words, dtype in ((layer.V, layer.scale_pre.dtype), (layer.U, layer.scale_post.dtype)):
                key = (words.shape[0], words.shape[1]*32, dtype)
                if key in self.entries:
                    continue
                a, b, group = _sign_parameters(*key)
                size = a.nbytes + b.nbytes
                if self.nbytes + size <= budget:
                    self.entries[key] = (a, b, group)
                    self.nbytes += size
                    arrays.extend((a,b))
        if arrays:
            mx.eval(arrays)


def binary_linear(x, words, tables=None):
    """Evaluate x @ signs.T using the existing checkpoint layout, including tails."""
    width = 32 * words.shape[1]
    extra = width - x.shape[-1]
    if extra:
        if not 0 < extra < 32:
            raise ValueError("Invalid binary row width")
        x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, extra)])
    key = (words.shape[0], width, x.dtype)
    params = tables.entries.get(key) if tables is not None else None
    scales, biases, group = params or _sign_parameters(*key)
    return mx.quantized_matmul(x, words, scales, biases, bits=1, group_size=group)


class NanoQuantLinear(nn.Module):
    def __init__(self, inp, out, rank, bias=False, mid=False):
        super().__init__()
        self.packed = False
        self._sign_tables = None
        self.V = mx.zeros((rank, (inp + 31) // 32), mx.uint32)
        self.U = mx.zeros((out, (rank + 31) // 32), mx.uint32)
        self.scale_pre = mx.ones(inp)
        self.scale_post = mx.ones(out)
        if mid:
            self.scale_mid = mx.ones(rank)
        if bias:
            self.bias = mx.zeros(out)

    def __call__(self, x):
        def project(a, words):
            if self.packed:
                return binary_linear(a, words, self._sign_tables)
            return a @ unpack(words, a.shape[-1], a.dtype).T

        y = project(x * self.scale_pre, self.V)
        if "scale_mid" in self:
            y = y * self.scale_mid
        y = project(y, self.U) * self.scale_post
        return y + self.bias if "bias" in self else y


class SplitEmbedding(nn.Module):
    """Two packed tables, one tied vocabulary. Token IDs stay in their original order."""
    def __init__(self, size, width, prefix, suffix, high_bits=6, low_bits=3, group=128):
        super().__init__()
        if not (0 < prefix < suffix < size and group in (32,64,128) and width % group == 0):
            raise ValueError("Invalid embedding split")
        self.prefix, self.suffix = prefix, suffix
        self.high = nn.QuantizedEmbedding(size-suffix+prefix,width,group_size=group,bits=high_bits)
        self.low = nn.QuantizedEmbedding(suffix-prefix,width,group_size=group,bits=low_bits)

    def __call__(self, ids):
        middle = (ids >= self.prefix) & (ids < self.suffix)
        low_id = mx.where(middle,ids, self.prefix) - self.prefix
        high_id = mx.where(middle,0,mx.where(ids < self.prefix,ids,ids-self.suffix+self.prefix))
        return mx.where(middle[...,None],self.low(low_id),self.high(high_id))

    def as_linear(self, x):
        ends = self.high.as_linear(x)
        return mx.concatenate([ends[...,:self.prefix],self.low.as_linear(x),ends[...,self.prefix:]],axis=-1)


def classes(config):
    model_cls, args_cls = _get_classes(config)
    spec = config.get("nanoquant")
    if not spec:
        return model_cls, args_cls
    if spec["version"] != 1:
        raise ValueError("Unsupported NanoQuant format version")

    def factory(args):
        model = model_cls(args)
        if "split_embedding" in spec:
            if config["model_type"] != "qwen2" or not args.tie_word_embeddings:
                raise ValueError("Split vocabulary requires a tied Qwen2 head")
            model.model.embed_tokens = SplitEmbedding(args.vocab_size,args.hidden_size,
                                                       **spec["split_embedding"])
        modules = dict(model.named_modules())
        updates = []
        for name, (rank, mid) in spec["layers"].items():
            layer = modules.get(name)
            if not isinstance(layer, nn.Linear) or rank <= 0:
                raise ValueError(f"Invalid NanoQuant layer {name}")
            out, inp = layer.weight.shape
            updates.append((name, NanoQuantLinear(inp, out, rank, "bias" in layer, mid)))
        model.update_modules(tree_unflatten(updates))
        return model

    return factory, args_cls


def load(path, *, backend=None):
    path = Path(path)
    backend = backend or os.environ.get("NANOQUANT_BACKEND", "packed")
    if backend not in ("packed", "uncached", "reference"):
        raise ValueError("NANOQUANT_BACKEND must be packed, uncached or reference")
    if (path/"config.json").exists() and json.loads((path/"config.json").read_text()).get("nq_mapped"):
        if ((path/"model-embed.safetensors").is_file() or
                json.loads((path/"config.json").read_text()).get("nq_nested")):
            # Reuse the direct, staged loader even for Python callers. Avoid
            # touching the entire file-backed mapping on the first GPU step.
            from .mac.common import load as load_gemma
            memory=mx.device_info().get("memory_size",16<<30)
            budget=None if "NQ_HOT_GIB" in os.environ else int(memory*.36)
            model,tok,_=load_gemma(path,verbose=False,canonical=True,budget=budget)
            return model,tok
        from .mapped import load_mapped
        model, config = load_mapped(path)
    else:
        model, config = load_model(path, get_model_classes=classes)
    layers = [layer for layer in model.modules() if isinstance(layer, NanoQuantLinear)]
    tables = _SignTables(layers) if backend == "packed" and layers else None
    for layer in layers:
        layer.packed = backend != "reference"
        layer._sign_tables = tables
    return model, load_tokenizer(path, eos_token_ids=config.get("eos_token_id"))


def prompt_ids(tokenizer, messages):
    if tokenizer.has_chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    return tokenizer.encode("\n".join(m["content"] for m in messages))
