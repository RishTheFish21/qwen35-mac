"""Qwen4-35B lexical embeddings. Single sequence, unpadded text, MLX affine 4-bit."""
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np


def _multipliers(vocab, seed):
    # SplitMix64 sequence for PLE ordinal zero (Transformers 5.26 Qwen4MoE).
    mask = 2**64 - 1
    stride = 0x9E3779B97F4A7C15
    for i in range(3):
        v = (seed + (i + 2) * stride) & mask
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        yield 1 + 2 * ((v ^ (v >> 31)) % ((2**63 - 1) // (2 * vocab)))


def _prime_sizes(base):
    values = []
    while len(values) < 16:
        if all(base % d for d in range(2, math.isqrt(base) + 1)):
            values.append(base)
        base += 1
    return tuple(values)


@dataclass(frozen=True)
class Layout:
    vocab: int
    eos: int
    sizes: tuple
    multipliers: tuple

    @classmethod
    def from_config(cls, config):
        cfg = config["text_config"]
        expected = {"ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 2048,
                    "ple_layer_ids": [2], "model_type": "qwen4_moe_text"}
        if any(cfg.get(k) != v for k, v in expected.items()):
            raise ValueError("Unsupported Qwen4 lexical layout")
        vocab, eos, base = cfg["vocab_size"], cfg["eos_token_id"], cfg["ngram_vocab_size_base"]
        if isinstance(eos, list):
            eos = eos[0]
        if not 0 <= eos < vocab <= 2**31 or not 2 <= base <= 2**31:
            raise ValueError("Invalid vocabulary or EOS")
        return cls(vocab, eos, _prime_sizes(base), tuple(_multipliers(vocab, cfg.get("seed", 1234))))

    def indices(self, ids, history=()):
        """Return local row IDs per head and the next two-token state, without mutation."""
        tokens = np.asarray(ids)
        if tokens.ndim != 1 or len(history) > 2 or (tokens.size and tokens.dtype.kind not in "iu"):
            raise ValueError("Expected one sequence of integer token IDs")
        if any(not isinstance(i, (int, np.integer)) or not 0 <= i < self.vocab for i in history):
            raise ValueError("Invalid prefix")
        if tokens.size and (tokens.min() < 0 or tokens.max() >= self.vocab):
            raise ValueError("Token outside vocabulary")
        if not tokens.size:
            return np.empty((0, 16), dtype=np.int64), tuple(history)
        tail = (self.eos, self.eos, *history)[-2:]
        seq = np.concatenate((tail, tokens.astype(np.int64, copy=False)))
        # The predecessor of an EOS is still visible to the EOS itself.
        older = np.where(seq[1:-1] == self.eos, self.eos, seq[:-2])
        a, b, c = self.multipliers
        bigram = (seq[2:] * a) ^ (seq[1:-1] * b)
        trigram = bigram ^ (older * c)
        result = np.concatenate((bigram[:, None] % self.sizes[:8],
                                 trigram[:, None] % self.sizes[8:]), axis=1)
        return result, tuple(map(int, seq[-2:]))


@dataclass(frozen=True)
class Span:
    shard: str
    offset: int
    width: int

    def at(self, row):
        return self.shard, self.offset + row * self.width, self.width


def control_spans(config, inventory, layout):
    """Resolve the 48 MLX tensors, guarding against wrong shapes or quantization."""
    q = config["quantization"]
    if (q["bits"], q["group_size"], q["mode"]) != (4, 64, "affine"):
        raise ValueError("Expected 4-bit affine, group 64")
    banks = []
    for head, count in enumerate(layout.sizes):
        parts = []
        for key, dtype, cols, width in (("weight", "U32", 16, 64), ("scales", "BF16", 2, 4),
                                        ("biases", "BF16", 2, 4)):
            name = f"model.layers.1.ple.ple_embedding.ngram_embedding.{head}.{key}"
            field = inventory["tensors"][name]
            file = field["shard"]
            if (field["shape"] != [count, cols] or field["dtype"] != dtype
                    or field["size"] != width * count or field["offset"] < 0
                    or Path(file).name != file or not file.endswith(".safetensors")):
                raise ValueError(f"Invalid lexical tensor {name}")
            parts.append(Span(file, field["offset"], width))
        banks.append(tuple(parts))
    return tuple(banks)


class LocalRanges:
    """Open only the required local shards. Never map an entire embedding."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.files = {}
        self.stack = ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()
        self.files.clear()

    def __call__(self, shard, offset, width):
        if shard not in self.files:
            self.files[shard] = self.stack.enter_context((self.folder / shard).open("rb"))
        data = os.pread(self.files[shard].fileno(), width, offset)
        if len(data) != width:
            raise OSError("Truncated Qwen4 lexical row")
        return data


class LexicalRows:
    """Bound by entry count. Store immutable 72-byte payloads in a shared LRU."""
    def __init__(self, layout, banks, read, capacity=4096, chunk=128):
        if type(capacity) is not int or capacity < 0 or type(chunk) is not int or chunk < 1:
            raise ValueError("Invalid cache or chunk limit")
        self.layout, self.banks, self.read = layout, banks, read
        self.capacity, self.chunk = capacity, chunk
        self.cache = OrderedDict()
        self.hits = self.misses = self.requested = 0

    def gather(self, ids, history=()):
        if len(ids) > self.chunk:
            raise ValueError("Split lexical input at the configured chunk size")
        rows, state = self.layout.indices(ids, history)
        data = bytearray(72 * rows.size)
        pos = 0
        for token in rows:
            for head, row in enumerate(token):
                key = (head, int(row))
                if key in self.cache:
                    self.hits += 1
                    self.cache.move_to_end(key)
                    raw = self.cache[key]
                else:
                    self.misses += 1
                    parts = []
                    for span in self.banks[head]:
                        part = self.read(*span.at(key[1]))
                        self.requested += len(part)
                        if len(part) != span.width:
                            raise OSError("Incomplete lexical row")
                        parts.append(part)
                    raw = b"".join(parts)
                    if self.capacity:
                        if len(self.cache) == self.capacity:
                            self.cache.popitem(last=False)
                        self.cache[key] = raw
                data[pos:pos + 72] = raw
                pos += 72
        return np.frombuffer(data, dtype=np.uint8).reshape(len(rows), 16, 72), state

    def embed(self, ids, history=()):
        import mlx.core as mx

        packed, state = self.gather(ids, history)
        if not len(packed):
            return mx.zeros((1, 0, 2048), dtype=mx.bfloat16), state
        # One batched dequantization for all heads, preserving MLX affine arithmetic.
        raw = mx.array(packed.reshape(-1, 72))
        codes = mx.view(raw[:, :64], mx.uint32)
        scales = mx.view(raw[:, 64:68], mx.bfloat16)
        biases = mx.view(raw[:, 68:], mx.bfloat16)
        values = mx.dequantize(codes, scales, biases, group_size=64, bits=4)
        return values.reshape(1, len(packed), 2048), state


def packed_spans(layout):
    """Use one contiguous read per head instead of three disjoint reads."""
    return tuple((Span(f"head-{head:02d}.rows", 0, 72),) for head in range(len(layout.sizes)))


def pack_head(bank, count, read, output, chunk=16384):
    """Interleave one MLX head in bounded blocks, preserving every input bit."""
    if tuple(span.width for span in bank) != (64, 4, 4) or count < 1 or not 1 <= chunk <= 65536:
        raise ValueError("Invalid table or pack chunk")
    for start in range(0, count, chunk):
        n = min(chunk, count - start)
        rows = np.empty((n, 72), dtype=np.uint8)
        left = 0
        for span in bank:
            name, offset, width = span.at(start)
            part = read(name, offset, n * width)
            if len(part) != n * width:
                raise OSError("Truncated lexical tensor")
            rows[:, left:left+width] = np.frombuffer(part, dtype=np.uint8).reshape(n, width)
            left += width
        if output.write(memoryview(rows).cast("B")) != rows.nbytes:
            raise OSError("Incomplete interleaved output")
