"""Bounded row reads for the pinned Qwen4 text model. No GPU import required."""

from __future__ import annotations

import json
import math
import mmap
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .qwen4_rows import Layout, LexicalRows, control_spans

REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
PROJECT = "mlx-community/Qwen4-35B-A3B-4bit-text"
OPS = ("gate_proj", "up_proj", "down_proj")
PARTS = ("weight", "scales", "biases")
DTYPES = {"BF16": np.uint16, "F16": np.uint16, "F32": np.float32, "U32": np.uint32}
GIB = 1 << 30


def read_json(path):
    return json.loads(path.read_bytes())


def check_geometry(config):
    cfg = config["text_config"]
    expected = {
        "hidden_size": 2048,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "num_hidden_layers": 40,
        "head_dim": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "hc_lowrank": 256,
        "hc_count": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "output_gate_type": "sigmoid",
        "vocab_size": 248320,
    }
    for name, value in expected.items():
        if cfg.get(name) != value:
            raise ValueError(f"Unsupported Qwen4 {name}")
    if cfg["layer_types"] != (["linear_attention"] * 3 + ["full_attention"]) * 10:
        raise ValueError("Unexpected decoder order")
    layout = Layout.from_config(config)
    if layout.eos != 248044 or config["eos_token_id"] != [248046, 248044]:
        raise ValueError("Unexpected EOS convention")
    return layout


@dataclass(frozen=True)
class Field:
    file: str
    offset: int
    dtype: str
    shape: tuple[int, ...]

    @property
    def width(self):
        return math.prod(self.shape[1:]) * np.dtype(DTYPES[self.dtype]).itemsize

    @property
    def size(self):
        return self.shape[0] * self.width

    @classmethod
    def from_header(cls, item):
        value = cls(item["shard"], item["offset"], item["dtype"], tuple(item["shape"]))
        if (
            not re.fullmatch(r"model-\d{5}-of-00007\.safetensors", value.file)
            or value.offset < 8
            or not value.shape
            or min(value.shape) < 1
            or value.dtype not in DTYPES
            or value.size != item["size"]
        ):
            raise ValueError("Invalid Qwen4 tensor")
        return value


def read_exact(fd, buffer, offset):
    done = 0
    with memoryview(buffer).cast("B") as view:
        while done < len(view):
            n = os.preadv(fd, [view[done:]], offset + done)
            if not n:
                raise OSError(f"Short checkpoint read at {offset + done}")
            done += n


def anonymous(shape, dtype):
    size = math.prod(shape) * np.dtype(dtype).itemsize
    if not 0 < size < 1 << 31:
        raise ValueError("Unsafe staging allocation")
    return np.ndarray(shape, dtype=dtype, buffer=mmap.mmap(-1, size))


class Store:
    """Non-expert tensors and range descriptors for the 40 indexed banks."""

    def __init__(self, folder, *, workers=3, lexical_entries=4096, partial=False):
        self.folder = Path(folder)
        self.config = read_json(self.folder / "config.json")
        self.layout = check_geometry(self.config)
        inv = read_json(self.folder / "inventory.json")
        if (inv["repo"], inv["revision"]) != (PROJECT, REVISION):
            raise ValueError("Use the pinned Qwen4 35B text checkpoint")
        self.fields = {k: Field.from_header(v) for k, v in inv["tensors"].items()}
        self.pin = read_json(self.folder.parent / "control.json")
        if (self.pin["repo"], self.pin["revision"]) != (PROJECT, REVISION):
            raise ValueError("File list and Qwen4 snapshot disagree")
        self.files = {}
        self.stack = ExitStack()
        self.stats = Counter()
        if not partial:
            self.check_files()
        if not 1 <= workers <= 8:
            raise ValueError("Invalid I/O worker count")
        self.workers = workers
        self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        self.lexical = LexicalRows(
            self.layout,
            control_spans(self.config, inv, self.layout),
            self.read,
            capacity=lexical_entries,
        )

    def check_files(self):
        proof = read_json(self.folder / "verified.json")
        if (proof["repo"], proof["revision"]) != (PROJECT, REVISION):
            raise ValueError("Wrong Qwen4 verification receipt")
        for name in {f.file for f in self.fields.values()} | {
            "config.json",
            "tokenizer.json",
            "chat_template.jinja",
            "tokenizer_config.json",
        }:
            size = self.pin["files"][name]["size"]
            if (
                proof["files"].get(name) != self.pin["files"][name]["hash"]
                or (self.folder / name).stat().st_size != size
            ):
                raise ValueError(f"Unverified or truncated Qwen4 file {name}")
        for field in self.fields.values():
            if field.offset + field.size > self.pin["files"][field.file]["size"]:
                raise ValueError("Out-of-range tensor")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()
        self.files.clear()

    def fd(self, name):
        if name not in self.files:
            path = self.folder / name
            if path.name != name or not re.fullmatch(
                r"model-\d{5}-of-00007\.safetensors", name
            ):
                raise ValueError("Invalid data path")
            if path.stat().st_size != self.pin["files"][name]["size"]:
                raise ValueError(f"Incomplete Qwen4 shard {name}")
            self.files[name] = self.stack.enter_context(
                path.open("rb", buffering=0)
            ).fileno()
        return self.files[name]

    def read(self, name, start, size):
        data = os.pread(self.fd(name), size, start)
        if len(data) != size:
            raise OSError("Truncated Qwen4 data")
        return data

    def tensor(self, key):
        field = self.fields[key]
        if (
            field.size > 320 << 20
            or ".ngram_embedding." in key
            or ".switch_mlp." in key
        ):
            raise ValueError("Read this tensor by row")
        out = anonymous(field.shape, DTYPES[field.dtype])
        if getattr(self, "scan_once", False):
            from .qwen4_stream import tensor_once

            self.stats["static_padding"] += tensor_once(
                self.fd(field.file), out, field.offset
            )
        else:
            read_exact(self.fd(field.file), out, field.offset)
        self.stats["static_bytes"] += field.size
        return out, field.dtype

    def expert_fields(self, layer):
        prefix = f"model.layers.{layer}.mlp.switch_mlp."
        fields = []
        for op in OPS:
            rows, cols = (2048, 512) if op == "down_proj" else (512, 2048)
            for key in PARTS:
                f = self.fields[prefix + op + "." + key]
                code = key == "weight"
                if f.shape != (256, rows, cols // (8 if code else 64)) or f.dtype != (
                    "U32" if code else "BF16"
                ):
                    raise ValueError("Unexpected expert bank dimensions")
                fields.append(f)
        return tuple(fields)

    def read_fields(self, fields, buffers, pairs):
        # Sort by source ID for sequential reads. Contiguous source/destination
        # runs collapse into one read, including a complete layer scan.
        order = sorted(pairs)
        runs = []
        for src, dst in order:
            if (
                runs
                and src == runs[-1][0] + runs[-1][2]
                and dst == runs[-1][1] + runs[-1][2]
            ):
                runs[-1][2] += 1
            else:
                runs.append([src, dst, 1])
        if not runs:
            return
        handles = [self.fd(f.file) for f in fields]
        reader = read_exact
        if getattr(self, "scan_once", False) and len(order) >= 32:
            from .qwen4_stream import slide

            reader = slide

        def fill(j):
            f = fields[j]
            stride = f.width
            for src, dst, length in runs:
                reader(
                    handles[j], buffers[j][dst : dst + length], f.offset + stride * src
                )

        if len(order) > 1 and self.workers > 1:
            futures = [self.pool.submit(fill, j) for j in range(len(fields))]
            try:
                for task in futures:
                    task.result()
            finally:
                for task in futures:
                    if not task.done():
                        task.exception()
        else:
            for j in range(len(fields)):
                fill(j)
        self.stats["expert_bytes"] += len(order) * sum(f.width for f in fields)
        self.stats["calls"] += len(fields) * len(runs)


class Slots:
    """One persistent bank per layer. A batch never evicts its own active experts.

    Before another call, finish any GPU work reading this bank. A large prompt
    uses one temporary compact bank. Only the most useful rows survive.
    """

    def __init__(self, store, layer, capacity):
        self.store, self.layer = store, layer
        self.fields = store.expert_fields(layer)
        self.count = self.fields[0].shape[0]
        if not 0 <= capacity <= self.count:
            raise ValueError("Invalid expert cache size")
        self.capacity = capacity
        self.data = self.allocate(capacity) if capacity else []
        self.order = {}
        self.scores = np.zeros(self.count, dtype=np.float32)
        self.unit = sum(f.width for f in self.fields)
        self.bits = (4, 4, 4)

    def allocate(self, n):
        return [anonymous((n,) + f.shape[1:], DTYPES[f.dtype]) for f in self.fields]

    def take(self, routes):
        ids = np.asarray(routes)
        flat = ids.ravel()
        if (
            not flat.size
            or ids.dtype.kind not in "ui"
            or flat.max() >= self.count
            or flat.min() < 0
        ):
            raise ValueError("Bad router IDs")
        counts = np.bincount(flat.astype(np.int32, copy=False), minlength=self.count)
        active = np.flatnonzero(counts).tolist()
        stats = self.store.stats
        stats["unique"] += len(active)
        stats["hits"] += sum(k in self.order for k in active)
        self.scores *= 0.96 if flat.size <= 8 else 0.25
        self.scores += counts
        if len(active) > self.capacity:
            stats["overflow"] += 1
            bank = self.allocate(len(active))
            index = {k: i for i, k in enumerate(active)}
            present = [k for k in active if k in self.order]
            missing = [(k, index[k]) for k in active if k not in self.order]
            self.store.read_fields(self.fields, bank, missing)
            for key in present:
                for a, b in zip(bank, self.data, strict=True):
                    a[index[key]] = b[self.order[key]]
            keep = sorted(active, key=lambda k: -self.scores[k])[: self.capacity]
            self.order.clear()
            for slot, key in enumerate(keep):
                for a, b in zip(self.data, bank, strict=True):
                    a[slot] = b[index[key]]
                self.order[key] = slot
        else:
            bank = self.data
            missing = [k for k in active if k not in self.order]
            if missing:
                free = self.capacity - len(self.order)
                chosen = list(
                    range(len(self.order), len(self.order) + min(len(missing), free))
                )
                evict = []
                if len(missing) > free:
                    evict = sorted(
                        (k for k in self.order if not counts[k]),
                        key=self.scores.__getitem__,
                    )[: len(missing) - free]
                    chosen.extend(self.order[k] for k in evict)
                pairs = list(zip(missing, chosen, strict=True))
                try:
                    self.store.read_fields(self.fields, bank, pairs)
                except BaseException:
                    self.order.clear()
                    raise
                for k in evict:
                    del self.order[k]
                self.order.update(pairs)
            index = self.order
        remap = np.zeros(self.count, dtype=np.int32)
        for k in active:
            remap[k] = index[k]
        return bank, remap[ids]


class RankedSlots(Slots):
    """Transfer the Phase 1 causal admission rule to a persistent Qwen bank.

    An active row can lose its slot before it is used. In that case, or if
    a miss is not admitted, construct a transient eight-row working set.
    """

    def __init__(self, store, layer, capacity, *, prior, gain, decay):
        super().__init__(store, layer, capacity)
        self.prior = np.asarray(prior, dtype=np.int64)
        if (
            self.prior.shape != (self.count,)
            or self.prior.sum() <= 0
            or self.prior.min() < 0
        ):
            raise ValueError("Invalid routing prior")
        self.gain = gain
        self.decay = decay
        self.policy = None
        self.full = capacity == self.count
        if self.full:
            self.store.read_fields(
                self.fields, self.data, [(i, i) for i in range(self.count)]
            )
            self.order = {i: i for i in range(self.count)}

    def _compact(self, active, missing, keep):
        index = {k: j for j, k in enumerate(active)}
        data = self.allocate(len(index))
        self.store.read_fields(self.fields, data, [(k, index[k]) for k in missing])
        for k in active:
            if k in self.order:
                for dest, src in zip(data, self.data, strict=True):
                    dest[index[k]] = src[self.order[k]]
        retained = {k: self.order[k] for k in keep if k in self.order}
        available = iter(sorted(set(range(self.capacity)) - set(retained.values())))
        for key in keep:
            if key not in retained:
                slot = next(available)
                for dest, src in zip(self.data, data, strict=True):
                    dest[slot] = src[index[key]]
                retained[key] = slot
        self.order = retained
        return data, index

    def take(self, routes):
        from .expert_choice import Reuse, from_prompt

        if not self.capacity or self.full:
            return super().take(routes)
        ids = np.asarray(routes)
        if (
            ids.ndim < 2
            or not ids.size
            or ids.dtype.kind not in "ui"
            or ids.min() < 0
            or ids.max() >= self.count
        ):
            raise ValueError("Invalid routes for causal admission")
        active = sorted(set(ids.ravel().tolist()))
        stats = self.store.stats
        stats["unique"] += len(active)
        stats["hits"] += sum(k in self.order for k in active)
        try:
            if self.policy is None or ids.size > ids.shape[-1]:
                keep = from_prompt(self.prior, ids, self.capacity, 4)
                union = sorted(set(active).union(keep))
                cold = [k for k in union if k not in self.order]
                data, index = self._compact(union, cold, keep)
                self.policy = Reuse(
                    self.prior, keep, 4, self.gain, 0, self.decay, decay_prompt=True
                )
                self.policy.begin(ids, keep)
            else:
                cold = [k for k in active if k not in self.order]
                swaps = self.policy.observe(active, cold)
                stats["swaps"] += len(swaps)
                if len(swaps) == len(cold) and all(
                    old not in active for old, _ in swaps
                ):
                    pairs = [(new, self.order[old]) for old, new in swaps]
                    self.store.read_fields(self.fields, self.data, pairs)
                    for old, _ in swaps:
                        del self.order[old]
                    self.order.update(pairs)
                    data, index = self.data, self.order
                else:
                    stats["transient"] += 1
                    data, index = self._compact(
                        active, cold, sorted(self.policy.resident)
                    )
        except BaseException:
            self.policy = None
            self.order.clear()
            raise
        local = np.zeros(self.count, dtype=np.int32)
        for k in active:
            local[k] = index[k]
        return data, local[ids]


def placement(folder, policy, max_slots=66):
    """Validate a local 4-bit planner result before any GPU buffers are created."""
    if policy not in ("baseline", "best"):
        raise ValueError("Unknown Qwen4 plan")
    path = Path(folder).parent / "placement.json"
    result = read_json(path)
    arm = result.get(policy)
    if not isinstance(arm, dict) or result.get("revision") != REVISION:
        raise ValueError("No matching placement result available")
    rows, rule = arm["rows"], arm["rule"]
    if (
        not isinstance(rows, list)
        or len(rows) != 40
        or any(type(k) is not int or not 0 <= k <= 256 for k in rows)
        or sum(rows) != 2640
        or sum(rows) > 40 * max_slots
    ):
        raise ValueError("Qwen4 placement does not fit the requested cache")
    gain, decay = rule["gain"], rule["decay"]
    if gain not in (4, 16, 64) or decay not in (1.0, 63 / 64, 31 / 32, 15 / 16):
        raise ValueError("Unknown cache rule")
    prior = np.asarray(result["prior"])
    if (
        prior.shape != (40, 256)
        or prior.dtype.kind not in "iu"
        or prior.min() < 0
        or prior.max() > 2**31 - 1
        or prior.sum(1).min() < 1
    ):
        raise ValueError("Invalid prior shape or values")

    def factory(store, layer, capacity):
        return RankedSlots(
            store, layer, capacity, prior=prior[layer], gain=gain, decay=decay
        )

    return {"capacity": rows, "factory": factory}
