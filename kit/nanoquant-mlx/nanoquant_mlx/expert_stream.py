"""Read packed MoE codes only for the routed experts of a short decode.

This path is for memory-limited inference. The grids, shared projections,
router and vocabulary remain resident. Each expert's block of codes is a
contiguous range in the standard safetensors shard. The model still makes
every routing decision and uses exactly the original top-k computations.
"""

import fcntl
import json
import math
import mmap
import os
import struct
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from safetensors import safe_open

from .mapped import _TYPES

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
CODES = tuple(f"experts.switch_glu.{k}.weight" for k in PROJECTIONS)
# At most one layer reads at a time and the worker threads do no MLX work.
_IO = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gemma-reader")


@dataclass(frozen=True)
class Extent:
    start: int
    size: int
    shape: tuple
    dtype: object


def _index(path, prefix):
    with safe_open(path, framework="numpy") as f:
        keys = f.keys()
    with path.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        if length > 64 << 20:
            raise ValueError("Safetensors header too large")
        desc = json.loads(f.read(length))
    result = {}
    for k in keys:
        if not k.startswith(prefix):
            raise ValueError("Expected just one decoder block")
        field = desc[k]
        a, b = field["data_offsets"]
        shape = tuple(field["shape"])
        dtype, width = _TYPES[field["dtype"]]
        if b - a != math.prod(shape) * width or b <= a:
            raise ValueError(f"Bad extent for {k}")
        result[k[len(prefix) :]] = Extent(8 + length + a, b - a, shape, dtype)
    return result


def _read(fd, buf, region):
    start, size, dest = region
    with memoryview(buf) as view:
        while size:
            n = os.preadv(fd, [view[dest : dest + size]], start)
            if n <= 0:
                raise OSError("Truncated expert data")
            start, dest, size = start + n, dest + n, size - n


class ReadPool:
    """Reuse fully overwritten staging pages after the last MLX owner releases them."""

    def __init__(self, limit):
        self.limit = limit
        self.free = []
        self.lock = threading.Lock()
        self.hits = self.misses = self.reused_bytes = 0

    def acquire(self, size):
        # Avoid pinning a whole prefill allocation for a single decode row.
        with self.lock:
            choices = [(len(b), i) for i, b in enumerate(self.free)
                       if size <= len(b) <= size * 2]
            if choices:
                self.hits += 1
                self.reused_bytes += size
                return self.free.pop(min(choices)[1])
            self.misses += 1
        return mmap.mmap(-1, size)

    def release(self, buf):
        with self.lock:
            self.free.append(buf)
            while sum(map(len, self.free)) > self.limit:
                self.free.pop(0)


_POOL = ReadPool(160 << 20)


def _read_regions(fd, regions, *, pool=None):
    """Pack regions on CPU only, including when scheduled ahead of GPU work."""
    jobs = []
    total = 0
    for start, size in regions:
        if size <= 0:
            raise ValueError("Invalid region length")
        if start is None:
            pool = None
            # Unrouted rows can stay demand-zero. Keeping the original bank
            # shape and indexes avoids changing the batched MLX kernel.
            total += size
            continue
        if jobs and jobs[-1][0] + jobs[-1][1] == start and jobs[-1][2] + jobs[-1][1] == total:
            jobs[-1][1] += size
        else:
            jobs.append([start, size, total])
        total += size
    if total <= 0 or total >= 2**31:
        raise ValueError("Invalid expert buffer size")
    if pool is not None and total > pool.limit:
        pool = None
    buf = pool.acquire(total) if pool is not None else mmap.mmap(-1, total)
    if len(jobs) > 1 and total >= 4 << 20:
        futures = [_IO.submit(_read, fd, buf, job) for job in jobs]
        try:
            for future in futures:
                future.result()
        finally:
            # Ensure a failed read cannot outlive the underlying file.
            for future in futures:
                if not future.done():
                    future.exception()
    else:
        for job in jobs:
            _read(fd, buf, job)
    result = np.frombuffer(buf, dtype=np.uint8, count=total)
    if pool is not None:
        # mx.asarray(copy=False) retains the NumPy owner across lazy graphs.
        # No dependence on a specific GPU schedule or layer count.
        weakref.finalize(result, pool.release, buf).atexit = False
    return result


def _ranges(fd, regions):
    """Pack disjoint regions into one anonymous, MLX-compatible allocation."""
    return mx.asarray(_read_regions(fd, regions), copy=False)


def _static(fd, fields, exclude=CODES):
    # The file is already aligned, and each omitted block is a multiple of
    # four bytes. The remaining matrices keep their original alignment.
    items = sorted(
        ((k, v) for k, v in fields.items() if k not in exclude), key=lambda item: item[1].start
    )
    raw = _ranges(fd, [(v.start, v.size) for _, v in items])
    offset = 0
    state = {}
    for k, v in items:
        state[k] = mx.view(raw[offset : offset + v.size], v.dtype).reshape(v.shape)
        offset += v.size
    mx.eval(state)
    return state


def _compact_call(inner, x, indices, weights, rows, count):
    """Keep compact prefill on the same Metal arithmetic as the full bank.

    MLX 0.32.5 switches sorted one-vector gathers to a different kernel at
    four routes per weight row (mlx/backend/metal/quantized.cpp, line 2272).
    Removing unused rows can cross that boundary without changing a single
    route. Split only those prompts at whole-token boundaries. Each token
    keeps all its experts and its original reduction order. The caller still
    reads the union once and refreshes the cache once, after the full prompt.
    """
    routes = indices.size
    if routes < 64 or not 4 * rows <= routes < 4 * count:
        return inner(x, indices, weights)
    k = indices.shape[-1]
    step = (4 * rows - 1) // k
    if step < 1:
        raise ValueError("A routed token needs distinct expert rows")
    # Expert MLPs are independent across batch and sequence positions.
    inputs = x.reshape(1, -1, x.shape[-1])
    ids = indices.reshape(1, -1, k)
    scores = weights.reshape(1, -1, k)
    outputs = []
    for start in range(0, ids.shape[1], step):
        span = slice(start, start + step)
        outputs.append(inner(inputs[:, span], ids[:, span], scores[:, span]))
    return mx.concatenate(outputs, axis=1).reshape(x.shape)


class ActiveExperts(nn.Module):
    """Single-session wrapper around MLX-LM's unmodified SwitchGLU operators."""

    def __init__(
        self,
        original,
        stream,
        extents,
        partitions=None,
        resident=(),
        *,
        prior=None,
        strength=48,
        schedule="sync",
        online=False,
    ):
        super().__init__()
        self.inner = original
        self.file = stream
        self.extents = extents
        self.count = extents[0].shape[0]
        self.partitions = partitions
        self.released_bytes = sum(span.size for span in extents)
        if partitions is not None:
            if len(partitions) != 3 or any(
                t.dtype != mx.uint8 or t.shape[0] != self.count or mx.max(t).item() >= 35
                for t in partitions
            ):
                raise ValueError("Inconsistent expert partitions")
            self.released_bytes = self.released_bytes * 2 // 3 - sum(t.nbytes for t in partitions)
        self.bytes_read = 0
        self.calls = 0
        self.loaded_experts = 0
        self.hits = 0
        self._prefill_inverse = None
        self._prefill_routes = None
        if schedule not in ("sync", "defer", "overlap"):
            raise ValueError("Invalid expert evaluation schedule")
        self.schedule = schedule
        self.prior = prior
        self.strength = strength
        self.reassigned = 0
        self.turnover = 0
        self.online = None
        self.slots = []
        self.reuse_pages = os.getenv("NQ_REUSE_PAGES", "0") == "1"
        self.selective_prefill = os.getenv("NQ_SELECTIVE_PREFILL", "0") == "1"
        self.compact_prefill = os.getenv("NQ_COMPACT_PREFILL", "0") == "1"
        if self.compact_prefill and not self.selective_prefill:
            raise ValueError("Compact prefill requires selective prefill")
        self.prefill_calls = self.prefill_rows = self.largest_prefill = 0
        self.direct_slots = os.getenv("NQ_DIRECT_SLOTS", "off")
        if self.direct_slots not in ("off", "single", "all"):
            raise ValueError("Use off, single or all for NQ_DIRECT_SLOTS")
        self.adopted_rows = 0
        self.resident = tuple(resident)
        self.initial_resident = self.resident
        if resident:
            if (
                partitions is not None
                or list(resident) != sorted(set(resident))
                or min(resident) < 0
                or max(resident) >= self.count
                or len(resident) >= self.count
            ):
                raise ValueError("Invalid resident subset")
            self.lookup = {k: j for j, k in enumerate(resident)}
            self.missing = tuple(k for k in range(self.count) if k not in self.lookup)
            self.hot = self._codes(self.resident)
            mx.eval(self.hot)
            self.released_bytes -= sum(a.nbytes for a in self.hot)
            if online:
                from .expert_choice import Reuse

                self.online = Reuse(prior, self.resident, strength, 4, 0)
                if os.getenv("NQ_ROW_CACHE", "0") == "1":
                    self.slots = self._split(self.hot, range(len(resident)))
                    mx.eval(self.slots)
                    self.hot = []

    @staticmethod
    def _split(data, rows):
        """One owned slab per expert so admission need not copy a whole bank."""
        if len(data) != 3 or len({v.size // len(v) for v in data}) != 1:
            raise ValueError("Expected three equal-sized expert projections")
        return [mx.stack([v[j].flatten() for v in data]) for j in rows]

    def _retained(self, rows=None):
        if not self.slots:
            if rows is None:
                return self.hot
            take = mx.array(rows)
            return [v[take] for v in self.hot]
        parts = self.slots if rows is None else [self.slots[i] for i in rows]
        return self._join(parts)

    def _join(self, parts):
        joined = mx.stack(parts, axis=1)
        return [
            joined[j].reshape(len(parts), *span.shape[1:]) for j, span in enumerate(self.extents)
        ]

    def _refresh(self, indices, selected, data, keep=None):
        """Choose a new hot subset from an already loaded prefill. No extra reads."""
        from .expert_choice import from_prompt

        if keep is None:
            keep = from_prompt(self.prior, np.asarray(indices), len(self.resident), self.strength)
        if self.online is not None:
            self.online.begin(np.asarray(indices), keep)
        if keep == self.resident:
            return
        # The prefill code matrices are in resident-then-missing order. Copy the
        # selected rows into new buffers before releasing this layer's workspace.
        if self.slots:
            # Rows that stayed resident keep their original allocation.
            new = [k for k in keep if k not in self.lookup]
            copies = self._split(data, [selected.index(k) for k in new])
            mx.eval(copies)
            slots = dict(zip(new, copies))
            self.slots = [
                self.slots[self.lookup[k]] if k in self.lookup else slots[k] for k in keep
            ]
        else:
            rows = mx.array([selected.index(k) for k in keep])
            hot = [v[rows] for v in data]
            mx.eval(hot)
            if any(a.nbytes != b.nbytes for a, b in zip(hot, self.hot)):
                raise ArithmeticError("A router update changed the resident byte count")
            self.hot = hot
        self.reassigned += len(set(keep) - set(self.resident))
        self.resident = keep
        self.lookup = {k: j for j, k in enumerate(keep)}
        self.missing = tuple(k for k in range(self.count) if k not in self.lookup)

    def _admit(self, request, cold, selected, data, slabs=None):
        """Replace infrequently used codes with rows just read for this step."""
        swaps = self.online.observe(request, cold)
        if not swaps:
            return
        ids = list(self.resident)
        destinations = []
        sources = []
        for old, new in swaps:
            slot = self.lookup.pop(old)
            ids[slot] = new
            self.lookup[new] = slot
            destinations.append(slot)
            sources.append(selected.index(new))
        if self.slots:
            if slabs is not None:
                changes = [slabs[k] for _, k in swaps]
                self.adopted_rows += len(changes)
            else:
                changes = self._split(data, sources)
            for slot, value in zip(destinations, changes, strict=True):
                self.slots[slot] = value
            mx.async_eval(changes)
        else:
            dst = mx.array(destinations)
            src = mx.array(sources)
            # Issue one indexed update per projection after queuing the current
            # expert ops. Never retain slices backed by entire past requests.
            for hot, active in zip(self.hot, data, strict=True):
                hot[dst] = active[src]
            mx.async_eval(self.hot)
        self.turnover += len(swaps)
        self.reassigned += len(swaps)
        self.resident = tuple(ids)
        self.missing = tuple(k for k in range(self.count) if k not in self.lookup)

    def _regions(self, rows, needed):
        regions = []
        for span in self.extents:
            stride = span.size // self.count
            regions.extend(
                (span.start + i * stride if needed is None or i in needed else None, stride)
                for i in rows
            )
        return regions

    def _direct(self, expert):
        """Read one independently owned slot, with no reference to other rows.

        The three source projections are read in the same order as _split.
        Never retain a view into a larger multi-expert request. The complete
        backing allocation for a surviving slot is exactly one expert wide.
        """
        data = _ranges(self.file.fileno(), self._regions([expert], None))
        slab = mx.view(data, mx.uint32).reshape(3, -1)
        if slab.shape != self.slots[0].shape or slab.nbytes != self.slots[0].nbytes:
            raise ArithmeticError("Direct row differs from the cache layout")
        return slab

    def _codes(self, rows, needed=None, ticket=None):
        """A single backing allocation for three disjoint projections."""
        n = len(rows)
        if ticket is None:
            regions = self._regions(rows, needed)
            if self.reuse_pages and self.slots and needed is None:
                raw = _read_regions(self.file.fileno(), regions, pool=_POOL)
                data = mx.asarray(raw, copy=False)
            else:
                data = _ranges(self.file.fileno(), regions)
        else:
            if ticket[0] is not self or ticket[2] != rows or needed is not None:
                raise ValueError("Incorrect prefetched expert set")
            data = mx.asarray(ticket[1].result(), copy=False)
        offset = 0
        result = []
        for span in self.extents:
            end = offset + span.size // self.count * n
            result.append(mx.view(data[offset:end], mx.uint32).reshape(n, *span.shape[1:]))
            offset = end
        return result

    def prefetch(self, worker, limit):
        cold = self.missing if self.resident else tuple(range(self.count))
        if sum(span.size // self.count for span in self.extents) * len(cold) > limit:
            return None
        if self.file.closed or self._prefill_inverse is not None:
            raise RuntimeError("Expert prefill already active or stream closed")
        return (
            self,
            worker.submit(_read_regions, self.file.fileno(), self._regions(cold, None)),
            cold,
        )

    @contextmanager
    def materialized(self, ticket=None):
        """Read the cold rows once for all prompt chunks in this layer.

        The bank stays in hot-then-cold order. Translate router IDs on device
        and restore the original tables even if a chunk throws. The optional
        placement policy observes the last full prefill chunk just as it does
        in the chunk-major implementation.
        """
        if self.file.closed or self._prefill_inverse is not None:
            raise RuntimeError("Expert prefill already active or stream closed")
        cold = self.missing if self.resident else tuple(range(self.count))
        selected = self.resident + cold
        data = self._codes(cold, ticket=ticket)
        self.bytes_read += sum(a.nbytes for a in data)
        self.loaded_experts += len(cold)
        self.hits += len(self.resident)
        if self.resident:
            data = [mx.concatenate([a, b]) for a, b in zip(self._retained(), data)]
        saved = []
        try:
            rows = mx.array(selected)
            self._prefill_inverse = mx.array(np.argsort(selected), dtype=mx.uint32)
            for i, name in enumerate(PROJECTIONS):
                proj = getattr(self.inner.switch_glu, name)
                saved.append((proj, proj.weight, proj.scales, proj.biases))
                if self.resident:
                    proj.scales = proj.scales[rows]
                    proj.biases = proj.biases[rows]
                if self.partitions is not None:
                    from .nested import repack

                    data[i] = repack(data[i], self.partitions[i], proj.group_size, check=False)
                proj.weight = data[i]
            mx.eval(self.inner.parameters(), self._prefill_inverse)
            yield
            if self._prefill_routes is not None:
                self._refresh(self._prefill_routes, selected, data)
        finally:
            self._prefill_inverse = None
            self._prefill_routes = None
            for proj, codes, scales, biases in saved:
                proj.weight, proj.scales, proj.biases = codes, scales, biases

    def __call__(self, x, indices, weights):
        if self.file.closed:
            raise RuntimeError("Expert stream is closed")
        if self._prefill_inverse is not None:
            self.calls += 1
            if self.resident and self.prior is not None and indices.size >= self.count:
                self._prefill_routes = indices
            return self.inner(x, self._prefill_inverse[indices], weights)
        # Prefill hits most experts. One contiguous read per matrix avoids
        # synchronizing the routing decisions for long inputs.
        selected = None
        prefill_routes = None
        refresh = None
        direct = False
        needed = None
        short = indices.size < self.count and indices.size <= 8
        if indices.size < self.count:
            if short:
                # For a single generated token, construct the final remap once.
                # Preserve the sorted ID order and any duplicate routes.
                sequence = indices.reshape(-1).tolist()
                selected = sorted(set(sequence))
            else:
                ids, inverse = np.unique(np.asarray(indices), return_inverse=True)
                selected = ids.tolist()
            if not selected or selected[-1] >= self.count or selected[0] < 0:
                raise ValueError("Expert index out of range")
        elif self.compact_prefill:
            from .expert_choice import compact_bank, from_prompt

            routes = np.asarray(indices)
            if self.prior is not None and self.resident:
                prefill_routes = routes
                refresh = from_prompt(self.prior, routes, len(self.resident), self.strength)
            kept, cold, positions = compact_bank(
                self.count, self.resident, routes, refresh or (), slots=bool(self.slots)
            )
            selected = kept + cold
            indices = mx.array(positions, dtype=indices.dtype)
        elif self.selective_prefill and not self.resident:
            needed = set(np.asarray(indices).ravel().tolist())
        requested = range(self.count) if selected is None else selected
        compact = self.compact_prefill and indices.size >= self.count
        if compact:
            if kept:
                local = self._retained([self.lookup[k] for k in kept])
        else:
            kept = []
            cold = requested
        if self.resident and not compact:
            if selected is None:
                kept, cold = list(self.resident), list(self.missing)
                if self.prior is not None:
                    prefill_routes = indices
                if self.selective_prefill:
                    routes = np.asarray(indices)
                    needed = set(routes.ravel().tolist())
                    if self.prior is not None:
                        from .expert_choice import from_prompt

                        needed.update(from_prompt(self.prior, routes, len(kept), self.strength))
                selected = kept + cold
                inverse = mx.array(np.argsort(selected), dtype=indices.dtype)
                indices = inverse[indices]
                local = self._retained()
            else:
                kept = [k for k in requested if k in self.lookup]
                cold = [k for k in requested if k not in self.lookup]
                selected = kept + cold
                direct = (
                    short
                    and bool(self.slots)
                    and bool(cold)
                    and (
                        self.direct_slots == "all"
                        or self.direct_slots == "single"
                        and len(cold) == 1
                    )
                )
                if kept and not direct:
                    local = self._retained([self.lookup[k] for k in kept])
                    if cold and short and self.schedule == "overlap":
                        mx.async_eval(local, x, weights)
        if indices.size < self.count:
            if short:
                order = {k: j for j, k in enumerate(selected)}
                positions = [order[k] for k in sequence]
            elif self.resident:
                order = {k: j for j, k in enumerate(selected)}
                remap = np.array([order[k] for k in requested], dtype=np.int32)
                positions = remap[inverse]
            else:
                positions = inverse
            indices = mx.array(positions, dtype=indices.dtype).reshape(indices.shape)
        slabs = None
        if direct:
            slabs = {k: self._direct(k) for k in cold}
            data = self._join([self.slots[self.lookup[k]] for k in kept] + list(slabs.values()))
        else:
            data = self._codes(cold, needed) if len(cold) else []
        reads = len(cold) if needed is None else sum(k in needed for k in cold)
        self.bytes_read += sum(span.size // self.count for span in self.extents) * reads
        self.calls += 1
        self.loaded_experts += reads
        self.hits += len(kept)
        if indices.size >= self.count:
            nrows = len(kept) + len(cold)
            self.prefill_calls += 1
            self.prefill_rows += nrows
            self.largest_prefill = max(self.largest_prefill, nrows)
        if kept and not direct:
            data = [mx.concatenate([a, b]) for a, b in zip(local, data)] if data else local
        saved = []
        if selected is not None:
            rows = mx.array(selected)
        try:
            for i, name in enumerate(PROJECTIONS):
                proj = getattr(self.inner.switch_glu, name)
                saved.append((proj, proj.weight, proj.scales, proj.biases))
                proj.weight = data[i]
                if selected is not None:
                    proj.scales = proj.scales[rows]
                    proj.biases = proj.biases[rows]
                if self.partitions is not None:
                    from .nested import repack

                    tags = self.partitions[i]
                    tags = tags[rows] if selected is not None else tags
                    proj.weight = repack(proj.weight, tags, proj.group_size, check=False)
            if compact:
                result = _compact_call(self.inner, x, indices, weights, nrows, self.count)
            else:
                result = self.inner(x, indices, weights)
            # The next router ID transfer also orders the preceding GPU work.
            # Defer only small routed sets. Long inputs need the eager barrier
            # to avoid keeping a whole extra bank alive across each layer.
            if not short or self.schedule == "sync":
                mx.eval(result)
            if prefill_routes is not None:
                self._refresh(prefill_routes, selected, data, refresh)
            elif self.online is not None and short:
                self._admit(requested, cold, selected, data, slabs)
            return result
        finally:
            for proj, codes, scales, biases in saved:
                proj.weight, proj.scales, proj.biases = codes, scales, biases


def install(
    block, path, index, resident=(), *, prior=None, strength=48, schedule="sync", online=False
):
    """Replace only this block's three expert code tensors with selective I/O."""
    fields = _index(Path(path), f"model.layers.{index}.")
    params = dict(tree_flatten(block.parameters()))
    if fields.keys() != params.keys() or any(
        v.shape != params[k].shape or v.dtype != params[k].dtype for k, v in fields.items()
    ):
        raise ValueError("Expert shard does not match block")
    spans = tuple(fields[k] for k in CODES)
    if any(
        len(v.shape) != 3 or v.shape[0] != spans[0].shape[0] or v.dtype != mx.uint32 for v in spans
    ):
        raise ValueError("Expected packed rank-three expert matrices")
    # The ActiveExperts instance owns this descriptor across decoding steps.
    stream = Path(path).open("rb", buffering=0)  # noqa: SIM115
    try:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
        state = _static(stream.fileno(), fields)
        # Shapes and types of all entries (including omitted tensors) were
        # checked above. Empty code placeholders cannot retain the mapping.
        state.update({k: mx.zeros((0,), mx.uint32) for k in CODES})
        block.load_weights(list(state.items()), strict=False)
        block.experts = ActiveExperts(
            block.experts,
            stream,
            spans,
            resident=resident,
            prior=prior,
            strength=strength,
            schedule=schedule,
            online=online,
        )
        # Per-layer warmup in mac.common runs only after all reader slots
        # have been allocated. Pace that earlier burst in guarded trials too.
        if os.getenv("NQ_PACE_EXPERT_LOAD") == "1":
            time.sleep(0.10)
    except BaseException:
        stream.close()
        raise


def page_experts(
    net,
    path,
    budget,
    *,
    frequency=False,
    penalty=1.5,
    adapt=None,
    schedule="sync",
    online=False,
    learned=False,
    expert_rows=None,
):
    """Stream expert codes by layer or by a budgeted per-layer allocation."""
    if not net.args.enable_moe_block or net.args.num_kv_shared_layers or budget < 1:
        raise ValueError("Expected a positive budget for sparse Gemma with independent KV")
    if online and adapt is None:
        raise ValueError("Online admission requires the calibration prior")
    if learned and (not online or adapt != 4 or net.args.top_k_experts != 8):
        raise ValueError(
            "Learned allocation requires eight routes, online admission and a four-token prior"
        )
    if adapt is not None and (not frequency or not math.isfinite(adapt) or adapt < 0):
        raise ValueError("Adaptive expert placement needs a finite, nonnegative prior")
    path = Path(path)
    files = [path / f"model-{i:03d}.safetensors" for i in range(len(net.layers))]
    total = (path / "model-embed.safetensors").stat().st_size + sum(f.stat().st_size for f in files)
    if expert_rows is not None and (not frequency or learned or total <= budget):
        raise ValueError("Frozen rows require explicit partial expert placement")
    if frequency and total > budget:
        from .expert_choice import choose, counts_for

        sizes = {
            sum(getattr(layer.experts.switch_glu, name).weight.nbytes for name in PROJECTIONS)
            for layer in net.layers
        }
        if len(sizes) != 1 or next(iter(sizes)) % net.args.num_experts:
            raise ValueError("Frequency selection requires equal expert sizes")
        unit = next(iter(sizes)) // net.args.num_experts
        release = (total - budget + unit - 1) // unit
        counts = counts_for(path, net.args)
        if expert_rows is not None:
            from .expert_choice import resolve_rows

            selected = resolve_rows(expert_rows, counts, experts=net.args.num_experts)
            if sum(net.args.num_experts - len(ids) for ids in selected.values()) < release:
                raise ValueError("Pinned expert allocation exceeds budget")
        elif learned:
            from .expert_choice import choose_curve, curve_file

            selected = choose_curve(counts, curve_file(path), int(release), penalty)
        else:
            selected = choose(counts, net.args.top_k_experts, release, penalty)
        for i, keep in selected.items():
            install(
                net.layers[i],
                files[i],
                i,
                resident=keep,
                prior=counts[i] if adapt is not None and keep else None,
                strength=adapt,
                schedule=schedule,
                online=online,
            )
            total -= net.layers[i].experts.released_bytes
        if total > budget:
            raise ArithmeticError("Incorrect resident expert allocation")
        return len(selected), total
    count = 0
    for layer in net.layers:
        if total <= budget:
            break
        total -= sum(getattr(layer.experts.switch_glu, name).weight.nbytes for name in PROJECTIONS)
        count += 1
    if total > budget:
        raise ValueError(
            f"Shared matrices and expert metadata need at least {total / 2**30:.2f} GiB"
        )
    for i in range(count):
        install(net.layers[i], files[i], i, schedule=schedule)
    return count, total


def io_stats(net):
    readers = [getattr(b, "experts", None) for b in net.layers]
    readers = [r for r in readers if isinstance(r, ActiveExperts)]
    return {
        "streamed_layers": len(readers),
        "calls": sum(r.calls for r in readers),
        "bytes_read": sum(r.bytes_read for r in readers),
        "expert_count": sum(r.loaded_experts for r in readers),
        "hits": sum(r.hits for r in readers),
        "replacements": sum(r.reassigned for r in readers),
        "decode_replacements": sum(r.turnover for r in readers),
    }
