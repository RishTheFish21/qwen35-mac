"""Single-sequence streamed Qwen4-MoE text inference for pinned MLX affine tensors.

The checkpoint has folded normalization weights, merged injection projections
and head-local n-gram tables. No unquantized full-model allocation is needed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from .active_canonical import Canonical, fast_span
from .qwen4_store import PARTS, Slots

EPS = 1e-6


def wrap(array, kind):
    tensor = array if isinstance(array, mx.array) else mx.asarray(array, copy=False)
    if kind == "BF16":
        return mx.view(tensor, mx.bfloat16)
    if kind == "F16":
        return mx.view(tensor, mx.float16)
    return tensor


class Weights:
    """Only the static tensors for one decoder block or the output projection."""

    def __init__(self, store, prefix):
        self.values = {}
        self.precision = {}
        static = getattr(store, "static_precision", {})
        for key in store.fields:
            if (
                key.startswith(prefix)
                and ".switch_mlp." not in key
                and ".ngram_embedding." not in key
            ):
                local = key[len(prefix) :]
                self.values[local] = wrap(*store.tensor(key))
                if key in static:
                    if not local.endswith("weight") or static[key] not in (
                        4,
                        5,
                        6,
                        8,
                        16,
                    ):
                        raise ValueError("Unsupported static dispatch")
                    self.precision[local.removesuffix("weight").removesuffix(".")] = (
                        static[key]
                    )
        if not self.values:
            raise ValueError(f"No weights for {prefix}")
        mx.eval(self.values)

    def get(self, key):
        return self.values[key]

    def triple(self, name):
        return tuple(
            self.values[(name + "." if name else "") + field] for field in PARTS
        )

    def dot(self, name, x):
        bits = self.precision.get(name, 4)
        if bits == 16:
            return x @ self.values[(name + "." if name else "") + "weight"].T
        return mx.quantized_matmul(
            x, *self.triple(name), group_size=64, bits=bits, transpose=True
        )

    def rows(self, ids):
        indices = mx.array([ids])
        bits = self.precision.get("", 4)
        if bits == 16:
            return self.values["weight"][indices]
        selected = [self.values[k][indices] for k in PARTS]
        return mx.dequantize(*selected, group_size=64, bits=bits)

    def norm(self, key, x, grouped=False):
        w = self.values[key + ".weight"]
        if not grouped:
            return mx.fast.rms_norm(x, w, EPS)
        original = x.shape
        return mx.fast.rms_norm(x.reshape(-1, 2048), None, EPS).reshape(original) * w


def mix(w, name, x):
    h = w.norm(name + "hc_norm", x, True)
    gate = w.dot(name + "input_mix_weight_down", h) * 0.25
    mask = mx.sigmoid(w.dot(name + "input_mix_weight_up", nn.silu(gate[..., :256])))
    mixed = (h * mask).reshape(*x.shape[:-1], 4, 2048).mean(axis=-2)
    injection = 2 * mx.sigmoid(gate[..., 256:]) if gate.shape[-1] == 260 else None
    return mixed, injection


def inject(h, x, weights):
    return h + (x[..., None, :] * weights[..., None]).reshape(h.shape)


def convolution(x, weight, saved, dilation=1):
    need = (weight.shape[1] - 1) * dilation
    if saved is None:
        saved = mx.zeros((1, need, x.shape[-1]), dtype=x.dtype)
    inputs = mx.concatenate([saved, x], axis=1)
    out = mx.conv1d(inputs, weight, dilation=dilation, groups=x.shape[-1])
    return nn.silu(out), mx.contiguous(inputs[:, -need:])


@dataclass
class State:
    delta: mx.array | None = None
    conv: mx.array | None = None
    lexical_conv: mx.array | None = None
    history: tuple = ()
    key: mx.array | None = None
    value: mx.array | None = None
    groups: mx.array | None = None
    tail: mx.array | None = None

    def arrays(self):
        return [v for v in vars(self).values() if isinstance(v, mx.array)]


def lexical(w, x, ids, cache, table):
    features, cache.history = table.embed(ids, cache.history)
    key = w.norm("ple.norm_key", w.dot("ple.key_proj", features), True)
    query = w.norm("ple.norm_query", x, True)
    score = (key * query).reshape(1, len(ids), 4, 2048).sum(axis=-1) / math.sqrt(2048)
    gate = mx.sigmoid(mx.sign(score) * mx.sqrt(mx.maximum(mx.abs(score), EPS)))
    values = w.dot("ple.value_proj", features)
    z = (gate[..., None] * values[..., None, :]).reshape(x.shape)
    out, cache.lexical_conv = convolution(
        w.norm("ple.norm_conv", z, True),
        w.get("ple.conv1d.weight"),
        cache.lexical_conv,
        3,
    )
    return x + (z + out)


def recurrent(w, x, s, *, kernel=True):
    n = x.shape[1]
    u, s.conv = convolution(
        w.dot("linear_attn.in_proj_qkv", x), w.get("linear_attn.conv1d.weight"), s.conv
    )
    q, k, v = mx.split(u.reshape(1, n, 64, 128), [16, 32], axis=2)
    q, k = normalize_qk(q, k, inv_scale=128**-0.5, eps=EPS)
    out, s.delta = gated_delta_update(
        q,
        k,
        v,
        w.dot("linear_attn.in_proj_a", x),
        w.dot("linear_attn.in_proj_b", x),
        w.get("linear_attn.A_log"),
        w.get("linear_attn.dt_bias"),
        s.delta,
        use_kernel=kernel,
    )
    mask = mx.sigmoid(w.dot("linear_attn.in_proj_z", x))
    normed = w.norm("linear_attn.norm", out).reshape(1, n, 4096)
    return w.dot("linear_attn.out_proj", normed * mask)


def rope(x, pos, scale=1.0):
    return mx.fast.rope(
        x, 64, traditional=False, base=10000000.0, scale=scale, offset=pos
    )


def causal_groups(scores, start, length, budget=2048, ratio=4):
    """Build a [query, key] mask, including every visible unfinished-group token."""
    if (
        budget < ratio
        or budget % ratio
        or scores.shape != (length - start, length // ratio)
    ):
        raise ValueError("Invalid QSA shape or budget")
    position = mx.arange(start + 1, length + 1)
    complete = position // ratio
    valid = mx.arange(length // ratio)[None, :] < complete[:, None]
    if length // ratio <= budget // ratio:
        return mx.arange(length)[None, :] < position[:, None]
    candidates = mx.where(valid, scores, -float("inf"))
    limit = budget // ratio
    chosen = mx.argpartition(-candidates, limit - 1, axis=-1)[:, :limit]
    selected = mx.put_along_axis(
        mx.zeros_like(valid), chosen, mx.ones_like(chosen, dtype=mx.bool_), axis=1
    )
    selected = selected & valid
    key = mx.arange(length)[None, :]
    tail = (key >= complete[:, None] * ratio) & (key < position[:, None])
    expanded = mx.repeat(selected, ratio, axis=1)
    if length % ratio:
        expanded = mx.pad(expanded, [(0, 0), (0, length % ratio)])
    return expanded | tail


def index_mask(w, x, s, start):
    name = "self_attn.indexer."
    n = x.shape[1]
    packed = w.dot(name + "index_qk_proj", x).reshape(n, 5, 128)
    pending = packed[:, -1, :]
    if s.tail is not None:
        pending = mx.concatenate([s.tail, pending])
    used = pending.shape[0] // 4
    s.tail = mx.contiguous(pending[4 * used :]) if pending.shape[0] % 4 else None
    if used:
        pooled = (
            pending[: 4 * used]
            .reshape(used, 4, 128)
            .astype(mx.float32)
            .mean(1)
            .astype(x.dtype)
        )
        k = w.norm(name + "k_layernorm", pooled)
        grouped = rope(k.reshape(1, 1, used, 128), start // 4, 4.0)[0, 0]
        s.groups = grouped if s.groups is None else mx.concatenate([s.groups, grouped])
    if start + n < 2052:
        return "causal" if n > 1 else None
    q = w.norm(name + "q_layernorm", packed[:, :4])
    q = rope(q.transpose(1, 0, 2)[None], start)[0].astype(mx.float32)
    scores = mx.maximum(q @ s.groups.astype(mx.float32).T, 0).sum(0)
    return causal_groups(scores, start, start + n)[None, None]


def attention(w, x, s, start, long_context):
    n = x.shape[1]
    q, gate = mx.split(w.dot("self_attn.q_proj", x).reshape(1, n, 16, 512), 2, axis=-1)
    q = rope(w.norm("self_attn.q_norm", q).transpose(0, 2, 1, 3), start)
    k = w.dot("self_attn.k_proj", x).reshape(1, n, 2, 256)
    k = rope(w.norm("self_attn.k_norm", k).transpose(0, 2, 1, 3), start)
    v = w.dot("self_attn.v_proj", x).reshape(1, n, 2, 256).transpose(0, 2, 1, 3)
    if s.key is not None:
        k, v = mx.concatenate([s.key, k], axis=2), mx.concatenate([s.value, v], axis=2)
    if k.shape[2] != start + n:
        raise ValueError("KV cache length disagreement")
    s.key, s.value = k, v
    mask = index_mask(w, x, s, start) if long_context else ("causal" if n > 1 else None)
    context = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 16, mask=mask)
    y = context.transpose(0, 2, 1, 3) * mx.sigmoid(gate)
    return w.dot("self_attn.o_proj", y.reshape(1, n, 4096))


def shared(w, x):
    gate = w.dot("mlp.shared_expert.gate_proj", x)
    up = w.dot("mlp.shared_expert.up_proj", x)
    y = w.dot("mlp.shared_expert.down_proj", nn.silu(gate) * up)
    return y * mx.sigmoid(w.dot("mlp.shared_expert_gate", x))


def route(w, x):
    logits = x.astype(mx.float32) @ w.get("mlp.gate.weight").T
    ids = mx.argpartition(-logits, 7, axis=-1)[..., :8]
    probs = mx.softmax(mx.take_along_axis(logits, ids, axis=-1), axis=-1)
    return ids, probs


def routed(x, probabilities, positions, triples, bits, *, rotation=(0, 0)):
    """Routed rows retain their original top-k order through all three products."""

    def gather(i, a):
        return mx.gather_qmm(
            a,
            *triples[i],
            rhs_indices=positions,
            transpose=True,
            group_size=64,
            bits=bits[i],
        )

    if rotation[0] or rotation[1]:
        from .qwen4_hadamard import device
    a = (device(x, rotation[0]) if rotation[0] else x)[..., None, None, :]
    hidden = nn.silu(gather(0, a)) * gather(1, a)
    if rotation[1]:
        hidden = device(hidden, rotation[1])
    values = gather(2, hidden).squeeze(-2)
    return mx.sum(values * probabilities[..., None], axis=-2).astype(x.dtype)


class Block:
    def __init__(self, store, i, capacity, *, factory=Slots):
        self.i = i
        self.rotation = store.transforms[i] if hasattr(store, "transforms") else (0, 0)
        self.w = Weights(store, f"model.layers.{i}.")
        self.slots = factory(store, i, capacity)
        self.live = None
        self.read_seconds = 0.0
        self.calls = 0

    def weights(self, data):
        if self.slots.data is data and self.live is not None:
            return self.live
        raw = [
            wrap(a, field.dtype)
            for a, field in zip(data, self.slots.fields, strict=True)
        ]
        triples = [tuple(raw[i : i + 3]) for i in range(0, 9, 3)]
        if data is self.slots.data:
            self.live = triples
        return triples

    def prepare(self, h, ids, s, pos, long_context, trace, *, direct=False):
        self.calls += 1
        if self.i == 1:
            h = lexical(self.w, h, ids, s, self.slots.store.lexical)
        x, gain = mix(self.w, "attn_hyper_connection.", h)
        y = (
            attention(self.w, x, s, pos, long_context)
            if self.i % 4 == 3
            else recurrent(self.w, x, s)
        )
        h = inject(h, y, gain)
        x, gain = mix(self.w, "mlp_hyper_connection.", h)
        selected, probabilities = route(self.w, x)
        base = shared(self.w, x)
        if direct:
            return h, x, gain, probabilities, base, selected
        mx.async_eval(selected, probabilities, base)
        choices = np.asarray(selected)
        if trace is not None:
            trace(self.i, x, choices, probabilities)
        return h, x, gain, probabilities, base, choices

    def fetch(self, choices):
        t = time.perf_counter()
        data, idx = self.slots.take(choices)
        self.read_seconds += time.perf_counter() - t
        return self.weights(data), idx

    def finish(self, work, bank, positions):
        h, x, gain, probabilities, base, _ = work
        contribution = routed(
            x,
            probabilities,
            mx.array(positions),
            bank,
            self.slots.bits,
            rotation=self.rotation,
        )
        return inject(h, contribution + base, gain)

    def __call__(self, h, ids, s, pos, long_context, *, trace=None):
        if getattr(self.slots, "full", False) and trace is None:
            work = self.prepare(h, ids, s, pos, long_context, trace, direct=True)
            return self.finish(work, self.weights(self.slots.data), work[-1])
        work = self.prepare(h, ids, s, pos, long_context, trace)
        return self.finish(work, *self.fetch(work[-1]))

    def span(self, hidden, chunks, state, pos, long_context, trace):
        if trace is None and isinstance(self.slots, Canonical):
            return fast_span(self, hidden, chunks, state, pos, long_context)
        return self.host_span(hidden, chunks, state, pos, long_context, trace)

    def host_span(self, hidden, chunks, state, pos, long_context, trace):
        """Advance attention in order, then load the union of this layer's routes once."""
        pending = []
        for h, ids in zip(hidden, chunks, strict=True):
            pending.append(self.prepare(h, ids, state, pos, long_context, trace))
            pos += len(ids)
        bank, remap = self.fetch(np.concatenate([w[-1] for w in pending], axis=1))
        start = 0
        for i, work in enumerate(pending):
            stop = start + work[-1].shape[1]
            hidden[i] = self.finish(work, bank, remap[:, start:stop])
            mx.eval(hidden[i])
            start = stop
        mx.eval(state.arrays())


class Model:
    """Shared text weights plus fixed-capacity per-layer hot rows. One request at a time."""

    def __init__(
        self,
        store,
        capacity=48,
        context=2048,
        *,
        depth=40,
        factory=Slots,
        stream_embedding=False,
    ):
        if not 1 <= depth <= 40 or not 1 <= context <= 16384:
            raise ValueError("Invalid decoder depth or context")
        self.store = store
        self.context = context
        if stream_embedding:
            from .active_token_rows import TokenRows

            self.embedding = TokenRows(store)
        else:
            self.embedding = Weights(store, "model.embed_tokens.")
        capacities = [capacity] * depth if type(capacity) is int else list(capacity)
        if len(capacities) != depth:
            raise ValueError("One capacity per block required")
        self.layers = [
            Block(store, i, c, factory=factory) for i, c in enumerate(capacities)
        ]
        if depth == 40:
            self.final = Weights(store, "model.hyper_connection_mixer.")
            self.lm = Weights(store, "lm_head.")
        self.reset()

    def reset(self):
        self.states = [State() for _ in self.layers]
        self.offset = 0

    def embed(self, ids):
        return mx.tile(self.embedding.rows(ids), (1, 1, 4))

    def prefill(self, ids, *, chunk=96, trace=None, hidden=False):
        span = getattr(self, "prompt_span", None)
        mode = getattr(self, "prefill_order", "standard")
        if (
            mode in ("sorted-exact", "sorted-bf16", "sorted-fp16")
            and trace is None
            and not hidden
        ):
            from . import active_fast_moe as fast

            if (
                fast.eligible(len(ids), chunk)
                and (
                    len(ids) <= fast.WINDOW
                    or (
                        span is not None
                        and getattr(self, "prefetch_prompt", False)
                        and len(ids) <= span
                    )
                )
                and all(fast.spans.supported(layer.slots) for layer in self.layers)
            ):
                method = {
                    "sorted-exact": "grouped",
                    "sorted-bf16": "native",
                    "sorted-fp16": "half",
                }[mode]
                return fast.prefill(self, ids, chunk=chunk, mode=method)
        if span is not None:
            if getattr(self, "prefetch_prompt", False) and trace is None and not hidden:
                from . import active_prompt_pipeline as pipeline

                if len(ids) >= pipeline.MINIMUM:
                    return pipeline.prefill(
                        self, ids, chunk=chunk, limit=span, minimum=pipeline.MINIMUM
                    )
            from .active_prompt_span import prefill

            return prefill(
                self, ids, limit=span, chunk=chunk, trace=trace, hidden=hidden
            )
        return self._bounded_prefill(ids, chunk=chunk, trace=trace, hidden=hidden)

    def _bounded_prefill(self, ids, *, chunk=96, trace=None, hidden=False):
        """Bound temporary state to at most 1,024 positions and one extra expert bank."""
        if not ids or not 1 <= chunk <= 128 or self.offset + len(ids) > self.context:
            raise ValueError("Invalid prompt chunk or context exceeded")
        if min(ids) < 0 or max(ids) >= self.store.layout.vocab:
            raise ValueError("Out-of-range token")
        if len(self.layers) != 40 and not hidden:
            raise ValueError("Partial blocks cannot produce model logits")
        if len(ids) <= chunk:
            return self.run(ids, trace=trace, hidden=hidden)
        ordered_layer = None
        if getattr(self, "prefill_order", "standard") in ("grouped", "demand"):
            from . import active_demand

            if active_demand.eligible(len(ids), chunk, trace, hidden):
                from . import active_order

                ordered_layer = (
                    active_order.span
                    if self.prefill_order == "grouped"
                    else active_demand.layer
                )
        span = chunk * (1024 // chunk)
        outputs = []
        try:
            for base in range(0, len(ids), span):
                token_span = ids[base : base + span]
                chunks = [
                    token_span[i : i + chunk] for i in range(0, len(token_span), chunk)
                ]
                values = [self.embed(part) for part in chunks]
                for block, state in zip(self.layers, self.states, strict=True):
                    if ordered_layer is not None and active_demand.spans.supported(
                        block.slots
                    ):
                        ordered_layer(
                            block,
                            values,
                            chunks,
                            state,
                            self.offset,
                            self.context > 2048,
                            trace,
                        )
                        continue
                    block.span(
                        values, chunks, state, self.offset, self.context > 2048, trace
                    )
                if hidden:
                    outputs.extend(values)
                self.offset += len(token_span)
            if hidden:
                out = mx.concatenate(outputs, axis=1)
            else:
                reduced, _ = mix(self.final, "", values[-1][:, -1:])
                out = self.lm.dot("", reduced)
            mx.eval(out)
            return out
        except BaseException:
            mx.synchronize()
            self.reset()
            raise

    def run(self, ids, *, trace=None, hidden=False, all_logits=False):
        if not ids or len(ids) > 128 or self.offset + len(ids) > self.context:
            raise ValueError("Invalid prompt chunk or context exceeded")
        if min(ids) < 0 or max(ids) >= self.store.layout.vocab:
            raise ValueError("Out-of-range token")
        if len(self.layers) != 40 and not hidden:
            raise ValueError("Partial blocks cannot produce model logits")
        h = self.embed(ids)
        try:
            for layer, state in zip(self.layers, self.states, strict=True):
                h = layer(h, ids, state, self.offset, self.context > 2048, trace=trace)
            if hidden:
                out = h
            else:
                reduced, _ = mix(self.final, "", h if all_logits else h[:, -1:])
                out = self.lm.dot("", reduced)
            # This barrier protects every mutable expert buffer from the next call.
            mx.eval(out, [a for state in self.states for a in state.arrays()])
        except BaseException:
            mx.synchronize()
            self.reset()
            raise
        self.offset += len(ids)
        return out
