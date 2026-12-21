"""Batch-one Gemma 4 text decoding with optional target-verified MTP proposals."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache, QuantizedKVCache, RotatingKVCache
from mlx_lm.models.gemma4_text import DecoderLayer, ModelArgs, logit_softcap

from .mapped import mapped_file
from .gemma_cache import PackedWindow, dense_kv, make_cache


class _QueryDecoder(nn.Module):
    """The four assistant layers query the target model's cached keys and values."""

    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = [DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]

    def __call__(self, x, kv, position):
        for layer in self.layers:
            x = layer(x, shared_kv=kv[layer.layer_type], offset=position)[0]
        return self.norm(x)


class GemmaDraft(nn.Module):
    """Read-only Gemma assistant. Committed tokens always come from the target."""

    def __init__(self, config, target):
        super().__init__()
        args = ModelArgs.from_dict(config["text_config"])
        width = config["backbone_hidden_size"]
        if (
            config.get("use_ordered_embeddings")
            or not args.tie_word_embeddings
            or args.num_kv_shared_layers != args.num_hidden_layers
            or args.hidden_size_per_layer_input
            or args.enable_moe_block
        ):
            raise ValueError("Only dense, all-query Gemma 4 assistants are supported")
        # Only target embeddings, hidden states and attention KV are consumed.
        # The 26B target has MoE layers and its assistant has dense layers.
        if (
            width != target.hidden_size
            or target.num_kv_shared_layers
            or target.hidden_size_per_layer_input
            or not target.tie_word_embeddings
            or any(
                getattr(args, k) != getattr(target, k)
                for k in (
                    "vocab_size",
                    "head_dim",
                    "global_head_dim",
                    "num_key_value_heads",
                    "num_global_key_value_heads",
                    "sliding_window",
                )
            )
        ):
            raise ValueError("Assistant dimensions do not match the target decoder")
        self.pre_projection = nn.Linear(width * 2, args.hidden_size, bias=False)
        self.model = _QueryDecoder(args)
        self.post_projection = nn.Linear(args.hidden_size, width, bias=False)
        self._sliding = max(i for i, t in enumerate(target.layer_types) if t == "sliding_attention")
        self._full = max(i for i, t in enumerate(target.layer_types) if t == "full_attention")
        self._window = target.sliding_window

    @classmethod
    def from_path(cls, path, net, bits=4, *, use_packed=True):
        from .mac.assets import packed_assistant

        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        if config.get("model_type") not in ("gemma4_assistant", "gemma4_unified_assistant"):
            raise ValueError("Expected a Gemma assistant checkpoint")
        if bits not in (4, 8, 16):
            raise ValueError("Choose a draft precision of 4, 8 or 16 bits")
        draft = cls(config, net.args)
        compact = packed_assistant(path, check=True) if use_packed and bits == 4 else None
        if compact is not None:
            nn.quantize(draft, group_size=64, bits=bits)
            weights = mapped_file(compact, owned=True)
            draft.load_weights(list(weights.items()), strict=True)
        else:
            if not (path / "model.safetensors").is_file():
                raise FileNotFoundError(
                    "Restore the assistant source with fetch_assistants.py --source"
                )
            weights = mapped_file(path / "model.safetensors", owned=True)
            draft.load_weights(list(weights.items()), strict=True)
            if bits != 16:
                nn.quantize(draft, group_size=64, bits=bits)
        draft.eval()
        mx.eval(draft.parameters())
        return draft

    def propose(self, net, cache, token, hidden, depth):
        # The draft is single-position. Position and target KV stay fixed while
        # the hidden state is fed back from the previous proposal.
        position = cache[self._full].offset
        if position != cache[self._sliding].offset:
            raise ValueError("Target cache positions differ")
        local = dense_kv(cache[self._sliding])
        kv = {
            "sliding_attention": tuple(a[:, :, -self._window :, :] for a in local),
            "full_attention": dense_kv(cache[self._full]),
        }
        ids = mx.array([[token]])
        proposals = []
        for i in range(depth):
            embedding = net.model.embed_tokens(ids) * net.model.embed_scale
            x = self.pre_projection(mx.concatenate([embedding, hidden], axis=-1))
            h = self.model(x, kv, position)
            ids = mx.argmax(self.model.embed_tokens.as_linear(h), axis=-1).astype(mx.int32)
            proposals.append(ids)
            if i + 1 < depth:
                hidden = self.post_projection(h)
        return mx.concatenate(proposals, axis=-1)


def rollback(cache, rejected):
    """Undo a suffix of a just-appended verification batch, including after wrap."""
    if not rejected:
        return
    for c in cache:
        if isinstance(c, PackedWindow):
            rollback(c.parts, rejected)
        elif isinstance(c, RotatingKVCache):
            # MLX 0.32 puts rotated KV back in time order for a multi-token
            # append. Its public trim() refuses a full window, so remove only
            # the speculative suffix and leave the valid history intact.
            keys, values, offset, keep, window, end = c.state
            if end != keys.shape[2] or not 0 < rejected < end or keep:
                raise RuntimeError("Expected a chronological multi-token KV append")
            cut = end - rejected
            c.state = (
                keys[:, :, :cut, :],
                values[:, :, :cut, :],
                offset - rejected,
                keep,
                window,
                cut,
            )
        elif not isinstance(c, (KVCache, QuantizedKVCache)) or c.trim(rejected) != rejected:
            raise RuntimeError("Unsupported cache for speculative rollback")


def head(net, h):
    scores = net.model.embed_tokens.as_linear(h)
    if net.final_logit_softcapping is not None:
        scores = logit_softcap(net.final_logit_softcapping, scores)
    return scores


def accepted_count(draft, verified):
    if len(verified) != len(draft) + 1:
        raise ValueError("Target must predict one extra token")
    return next((i for i, t in enumerate(draft) if t != verified[i]), len(draft))


def repeat_proposal(prefix, seed, budget):
    """Propose a short continuation of the longest repeated token suffix.

    Search only this session's own history. A candidate must have at least
    three matching tokens and a known continuation. Prefer recent ties and
    shorten weak proposals to limit wasted target computation.
    """
    if budget < 1 or len(prefix) < 4:
        return []
    best = 2
    candidate = []
    n = len(prefix)
    # C-level list.index avoids a Python loop over the whole context.
    first = 2
    while first < n - 1:
        try:
            end = prefix.index(seed, first, n - 1)
        except ValueError:
            break
        first = end + 1
        if prefix[end - 2 : end] != prefix[-2:]:
            continue
        length = 3
        while length < min(32, end + 1) and prefix[end - length] == prefix[n - length]:
            length += 1
        if length >= best:
            best = length
            count = min(budget, 1 << min(3, length - 3))
            candidate = prefix[end + 1 : end + 1 + count]
    return candidate


@dataclass
class DecodeStats:
    prompt_tokens: int = 0
    reused: int = 0
    generated: int = 0
    proposed: int = 0
    accepted: int = 0
    lookup_accepted: int = 0
    lookup_proposed: int = 0
    passes: int = 0
    ttft: float = 0.0
    elapsed: float = 0.0
    tps: float = 0.0
    ended: bool = False
    reasoning_tokens: int = 0
    reasoning_limited: bool = False
    cycles: list = field(default_factory=list)


class Session:
    """Greedy text session with exact-prefix reuse and bounded prefill chunks."""

    def __init__(
        self,
        model,
        eos,
        assistant=None,
        depth=3,
        chunk=128,
        context=8192,
        kv_bits=16,
        kv_group=64,
        lookup=0,
    ):
        if not 0 <= depth <= 8 or not 1 <= chunk <= 1024 or context < 2 or not 0 <= lookup <= 8:
            raise ValueError("Invalid depth, chunk size or context")
        if not model.args.tie_word_embeddings:
            raise ValueError("Expected a tied Gemma decoder")
        self.model = model
        self.kv_bits = kv_bits
        self.kv_group = kv_group
        self.eos = set(eos)
        self.assistant = assistant
        self.depth = depth if assistant is not None else 0
        self.lookup = lookup
        self.chunk = chunk
        self.context = min(context, model.args.max_position_embeddings)
        self.stats = DecodeStats()
        self.reset()

    def reset(self):
        self.cache = make_cache(self.model, self.kv_bits, self.kv_group)
        self.prefix = []

    def _prefill(self, ids):
        from .gemma_prefill import prefill

        n = len(self.prefix)
        if n >= len(ids) or ids[:n] != self.prefix:
            self.reset()
            n = 0
        self.stats.reused = n
        last = prefill(self.model, ids[n:], self.cache, self.chunk)
        self.prefix = ids.copy()
        return int(mx.argmax(head(self.model, last)).item()), last

    def generate(self, ids, limit):
        ids = list(ids)
        if not ids or limit < 1 or len(ids) + limit > self.context:
            raise ValueError(
                f"Need {len(ids) + limit} positions within a {self.context} token context"
            )
        stats = self.stats = DecodeStats(prompt_tokens=len(ids))
        start = time.perf_counter()
        complete = False
        try:
            seed, hidden = self._prefill(ids)
            stats.ttft = time.perf_counter() - start
            while stats.generated < limit and seed not in self.eos:
                stats.generated += 1
                yield seed
                remaining = limit - stats.generated
                if not remaining:
                    break
                copied = (
                    repeat_proposal(self.prefix, seed, min(self.lookup, remaining - 1))
                    if self.lookup
                    else []
                )
                k = len(copied) or min(self.depth, remaining - 1)
                inputs = mx.array([[seed]])
                if copied:
                    inputs = mx.array([[seed, *copied]])
                elif k:
                    proposals = self.assistant.propose(self.model, self.cache, seed, hidden, k)
                    inputs = mx.concatenate([inputs, proposals], axis=-1)
                states = self.model.model(inputs, cache=self.cache)
                decisions = mx.argmax(head(self.model, states), axis=-1)
                mx.eval(decisions, inputs, [c.state for c in self.cache])
                candidates = inputs[0, 1:].tolist()
                truth = decisions[0].tolist()
                matched = accepted_count(candidates, truth)
                # Stop at the first end token even if more candidates matched.
                if any(t in self.eos for t in truth[:matched]):
                    matched = next(i for i in range(matched) if truth[i] in self.eos)
                rollback(self.cache, k - matched)
                stats.passes += 1
                stats.proposed += k
                stats.accepted += matched
                if copied:
                    stats.lookup_proposed += k
                    stats.lookup_accepted += matched
                stats.cycles.append(matched)
                self.prefix.extend([seed] + truth[:matched])
                seed = truth[matched]
                hidden = states[:, matched : matched + 1, :]
                for token in truth[:matched]:
                    stats.generated += 1
                    yield token
            stats.ended = seed in self.eos
            complete = True
        finally:
            stats.elapsed = time.perf_counter() - start
            stats.tps = max(0, stats.generated - 1) / max(1.0e-9, stats.elapsed - stats.ttft)
            if not complete:
                self.reset()
