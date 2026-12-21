"""Single-session, prompt-only checkpoints for the frozen Qwen4 prefill.

MLX tensors here are functional values. All subsequent state transitions bind new
tensors. Never take a checkpoint after any generated token or serialize it.
"""

from __future__ import annotations

import hashlib
from copy import copy

import numpy as np
from nanoquant_mlx import active_prompt_pipeline as pipeline
from q35_protocol import canonical

CHUNK = 96
MAX_LENGTH = 8192
STATE_LIMIT = 256 * (1 << 20)
FIELDS = ("delta", "conv", "lexical_conv", "history", "key", "value", "groups", "tail")


def boundary(n):
    if type(n) is not int or n < pipeline.MINIMUM or n > MAX_LENGTH:
        raise ValueError("Long public prefill required")
    # Protect the question even when the public prompt ends near a chunk boundary.
    return (n - 48) // CHUNK * CHUNK


def validate(states):
    if len(states) != 40 or any(
        tuple(vars(s)) != FIELDS or type(s.history) is not tuple for s in states
    ):
        raise ValueError("Unsupported decoder state")


def tensor_bytes(states):
    return sum(t.nbytes for state in states for t in state.arrays())


def state_digest(states, pos, logits=None):
    """Diagnostic over public prompt states only. Excludes mutable expert caches."""
    import mlx.core as mx

    validate(states)
    h = hashlib.sha256(canonical([pos, len(states)]))

    def add(a):
        h.update(canonical([str(a.dtype), list(a.shape)]))
        if a.dtype == mx.bfloat16:
            a = mx.view(a, mx.uint16)
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())

    for state in states:
        h.update(
            canonical(
                [state.history, [k for k, v in vars(state).items() if v is not None]]
            )
        )
        for t in state.arrays():
            add(t)
    if logits is not None:
        add(logits)
    return h.hexdigest()


class Tap:
    """Capture before a specified chunk. All arithmetic uses the original block."""

    def __init__(self, block, cut, pieces):
        self.block = block
        self.cut = cut
        self.pieces = pieces

    def __getattr__(self, key):
        return getattr(self.block, key)

    def prepare(self, h, ids, state, pos, long_context, trace, *, direct=False):
        if pos == self.cut:
            if len(self.pieces) != self.block.i:
                raise ValueError("Incomplete or repeated layer checkpoint")
            self.pieces.append(copy(state))
        return self.block.prepare(
            h, ids, state, pos, long_context, trace, direct=direct
        )


class Checkpoint:
    """One document, one owner and one model. No disk serialization."""

    def __init__(self, net, scope, effort):
        if (
            scope is None
            or effort not in ("low", "high", "xhigh", "off")
            or net.context < MAX_LENGTH
            or net.prompt_span != MAX_LENGTH
            or not net.prefetch_prompt
            or len(net.layers) != 40
        ):
            raise ValueError("Invalid session or model")
        self.net = net
        self.scope = scope
        self.effort = effort
        self.context = net.context
        self.store = net.store
        self.blocks = tuple(net.layers)
        self.closed = False
        self.prefix = ()
        self.pieces = ()
        self.nbytes = 0

    def __getstate__(self):
        raise TypeError("Session state is memory-only")

    def close(self):
        self.closed = True
        self.prefix = ()
        self.pieces = ()
        self.nbytes = 0
        self.scope = None
        self.store = None
        self.blocks = ()
        self.net = None

    def check(self, net, scope, effort, ids, chunk):
        if (
            self.closed
            or self.net is not net
            or self.store is not net.store
            or self.scope is not scope
            or effort != self.effort
            or self.context != net.context
            or chunk != CHUNK
            or net.offset
            or net.prompt_span != MAX_LENGTH
            or not net.prefetch_prompt
            or len(net.layers) != 40
            or any(a is not b for a, b in zip(self.blocks, net.layers, strict=True))
            or not ids
            or len(ids) > MAX_LENGTH
            or len(ids) > net.context
            or any(
                type(i) is not int or not 0 <= i < net.store.layout.vocab for i in ids
            )
        ):
            raise ValueError("Mismatched or nonempty model session")
        validate(net.states)
        if any(s.arrays() or s.history for s in net.states):
            raise ValueError("Expected reset state")

    def capture(self, net, scope, effort, public_ids, *, chunk=CHUNK, cut=None):
        import mlx.core as mx

        try:
            self.check(net, scope, effort, public_ids, chunk)
            if self.prefix:
                raise ValueError("Already captured")
            latest = boundary(len(public_ids))
            if cut is None:
                cut = latest
            if type(cut) is not int or not 0 < cut <= latest or cut % CHUNK:
                raise ValueError("Invalid document boundary")
            pieces = []
            # Reuse all original block and state objects. Only the local view has taps.
            view = copy(net)
            view.layers = [Tap(b, cut, pieces) for b in net.layers]
            out = pipeline.prefill(
                view,
                public_ids,
                chunk=chunk,
                limit=MAX_LENGTH,
                minimum=pipeline.MINIMUM,
            )
            validate(pieces)
            if view.offset != len(public_ids) or any(not s.arrays() for s in pieces):
                raise ValueError("Missing checkpoint state")
            mx.eval([s.arrays() for s in pieces])
            size = tensor_bytes(pieces)
            if not 0 < size <= STATE_LIMIT:
                raise ValueError("Oversize checkpoint")
            self.nbytes = size
            net.offset = view.offset
            self.pieces = tuple(pieces)
            self.prefix = tuple(public_ids[:cut])
            return out
        except BaseException:
            self.close()
            net.reset()
            raise

    def branch(self, net, scope, effort, public_ids, *, chunk=CHUNK):
        try:
            self.check(net, scope, effort, public_ids, chunk)
            cut = len(self.prefix)
            if (
                not cut
                or len(public_ids) <= cut
                or tuple(public_ids[:cut]) != self.prefix
            ):
                raise ValueError("Nonmatching public prefix")
            validate(self.pieces)
            net.states = [copy(state) for state in self.pieces]
            net.offset = cut
            out = net.prefill(public_ids[cut:], chunk=chunk)
            if net.offset != len(public_ids):
                raise ArithmeticError("Partial branch")
            return out
        except BaseException:
            self.close()
            net.reset()
            raise
