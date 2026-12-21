"""Batch an active set of affine SwiGLU experts by bit width on Apple silicon."""
from collections import defaultdict

import mlx.core as mx
from mlx import nn


class _Groups:
    def __init__(self, banks, group):
        self.group = group
        batches = defaultdict(list)
        shape = None
        for index, (bits, (codes, scale, bias)) in enumerate(banks):
            if bits not in (2, 3, 4) or codes.dtype != mx.uint32 or scale.dtype != bias.dtype:
                raise ValueError("Expected affine 2/3/4-bit expert weights")
            if (codes.ndim != 2 or scale.ndim != 2 or scale.shape != bias.shape
                    or codes.shape[0] != scale.shape[0] or codes.shape[1]*32 != bits*group*scale.shape[1]):
                raise ValueError("Invalid expert matrix dimensions")
            current = (scale.shape[1] * group, scale.shape[0], scale.dtype)
            if shape is not None and current != shape:
                raise ValueError("Incompatible projection shapes")
            shape = current
            batches[bits].append(index)
        self.shape = shape
        self.ops = []
        self.rows = [None] * len(banks)
        permutation = []
        for bits, ids in batches.items():
            packed = [mx.stack([banks[i][1][j] for i in ids]) for j in range(3)]
            take = None if len(batches) == 1 else mx.array(ids)
            self.ops.append((bits, packed, take, mx.arange(len(ids), dtype=mx.uint32)))
            for slot, original in enumerate(ids):
                self.rows[original] = (bits, tuple(v[slot] for v in packed))
            permutation.extend(ids)
        self.restore = (None if permutation == list(range(len(banks))) else
                        mx.array(sorted(range(len(banks)), key=permutation.__getitem__)))
        mx.eval([op[1] for op in self.ops], [row[1] for row in self.rows])

    def matmul(self, x, row):
        bits, packed = self.rows[row]
        return mx.quantized_matmul(x, *packed, transpose=True, group_size=self.group, bits=bits)

    def __call__(self, x):
        values = []
        for bits, packed, take, indices in self.ops:
            inputs = x if take is None or x.ndim == 2 else x[take]
            values.append(mx.gather_qmm(inputs, *packed, rhs_indices=indices,
                                        transpose=True, group_size=self.group, bits=bits))
        y = values[0] if len(values) == 1 else mx.concatenate(values, axis=0)
        return y if self.restore is None else y[self.restore]


class RoutedGLU:
    """Prepack a fixed active set. Each input uses all K rows in supplied order.

    Pass K triples of (gate, up, down), each containing (bits, affine tensors).
    Rebuild when the active set changes. The caller retains the router and shared path.
    """
    def __init__(self, experts, group=64):
        if (not experts or group not in (32, 64, 128) or any(len(row) != 3 for row in experts)
                or any(len(op) != 2 or len(op[1]) != 3 for row in experts for op in row)):
            raise ValueError("Expected a nonempty set of expert triples")
        self.count = len(experts)
        self.fused = all(g[0] == u[0] for g, u, _ in experts)
        if self.fused:
            if any(a.shape != b.shape or a.dtype != b.dtype
                   for g, u, _ in experts for a, b in zip(g[1], u[1], strict=True)):
                raise ValueError("Mismatched fused matrices")
            fused = [(g[0], tuple(mx.concatenate([a, b], axis=0)
                                  for a, b in zip(g[1], u[1], strict=True)))
                     for g, u, _ in experts]
            self.gate = _Groups(fused, group)
        else:
            self.gate = _Groups([g for g, _, _ in experts], group)
            self.up = _Groups([u for _, u, _ in experts], group)
            if self.gate.shape != self.up.shape:
                raise ValueError("Different gate and up shapes")
        self.down = _Groups([d for _, _, d in experts], group)
        self.width, intermediate, dtype = self.gate.shape
        if self.down.shape != (intermediate // (2 if self.fused else 1), self.width, dtype):
            raise ValueError("Incompatible down projection")
        self.launches = len(self.gate.ops) + len(self.down.ops) + (0 if self.fused else len(self.up.ops))

    def __call__(self, x, scores, *, mode="auto"):
        if x.ndim != 2 or x.shape[1] != self.width or scores.shape != (x.shape[0], self.count):
            raise ValueError("Expected [tokens, hidden] and [tokens, active experts]")
        if mode not in ("auto", "gather", "matrix"):
            raise ValueError("Unknown route kernel")
        if mode == "matrix" or (mode == "auto" and x.shape[0] > 1):
            outputs = []
            for i in range(self.count):
                g = self.gate.matmul(x, i)
                if self.fused:
                    g, u = mx.split(g, 2, axis=-1)
                else:
                    u = self.up.matmul(x, i)
                outputs.append(self.down.matmul(nn.silu(g) * u, i) * scores[:, i:i+1])
            return sum(outputs)
        if self.fused:
            g, u = mx.split(self.gate(x), 2, axis=-1)
        else:
            g, u = self.gate(x), self.up(x)
        output = self.down(nn.silu(g) * u)
        return mx.sum(output * scores.T[..., None], axis=0)
