"""Diagonal input and output-gradient statistics for local calibration."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
from .checkpoint import PROJECTIONS
from .runtime import load


class Probe(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def __call__(self, x):
        self.energy = mx.mean(mx.square(x.astype(mx.float32)), axis=(0, 1))
        return self.layer(x) + self.delta


def collect(path, text, blocks, chunk=128, shrinkage=0.2):
    model, tokenizer = load(path)
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise ValueError("Calibration requires at least two tokens")
    probes = {n: Probe(layer) for n, layer in model.named_modules()
              if isinstance(layer, nn.Linear) and n.endswith(PROJECTIONS) and ".layers." in n
              and (blocks is None or int(n.split(".layers.")[1].split(".")[0]) < blocks)}
    model.update_modules(tree_unflatten(list(probes.items())))
    sums = {}
    for offset in range(0, len(ids)-1, chunk):
        seq = mx.array(ids[offset:offset+chunk+1])[None, :]
        length = seq.shape[1] - 1

        def loss(deltas):
            for n, p in probes.items():
                p.delta = deltas[n]
            logits = model(seq[:, :-1]).astype(mx.float32)
            nll = nn.losses.cross_entropy(logits, seq[:, 1:], reduction="sum")
            return nll, {n: p.energy for n, p in probes.items()}

        # A distinct additive perturbation per token exposes d(loss)/d(output).
        zeros = {n: mx.zeros((1, length, p.layer.weight.shape[0]), p.layer.weight.dtype)
                 for n, p in probes.items()}
        (_, energies), grads = mx.value_and_grad(loss)(zeros)
        for n, grad in grads.items():
            a, b = sums.get(n, (0, 0))
            sums[n] = (a + length * energies[n],
                       b + mx.sum(mx.square(grad.astype(mx.float32)), axis=(0, 1)))
        mx.eval(sums)

    def scale(total):
        relative = total / mx.maximum(mx.mean(total), 1e-20)
        return mx.sqrt((1-shrinkage)*relative + shrinkage)

    stats = {n: (scale(a), scale(b)[:, None]) for n, (a, b) in sums.items()}
    mx.eval(stats)
    return stats
