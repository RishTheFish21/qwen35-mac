"""Block-by-block reconstruction on Apple silicon. See Algorithm 1, Chong et al."""
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from .calibration import collect
from .checkpoint import pack, PROJECTIONS
from .runtime import NanoQuantLinear, load
from .solver import factorize, rank_for, sign


def ste(x):
    # Exactly binary forward, identity Jacobian on the latent weights.
    return mx.stop_gradient(sign(x)) + (x - mx.stop_gradient(x))


class TrainableFactors(nn.Module):
    def __init__(self, dense, factors):
        super().__init__()
        self.u, self.v, self.scale_pre, self.scale_post = factors
        if "bias" in dense:
            self.bias = dense.bias.astype(mx.float32)

    def __call__(self, x):
        h = (x * self.scale_pre) @ ste(self.v).T
        y = (h @ ste(self.u).T) * self.scale_post
        return y + self.bias if "bias" in self else y

    def harden(self):
        out, rank = self.u.shape
        layer = NanoQuantLinear(self.v.shape[1], out, rank, "bias" in self)
        layer.U, layer.V = pack(self.u), pack(self.v)
        for key in ("scale_pre", "scale_post", "bias"):
            if key in self:
                layer[key] = self[key].astype(mx.float16)
        return layer


def projections(block):
    return {n: layer for n, layer in block.named_modules()
            if n.endswith(PROJECTIONS) and isinstance(layer, (nn.Linear, TrainableFactors))}


def tune(block, inputs, targets, importance, epochs, lr, seed):
    """Optimize only unfrozen tensors. Save the best epoch including the initial state."""
    def objective(module, x, target):
        pred = module(x, mask="causal").astype(mx.float32)
        return mx.mean(mx.square(pred-target.astype(mx.float32))*importance)

    def score():
        # Force each segment before advancing so activations do not accumulate.
        total = sum(x.shape[1]*objective(block, x, t).item() for x, t in zip(inputs, targets))
        return total/sum(x.shape[1] for x in inputs)

    step = nn.value_and_grad(block, objective)
    rng = random.Random(seed)
    best = block.trainable_parameters()
    initial = best_loss = score()
    if epochs:
        optimizer = optim.Adam(optim.cosine_decay(lr, len(inputs)*epochs))
    for _ in range(epochs):
        order = list(range(len(inputs)))
        rng.shuffle(order)
        for i in order:
            _, grad = step(block, inputs[i], targets[i])
            optimizer.update(block, grad)
            mx.eval(block.trainable_parameters(), optimizer.state)
        error = score()
        if not math.isfinite(error):
            raise ValueError("Nonfinite block loss")
        if error < best_loss:
            best_loss, best = error, block.trainable_parameters()
    block.update(best)
    return dict(initial=initial, best=best_loss)


def restore_block(block, file, signature):
    weights, metadata = mx.load(str(file), return_metadata=True)
    if metadata["signature"] != signature:
        raise ValueError(f"Source or settings changed since {file} was saved")
    updates = []
    for name, layer in projections(block).items():
        out, inp = layer.weight.shape
        rank = weights[name+".V"].shape[0]
        updates.append((name, NanoQuantLinear(inp, out, rank, "bias" in layer)))
    block.update_modules(tree_unflatten(updates))
    block.load_weights(list(weights.items()))
    return json.loads(metadata["metrics"]), updates


def reconstruct(base, dest, calibration, *, bits=2., steps=32, seed=0, pre_epochs=1,
                post_epochs=2, pre_lr=1e-4, post_lr=2e-5, chunk=128, cholesky=False,
                progress=None):
    start = time.monotonic()
    base, dest = Path(base), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    if (min(pre_epochs, post_epochs) < 0 or chunk < 2 or steps < 1 or not 0 < bits <= 4
            or not all(math.isfinite(v) and v > 0 for v in (pre_lr, post_lr))):
        raise ValueError("Invalid training parameters")
    cfg = json.loads((base/"config.json").read_text())
    if cfg["model_type"] not in ("qwen2", "llama") or cfg.get("quantization") or cfg.get("quantization_config"):
        raise ValueError("Expected an unquantized Qwen2 or Llama text checkpoint")
    text = Path(calibration).read_text()
    settings = dict(bits=bits, steps=steps, seed=seed, pre_epochs=pre_epochs,
                    post_epochs=post_epochs, pre_lr=pre_lr, post_lr=post_lr, chunk=chunk,
                    cholesky=cholesky, calibration=hashlib.sha256(text.encode()).hexdigest())
    if progress:
        progress = Path(progress)
        if progress.resolve() == dest.resolve():
            raise ValueError("Use separate progress and output directories")
        progress.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha256(json.dumps(settings,sort_keys=True).encode())
        for file in sorted(base.iterdir()):
            if file.suffix in (".safetensors", ".json", ".model", ".txt"):
                fingerprint.update(file.name.encode())
                with file.open("rb") as handle:
                    while data := handle.read(4 << 20):
                        fingerprint.update(data)
        signature = fingerprint.hexdigest()
    mx.reset_peak_memory()
    mx.random.seed(seed)
    stats = collect(base, text, None, chunk=chunk)
    mx.clear_cache()
    teacher, tok = load(base)
    # Share immutable arrays until a student block is cast or updated.
    student = type(teacher)(teacher.args)
    student.update(teacher.parameters())
    student.eval()
    student.set_dtype(mx.float16)
    student.model.embed_tokens = student.model.embed_tokens.to_quantized(group_size=64, bits=4)
    if "lm_head" in student:
        student.lm_head = student.lm_head.to_quantized(group_size=64, bits=4)
    ids = tok.encode(text)
    batches = [mx.array([ids[i:i+chunk]]) for i in range(0, len(ids), chunk)]
    x = [teacher.model.embed_tokens(t) for t in batches]
    y = [student.model.embed_tokens(t) for t in batches]
    mx.eval(x, y)
    layers, log = {}, []
    packed_bytes = parameters = 0
    for i, (original, block) in enumerate(zip(teacher.layers, student.layers, strict=True)):
        prefix = f"model.layers.{i}."
        x = [original(a, mask="causal") for a in x]
        mx.eval(x)
        if progress:
            file = progress / f"block-{i:03d}.safetensors"
            if file.is_file():
                record, packed = restore_block(block, file, signature)
                if record["index"] != i:
                    raise ValueError(f"Wrong block index in {file}")
                for name, layer in packed:
                    layers[prefix+name] = [layer.V.shape[0],False]
                    parameters += layer.scale_pre.size*layer.scale_post.size
                    packed_bytes += sum(layer[k].nbytes for k in ("U","V","scale_pre","scale_post"))
                y = [block(a, mask="causal") for a in y]
                mx.eval(y)
                log.append(record)
                print(f"Restored block {i+1}/{len(student.layers)}", flush=True)
                continue
            # Replays must not depend on random draws in skipped blocks.
            mx.random.seed(seed+i)
        importance = mx.square(stats[prefix+"mlp.down_proj"][1].flatten())
        dense = projections(block)
        block.freeze()
        for layer in dense.values():
            layer.weight = layer.weight.astype(mx.float32)
            layer.unfreeze(keys=["weight"])
        before = tune(block, y, x, importance, pre_epochs, pre_lr, seed+i)
        # Materialize proxies for one transformer block only.
        replacements = []
        for name, layer in sorted(dense.items()):
            rank = rank_for(*layer.weight.shape, bits)
            factors = factorize(layer.weight, rank, steps, *stats[prefix+name],
                                latent=True, cholesky=cholesky)
            mx.eval(*factors)
            replacements.append((name, TrainableFactors(layer, factors)))
            layers[prefix+name] = [rank, False]
            parameters += layer.weight.size
        block.update_modules(tree_unflatten(replacements))
        # Block is frozen except for newly installed trainable factor modules.
        for _, pair in replacements:
            pair.unfreeze()
        initial = [(pair.u < 0, pair.v < 0) for _, pair in replacements]
        mx.eval(initial)
        after = tune(block, y, x, importance, post_epochs, post_lr, seed+i)
        changed = total = 0
        packed = []
        for (name, pair), (u, v) in zip(replacements, initial):
            changed += (mx.sum((pair.u < 0) != u) + mx.sum((pair.v < 0) != v)).item()
            total += pair.u.size + pair.v.size
            final = pair.harden()
            packed_bytes += sum(final[k].nbytes for k in ("U","V","scale_pre","scale_post"))
            packed.append((name, final))
        block.update_modules(tree_unflatten(packed))
        del initial, replacements, dense, pair, factors, u, v
        y = [block(a, mask="causal") for a in y]
        mx.eval(y)
        log.append(dict(index=i, dense=before, binary=after, signs_changed=changed, signs=total))
        if progress:
            partial = file.with_suffix(".partial.safetensors")
            mx.save_safetensors(str(partial), dict(tree_flatten(block.parameters())),
                                metadata=dict(signature=signature, metrics=json.dumps(log[-1])))
            partial.replace(file)
        print(f"Block {i+1}/{len(student.layers)} | weighted MSE {after['initial']:.4g} -> "
              f"{after['best']:.4g} | {changed} signs changed | {time.monotonic()-start:.1f}s "
              f"| peak MLX {mx.get_peak_memory()/1e9:.2f} GB", flush=True)
    cfg.update(quantization=dict(bits=4, group_size=64, mode="affine"),
               nanoquant=dict(version=1, layers=layers, source="reconstruct"))
    dest.mkdir(parents=True)
    for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
        if (base/name).is_file():
            shutil.copyfile(base/name, dest/name)
    (dest/"config.json").write_text(json.dumps(cfg, indent=2))
    student.save_weights(str(dest/"model.safetensors"))
    report = dict(device=mx.device_info()["device_name"], seconds=time.monotonic()-start,
                  weight_bytes=(dest/"model.safetensors").stat().st_size, projections=len(layers),
                  requested_bits=bits, effective_projection_bits=8*packed_bytes/parameters,
                  calibrated=True, seed=seed, steps=steps, pre_epochs=pre_epochs, post_epochs=post_epochs,
                  pre_lr=pre_lr, post_lr=post_lr, chunk=chunk, tokens=len(ids), blocks=log,
                  corpus_sha256=settings["calibration"], cholesky=cholesky,
                  peak_mlx_bytes=mx.get_peak_memory(), per_block_seed=bool(progress))
    (dest/"build.json").write_text(json.dumps(report,indent=2))
