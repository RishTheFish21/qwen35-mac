"""Global scale-only reconstruction against teacher token distributions."""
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
from mlx.utils import tree_flatten, tree_map

from .runtime import NanoQuantLinear, load
from .dialogue import dialogue_batches, response_loss


def forward_kl(student, teacher, temperature):
    t = nn.log_softmax(teacher.astype(mx.float32) / temperature, axis=-1)
    s = nn.log_softmax(student.astype(mx.float32) / temperature, axis=-1)
    return temperature**2 * mx.mean(mx.sum(mx.exp(t) * (t - s), axis=-1))


def enable_scales(model):
    model.freeze()
    for layer in model.modules():
        if isinstance(layer, NanoQuantLinear):
            for key in ("scale_pre", "scale_mid", "scale_post"):
                if key in layer:
                    layer[key] = layer[key].astype(mx.float32)
                    layer.unfreeze(keys=[key])
    if not tree_flatten(model.trainable_parameters()):
        raise ValueError("No NanoQuant scales found")


def teacher_targets(teacher, batches, budget=768 << 20):
    """Cache pre-head states for models with a plain linear output projection."""
    total = sum(seq.size for seq in batches)
    if (teacher.args.model_type in ("qwen2", "llama")
            and total * teacher.args.hidden_size * 4 <= budget):
        head = (teacher.model.embed_tokens.as_linear if teacher.args.tie_word_embeddings
                else teacher.lm_head)
        hidden = []
        for batch in batches:
            h = teacher.model(batch)
            mx.eval(h)
            hidden.append(h)
        return lambda i: head(hidden[i]), sum(h.nbytes for h in hidden)

    cache = {}
    used = 0
    for i, batch in enumerate(batches):
        if used + batch.size * teacher.args.vocab_size * 4 > budget:
            break
        cache[i] = teacher(batch)
        mx.eval(cache[i])
        used += cache[i].nbytes
    return lambda i: cache[i] if i in cache else teacher(batches[i]), used


def distill(base, source, dest, calibration, epochs=4, lr=2e-5, temperature=1., seed=0,
            chunk=128, dialogues=False):
    start = time.monotonic()
    source, dest = Path(source), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    if epochs < 1 or chunk < 1 or not (math.isfinite(lr) and lr > 0
                                      and math.isfinite(temperature) and temperature > 0):
        raise ValueError("Require positive epochs, chunk size, LR and temperature")
    mx.reset_peak_memory()
    teacher, tok = load(base)
    student, student_tok = load(source)
    text = Path(calibration).read_text()
    ids = tok.encode(text)
    if not ids or ids != student_tok.encode(text) or tok.get_vocab() != student_tok.get_vocab():
        raise ValueError("Use matching tokenizers and nonempty calibration text")
    if teacher.args.vocab_size != student.args.vocab_size:
        raise ValueError("Output vocabulary sizes differ")
    if dialogues:
        turns = dialogue_batches(tok, text)
        batches = [row[0] for row in turns]
        if any(b.shape[1] > getattr(teacher.args,"max_position_embeddings",32768) for b in batches):
            raise ValueError("Conversation exceeds context window")
    else:
        batches = [mx.array([ids[i:i+chunk]]) for i in range(0, len(ids), chunk)]
    enable_scales(student)
    # Use FP32 masters for Adam. Recompute KL after the final FP16 cast.
    def objective(model, batch, target):
        if dialogues:
            logits, labels, mask = target
            return response_loss(model(batch), logits, labels, mask, temperature)
        return forward_kl(model(batch), target, temperature)

    teacher_logits, cache_bytes = teacher_targets(teacher, batches)
    del teacher
    mx.clear_cache()

    def target(i):
        logits = teacher_logits(i)
        return (logits, *turns[i][1:]) if dialogues else logits

    def score():
        total = 0.
        for i, seq in enumerate(batches):
            weight = seq.shape[0] if dialogues else seq.shape[1]
            total += weight * objective(student, seq, target(i)).item()
        return total / (sum(b.shape[0] for b in batches) if dialogues else len(ids))

    rng = random.Random(seed)
    optimizer = optim.Adam(optim.cosine_decay(lr, epochs*len(batches)))
    step = nn.value_and_grad(student, objective)

    def gradients(batch, target_data):
        if not dialogues or batch.shape[0] == 1:
            return step(student, batch, target_data)
        # Bound peak backward memory to a single turn. Accumulate the mean
        # gradient, preserving one Adam update per group of conversations.
        acc = None
        total = 0.
        for j in range(batch.shape[0]):
            parts = tuple(t[j:j+1] for t in target_data)
            loss, grad = step(student, batch[j:j+1], parts)
            total = total + loss
            acc = grad if acc is None else tree_map(lambda a, b: a+b, acc, grad)
            mx.eval(total, acc)
        return total / batch.shape[0], tree_map(lambda g: g/batch.shape[0], acc)

    metric = "response_loss" if dialogues else "forward_kl"
    scores = [score()]
    best = student.trainable_parameters()
    print(f"Initial {metric} {scores[0]:.5f}", flush=True)
    for epoch in range(epochs):
        order = list(range(len(batches)))
        rng.shuffle(order)
        for i in order:
            loss, grads = gradients(batches[i], target(i))
            optimizer.update(student, grads)
            mx.eval(loss, student.trainable_parameters(), optimizer.state)
            if not math.isfinite(loss.item()):
                raise ValueError("Nonfinite distillation loss")
        value = score()
        if value < min(scores):
            best = student.trainable_parameters()
        scores.append(value)
        print(f"Epoch {epoch+1} {metric} {value:.5f}", flush=True)
    student.update(best)
    for layer in student.modules():
        if isinstance(layer, NanoQuantLinear):
            for key in ("scale_pre", "scale_mid", "scale_post"):
                if key in layer:
                    layer[key] = layer[key].astype(mx.float16)
    deployed = score()
    if not math.isfinite(deployed):
        raise ValueError("Nonfinite deployed loss")
    dest.mkdir(parents=True)
    for file in source.iterdir():
        if file.suffix in (".json", ".model", ".txt", ".jinja") and not file.name.endswith(".index.json"):
            shutil.copyfile(file, dest / file.name)
    student.save_weights(str(dest / "model.safetensors"))
    report = json.loads((source / "build.json").read_text())
    if "distillation" in report:
        report.setdefault("prior_distillation", []).append(report.pop("distillation"))
    report.update(weight_bytes=(dest / "model.safetensors").stat().st_size,
                  distillation=dict(source=source.name, epochs=epochs, lr=lr, seed=seed,
                      temperature=temperature, tokens=sum(int(mx.sum(row[2]).item()) for row in turns) if dialogues else len(ids),
                      chunk=None if dialogues else chunk, metric=metric, losses=scores,
                      deployed_loss=deployed, seconds=time.monotonic()-start,
                      target_cache_bytes=cache_bytes, peak_mlx_bytes=mx.get_peak_memory(),
                      corpus_sha256=hashlib.sha256(text.encode()).hexdigest()))
    (dest / "build.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {dest} with FP16 {metric} {deployed:.5f}")
