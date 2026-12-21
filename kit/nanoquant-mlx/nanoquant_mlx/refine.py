"""Experimental sequential block reconstruction for standard dense decoders."""
import json
from pathlib import Path
import shutil
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from .runtime import load, NanoQuantLinear


def refine(base, source, dest, calibration, epochs=8, lr=1e-4):
    """Optimize outer scales, propagating quantization error from earlier blocks."""
    start = time.monotonic()
    source, dest = Path(source), Path(dest)
    if dest.exists() or epochs < 1 or lr <= 0:
        raise ValueError("Choose a fresh output directory and positive epochs and learning rate")
    config = json.loads((source/"config.json").read_text())
    if config["model_type"] not in ("llama", "qwen2") or "nanoquant" not in config:
        raise ValueError("Expected a Qwen2 or Llama NanoQuant checkpoint")
    teacher, tok = load(base)
    student, _ = load(source, backend="reference")
    ids = tok.encode(Path(calibration).read_text())
    if not ids:
        raise ValueError("Empty calibration corpus")
    segments = [mx.array([ids[i:i+128]]) for i in range(0,len(ids),128)]
    x = [teacher.model.embed_tokens(s) for s in segments]
    y = [student.model.embed_tokens(s) for s in segments]
    losses = []
    for i, (t, block) in enumerate(zip(teacher.layers, student.layers, strict=True)):
        x = [t(a, mask="causal") for a in x]
        mx.eval(x)
        block.freeze()
        for layer in block.modules():
            if isinstance(layer, NanoQuantLinear):
                layer.scale_pre = layer.scale_pre.astype(mx.float32)
                layer.scale_post = layer.scale_post.astype(mx.float32)
                layer.unfreeze(keys=["scale_pre", "scale_post"])
        if tree_flatten(block.trainable_parameters()):
            optimizer = optim.Adam(learning_rate=lr)

            def objective(module, inputs, target):
                output = module(inputs, mask="causal")
                return mx.mean(mx.square(output.astype(mx.float32)-target.astype(mx.float32)))

            step = nn.value_and_grad(block, objective)
            best_loss = float("inf")
            for epoch in range(epochs+1):
                loss = sum(objective(block, a, b) for a,b in zip(y,x)) / len(y)
                value = loss.item()
                if epoch == 0:
                    initial = value
                if value < best_loss:
                    best_loss, best = value, block.trainable_parameters()
                if epoch < epochs:
                    for a,b in zip(y,x):
                        _, grad = step(block,a,b)
                        optimizer.update(block,grad)
                        mx.eval(block.trainable_parameters(),optimizer.state)
            if not best_loss < float("inf"):
                raise ValueError("Non-finite calibration error")
            block.update(best)
            for layer in block.modules():
                if isinstance(layer, NanoQuantLinear):
                    layer.scale_pre = layer.scale_pre.astype(mx.float16)
                    layer.scale_post = layer.scale_post.astype(mx.float16)
            print(f"Block {i} MSE {initial:.5g} -> {best_loss:.5g}",flush=True)
            losses.append(dict(block=i,initial=initial,best=best_loss))
        y = [block(a, mask="causal") for a in y]
        mx.eval(y)
    dest.mkdir(parents=True)
    for file in source.iterdir():
        if file.suffix in (".json",".model",".txt",".jinja") and not file.name.endswith(".index.json"):
            shutil.copyfile(file,dest/file.name)
    student.save_weights(str(dest/"model.safetensors"))
    report = json.loads((source/"build.json").read_text())
    report.update(refinement=dict(epochs=epochs,lr=lr,losses=losses,seconds=time.monotonic()-start),
                  weight_bytes=(dest/"model.safetensors").stat().st_size)
    (dest/"build.json").write_text(json.dumps(report,indent=2))
