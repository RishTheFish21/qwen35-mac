"""Choose complete binary blocks by their effect on the final token distribution."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from .distill import forward_kl
from .runtime import NanoQuantLinear, load


def choose_blocks(model, alternative, ids, count, strategy="greedy"):
    """Greedy full-model KL search with prefix reuse. Only for dense causal decoders."""
    blocks = model.model.layers
    if not 1 <= count <= len(blocks):
        raise ValueError("Choose between one and all blocks")
    hidden = model.model.embed_tokens(ids)
    # Read all context positions but score only every eighth output and the last.
    positions = mx.array(sorted(set([*range(7, ids.shape[1], 8), ids.shape[1]-1])))

    def logits(x):
        x = model.model.norm(x[:, positions, :])
        if model.args.tie_word_embeddings:
            return model.model.embed_tokens.as_linear(x)
        return model.lm_head(x)

    def prefixes(saved):
        for block in blocks[len(saved)-1:]:
            saved.append(block(saved[-1], mask="causal"))
        mx.eval(saved)
        return saved

    cache = prefixes([hidden])
    target = logits(cache[-1])
    mx.eval(target)
    pending = set(range(len(blocks)))
    for step in range(count):
        scores = {}
        candidates = sorted(pending) if strategy == "greedy" else [
            (2*step + 1)*len(blocks)//(2*count)]
        for i in candidates:
            state = alternative.model.layers[i](cache[i], mask="causal")
            # Include interactions with all previously accepted downstream blocks.
            for block in blocks[i+1:]:
                state = block(state, mask="causal")
            loss = forward_kl(logits(state), target, 1.).item()
            if not math.isfinite(loss):
                raise ValueError(f"Nonfinite loss when replacing block {i}")
            scores[i] = loss
        pick = min(scores, key=scores.get)
        pending.remove(pick)
        blocks[pick] = alternative.model.layers[pick]
        yield dict(block=pick, kl=scores[pick], candidates=scores)
        if step+1 < count:
            cache = prefixes(cache[:pick+1])


def hybrid(baseline, source, output, calibration, *, counts, chunk=128, samples=2,
           strategy="greedy"):
    """Build models with specified counts of binary blocks. Other blocks stay 4-bit."""
    start = time.monotonic()
    baseline, source, output = map(Path, (baseline, source, output))
    if not counts or min(counts) < 1 or samples < 1 or chunk < 1:
        raise ValueError("Expected positive counts, samples and context length")
    if strategy not in ("greedy", "uniform") or (strategy == "uniform" and len(counts) != 1):
        raise ValueError("Use greedy selection or uniform with a single count")
    destinations = {n: output.with_name(f"{output.name}-{n}") for n in counts}
    for path in destinations.values():
        if path.exists():
            raise FileExistsError(path)
    config = json.loads((baseline/"config.json").read_text())
    alt = json.loads((source/"config.json").read_text())
    if (config["model_type"] not in ("qwen2", "llama") or "nanoquant" in config
            or config.get("quantization") != dict(bits=4, group_size=64, mode="affine")
            or config.get("use_sliding_window") or config.get("layer_types")
            or (config.get("sliding_window") and config["model_type"] == "llama")):
        raise ValueError("Expected dense Qwen2 or Llama with plain 4-bit affine groups of 64")
    model, tok = load(baseline)
    alternative, other = load(source)
    if (model.args != alternative.args or tok.get_vocab() != other.get_vocab()
            or max(counts) > len(model.layers)):
        raise ValueError("Check model, tokenizer and block count")
    for k in ("weight","scales","biases"):
        if not mx.array_equal(model.model.embed_tokens[k], alternative.model.embed_tokens[k]).item():
            raise ValueError(f"Embedding {k} differs. Use models built from the same weights")
    specs = alt["nanoquant"]["layers"]
    for block in alternative.layers:
        if sum(isinstance(m, NanoQuantLinear) for m in block.modules()) != 7:
            raise ValueError("Source must have all seven projections packed in each block")
    text = Path(calibration).read_text()
    tokens = tok.encode(text)
    if len(tokens) < chunk*samples:
        raise ValueError("Calibration text too short for disjoint samples")
    starts = [i*len(tokens)//samples for i in range(samples)]
    ids = mx.array([tokens[i:i+chunk] for i in starts])
    history = []
    selected = set()
    for result in choose_blocks(model, alternative, ids, max(counts), strategy):
        selected.add(result["block"])
        history.append(result)
        print(f"Selected {len(selected)} blocks, added {result['block']}, KL {result['kl']:.5g}",flush=True)
        if len(selected) not in destinations:
            continue
        path = destinations[len(selected)]
        path.mkdir(parents=True)
        for file in baseline.iterdir():
            if file.suffix in (".json",".model",".txt",".jinja") and not file.name.endswith(".index.json"):
                shutil.copyfile(file,path/file.name)
        layers = {name: dims for name,dims in specs.items() if int(name.split(".")[2]) in selected}
        config["nanoquant"] = dict(version=1, layers=layers, source="hybrid")
        (path/"config.json").write_text(json.dumps(config,indent=2))
        model.save_weights(str(path/"model.safetensors"))
        # Count scales, offsets and padding. Exclude norms, biases, embedding and head.
        stored = params = 0
        for block in model.layers:
            for name, m in block.named_modules():
                if not name.endswith("_proj"):
                    continue
                params += (m.scale_pre.size * m.scale_post.size if isinstance(m,NanoQuantLinear)
                           else m.weight.size*8)
                stored += sum(t.nbytes for k,t in tree_flatten(m.parameters()) if k!="bias")
        report = dict(source=source.name, baseline=baseline.name, strategy=strategy,
                      device=mx.device_info()["device_name"],
                      seconds=time.monotonic()-start, projections=len(layers), binary_blocks=sorted(selected),
                      weight_bytes=(path/"model.safetensors").stat().st_size,
                      effective_projection_bits=stored*8/params, calibration_offsets=starts, chunk=chunk,
                      corpus_sha256=hashlib.sha256(text.encode()).hexdigest(), kl=result["kl"])
        (path/"build.json").write_text(json.dumps(report,indent=2))
        (path/"selection.json").write_text(json.dumps(history,indent=2))
