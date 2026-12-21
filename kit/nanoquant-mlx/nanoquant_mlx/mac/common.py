"""Low-peak execution helpers for the Gemma 4 text decoders."""

import json
import os
import sys
import time

import mlx.core as mx
from mlx_lm.models.gemma4_text import logit_softcap
from mlx_lm.utils import load_model, load_tokenizer

from nanoquant_mlx.mac.assets import GiB, MiB
from nanoquant_mlx.mac.policy import (
    STREAM_V2,
    STREAM_V2_ROWS,
    access_penalty,
    expert_policy,
    stream_v2_placement,
)
from nanoquant_mlx.runtime import classes


def limits():
    limit = int(os.environ.get("NQ_LIMIT_BYTES", "0"))
    if limit <= 0:
        raise RuntimeError("Start the GPU job through evals/midrange/guard.py")
    mx.set_cache_limit(128 * MiB)
    mx.set_memory_limit(max(512 * MiB, limit - 1024 * MiB))
    mx.reset_peak_memory()


def tokenizer(path):
    config = json.loads((path / "config.json").read_text())
    return load_tokenizer(path, eos_token_ids=config["eos_token_id"])


def prompt(tok, text):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return list(ids)


def storage(net, folder):
    """Retained checkpoint payload. Excludes the KV cache and temporary buffers."""
    from nanoquant_mlx.expert_stream import ActiveExperts
    from nanoquant_mlx.mac.assets import weight_stats
    from nanoquant_mlx.mapped import PagedLayer

    stats = weight_stats(folder)
    blocks = [b for b in net.layers if isinstance(b, PagedLayer)]
    experts = [getattr(b, "experts", None) for b in net.layers]
    readers = [e for e in experts if isinstance(e, ActiveExperts)]
    if readers and blocks:
        raise ValueError("Unexpected combination of expert and whole-block streaming")
    cold = sum(b.shard_size for b in blocks) + sum(e.released_bytes for e in readers)
    return dict(
        **stats,
        retained_bytes=stats["weight_bytes"] - cold,
        streamed_weight_bytes=cold,
        streamed_experts=len(readers),
        streamed_blocks=len(blocks),
        cached_experts=sum(len(e.resident) for e in readers),
    )


def bytes_requested(net):
    """Logical shard reads for prediction, distinct from physical SSD traffic."""
    from nanoquant_mlx.expert_stream import io_stats
    from nanoquant_mlx.mapped import PagedLayer

    return io_stats(net)["bytes_read"] + sum(
        b.bytes_read for b in net.layers if isinstance(b, PagedLayer)
    )


def load(path, *, verbose=True, canonical=False, budget=None, expert_rows=None, cache_rule=None):
    start = time.perf_counter()
    if not canonical and os.getenv("NQ_CODEC", "compact") == "compact":
        from nanoquant_mlx.mac.text_codec import Codec

        tok = Codec(path)
    else:
        tok = tokenizer(path)
    config = json.loads((path / "config.json").read_text())
    mapped = config.get("nq_mapped")
    nested = config.get("nq_nested")
    projections = config.get("nq_projection_mix")
    owned = mapped and os.getenv("NQ_LOAD_METHOD", "owned") == "owned"
    head_folder = path
    count = 0
    expert_io = False
    if budget is None and "NQ_HOT_GIB" in os.environ:
        budget = int(float(os.environ["NQ_HOT_GIB"]) * GiB)
    profile = None
    if os.getenv("NQ_CACHE_PROFILE") == STREAM_V2 and expert_rows is None:
        if budget is None or cache_rule is not None:
            raise ValueError("The optimized layout requires an explicit memory budget")
        profile = stream_v2_placement(path, budget)
        if profile is None:
            raise ValueError("The optimized layout no longer fits the memory budget")
        expert_rows = STREAM_V2_ROWS
        cache_rule = profile["cache_rule"]
    if expert_rows is not None and (
        not mapped
        or not config.get("enable_moe_block")
        or projections
        or (nested and not config.get("nq_high_layers"))
        or "nq_high_experts" in config
        or expert_policy(path) not in ("online", "frequency")
        or os.getenv("NQ_PRIOR_TOKENS", "4") != "4"
        or budget is None
    ):
        raise ValueError(
            "Frozen expert rows need a budgeted sparse checkpoint and a supported policy"
        )
    if cache_rule is not None and (expert_rows is None or expert_policy(path) != "online"):
        raise ValueError("Experimental admission requires an explicit online cache plan")
    if projections:
        from nanoquant_mlx.projection_mix import prepare

        model, config, readers, count, kept = prepare(path, budget)
        owned = True
        if verbose:
            print(
                f"Projection mix with {kept / GiB:.2f} GiB retained, {count} streamed layers",
                file=sys.stderr,
                flush=True,
            )
    elif nested:
        from nanoquant_mlx.nested import nested_layer, prepare_nested

        high = config.get("nq_high_layers", [])
        selected = config.get("nq_high_experts")
        if "nq_high_experts" in config:
            from nanoquant_mlx.mixed_experts import install, prepare

            model, config, head_folder, count, kept = prepare(path, budget)
        elif high:
            from nanoquant_mlx.tiered import prepare

            if expert_rows is not None:
                from nanoquant_mlx.expert_stream import ActiveExperts

                expert_io = True
                model, config, head_folder, count, kept = prepare(
                    path,
                    budget,
                    expert_rows=expert_rows,
                    online=expert_policy(path) == "online",
                    schedule=os.getenv("NQ_STREAM_SCHEDULE", "sync"),
                )
            else:
                model, config, head_folder, count, kept = prepare(path, budget)
        else:
            model, config, head_folder, count, kept = prepare_nested(path, budget)
        owned = True
        if verbose:
            allocated = (
                f"{len(high)} layers" if selected is None else f"{sum(map(len, selected))} experts"
            )
            print(
                f"Nested experts, {allocated} at 3 bits, {count} paged layers, {kept / GiB:.2f} GiB retained",
                file=sys.stderr,
                flush=True,
            )
    elif mapped:
        from nanoquant_mlx.mapped import load_mapped

        model, config = load_mapped(
            path, _defer=owned and os.environ.get("NQ_HEADER_LOAD", "0") == "1"
        )
        if budget is not None:
            from nanoquant_mlx.mapped import page_prefix

            mode = expert_policy(path)
            if config.get("enable_moe_block") and mode in (
                "active",
                "frequency",
                "adaptive",
                "online",
                "learned",
            ):
                from nanoquant_mlx.expert_stream import ActiveExperts, page_experts

                expert_io = True
                count, kept = page_experts(
                    model,
                    path,
                    budget,
                    frequency=mode in ("frequency", "adaptive", "online", "learned"),
                    penalty=access_penalty(mode),
                    adapt=float(os.getenv("NQ_PRIOR_TOKENS", "4"))
                    if mode in ("adaptive", "online", "learned")
                    else None,
                    schedule=os.getenv("NQ_STREAM_SCHEDULE", "sync"),
                    online=mode in ("online", "learned"),
                    learned=mode == "learned",
                    expert_rows=expert_rows,
                )
            else:
                count, kept = page_prefix(model, path, budget)
            if profile is not None and (kept, count) != (profile["retained_bytes"], profile["layers"]):
                raise ValueError("The live expert allocation differs from the optimized layout")
            if verbose:
                print(
                    f"Streaming {count} layers with {kept / GiB:.2f} GiB retained",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        model, config = load_model(path, lazy=True, get_model_classes=classes)
    if config["model_type"] not in ("gemma4", "gemma4_unified", "gemma4_text"):
        raise ValueError("Expected a Gemma 4 text decoder")
    decoder = getattr(model, "language_model", model)
    if cache_rule is not None:
        from nanoquant_mlx.expert_choice import Reuse

        for layer in decoder.layers:
            reader = layer.experts
            if isinstance(reader, ActiveExperts) and reader.resident:
                reader.online = Reuse(
                    reader.prior,
                    reader.resident,
                    4,
                    cache_rule["gain"],
                    0,
                    cache_rule["decay"],
                    decay_prompt=True,
                )
    if not decoder.args.tie_word_embeddings:
        raise ValueError("Expected a tied output vocabulary")
    # Evaluate the weight shards gradually. Bound graph depth and avoid a giant
    # single Metal allocation before the pressure monitor can act.
    if owned:
        from nanoquant_mlx.mapped import own_shard

        own_shard(decoder, head_folder, -1)
    mx.eval(decoder.model.embed_tokens.parameters(), decoder.model.norm.parameters())
    if mapped:
        # Evaluating a mapped weight alone leaves its pages cold. Touch the
        # output projection and every block in separate GPU submissions so
        # macOS can reclaim inactive pages and the watchdog can intervene.
        h = decoder.model.embed_tokens(mx.array([[tok.bos_token_id]])) * decoder.model.embed_scale
        mx.eval(mx.argmax(logits(decoder, h)))
        time.sleep(0.25)
    for i, block in enumerate(decoder.layers):
        streamed = isinstance(block.experts, ActiveExperts) if expert_io else i < count
        if projections and not streamed:
            readers[i].assign(block)
        elif nested and selected is not None:
            install(block, path, i, selected[i])
        elif nested and not streamed and i not in high:
            nested_layer(decoder, path, i)
        elif owned and not streamed:
            own_shard(decoder, head_folder, i)
        mx.eval(block.parameters())
        if mapped:
            h = block(h)[0]
            mx.eval(h)
        if verbose and i % 8 == 7:
            print(
                f"Loaded {i + 1} layers, {mx.get_active_memory() / GiB:.2f} GiB active",
                file=sys.stderr,
                flush=True,
            )
        time.sleep(0.04 if owned else 0.12)
    if mapped:
        if not mx.all(mx.isfinite(h)).item():
            raise ArithmeticError("Nonfinite token during warmup")
        del h
    mx.clear_cache()
    if verbose:
        print(
            f"Loaded {path.name}, {mx.get_active_memory() / GiB:.2f} GiB active",
            file=sys.stderr,
            flush=True,
        )
    return decoder, tok, time.perf_counter() - start


def logits(decoder, h):
    y = decoder.model.embed_tokens.as_linear(h)
    if decoder.final_logit_softcapping is not None:
        y = logit_softcap(decoder.final_logit_softcapping, y)
    return y


def next_scores(decoder, ids, cache):
    h = decoder.model(ids, cache=cache)
    return logits(decoder, h[:, -1:, :])[0, -1]


def chunks(decoder, cache, ids, step=128):
    from nanoquant_mlx.gemma_prefill import prefill

    return logits(decoder, prefill(decoder, ids, cache, step))[0, -1]
