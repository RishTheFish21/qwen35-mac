"""Read each offloaded Gemma text block once per bounded span of prompt tokens.

The order of work changes from chunk then layer to layer then chunk. Attention
still sees one causal chunk at a time. All independent caches advance through
exactly the same positions. A single layer's temporary weights are released
before the next layer is loaded, even on a failed request.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import os

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask

from .mapped import PagedLayer
from .expert_stream import ActiveExperts


def streamed(model):
    return any(
        isinstance(layer, PagedLayer) or isinstance(getattr(layer, "experts", None), ActiveExperts)
        for layer in model.layers
    )


@contextmanager
def weights(layer, ticket=None):
    if isinstance(layer, PagedLayer):
        with layer.materialized(ticket) as block:
            yield block
    elif isinstance(getattr(layer, "experts", None), ActiveExperts):
        with layer.experts.materialized(ticket):
            yield layer
    else:
        if ticket is not None:
            raise ValueError("Cannot prefetch a resident layer")
        yield layer


def _ahead(layer, worker, limit):
    target = layer if isinstance(layer, PagedLayer) else getattr(layer, "experts", None)
    if isinstance(target, (PagedLayer, ActiveExperts)):
        return target.prefetch(worker, limit)
    return None


def _span(net, cache, hidden, worker, limit):
    """Advance a list of embeddings. Replace each chunk as soon as it is consumed."""
    ticket = None
    for index, (layer, kv) in enumerate(zip(net.layers, cache, strict=True)):
        if layer.layer_type == "full_attention":
            window = None
        elif layer.layer_type == "sliding_attention":
            window = net.window_size
        else:
            raise ValueError("Expected Gemma sliding or full attention")
        with weights(layer, ticket) as block:
            ticket = None
            if worker and index + 1 < len(net.layers):
                ticket = _ahead(net.layers[index + 1], worker, limit)
            for i, x in enumerate(hidden):
                mask = create_attention_mask(x, kv, window_size=window)
                hidden[i] = block(x, mask=mask, cache=kv)[0]
                # Bound expert activations, temporary masks and lazy GPU graphs.
                mx.eval(hidden[i], kv.state)
    result = net.norm(hidden[-1][:, -1:, :])
    mx.eval(result)
    return result


def prefill(
    model, ids, cache, step=128, *, mode=None, max_hidden=128 << 20, max_prefetch=288 << 20
):
    """Return the last normalized hidden state, with the KV cache advanced in place."""
    if len(ids) < 1 or step < 1 or max_hidden < 1:
        raise ValueError("An input and positive prefill bounds are required")
    mode = os.getenv("NQ_PREFILL", "sequence") if mode is None else mode
    if mode not in ("sequence", "layer", "auto", "pipeline"):
        raise ValueError("Use sequence, layer, pipeline or auto prefill")
    if not 0 <= max_prefetch <= 512 << 20:
        raise ValueError("Read-ahead limit must be between 0 and 512 MiB")
    net = model.model
    by_layer = (
        mode == "layer"
        or (mode == "auto" and len(ids) > step and streamed(model))
        or (mode == "pipeline" and len(ids) >= 16 and streamed(model))
    )
    if not by_layer:
        for i in range(0, len(ids), step):
            h = net(mx.array([ids[i : i + step]]), cache=cache)
            mx.eval(h, [kv.state for kv in cache])
        return h[:, -1:, :]
    args = model.args
    if (
        args.model_type != "gemma4_text"
        or args.num_kv_shared_layers
        or args.hidden_size_per_layer_input
        or len(net.layers) != len(cache)
        or not cache
        or any(kv is None for kv in cache)
    ):
        raise ValueError("Layer prefill requires independent Gemma text caches")
    # Discover the state's true storage dtype from the first embedding chunk.
    i = 0
    while i < len(ids):
        hidden = []
        limit = 1
        while i < len(ids) and len(hidden) < limit:
            value = net.embed_tokens(mx.array([ids[i : i + step]])) * net.embed_scale
            if not hidden:
                if value.nbytes > max_hidden:
                    raise ValueError("One prompt chunk exceeds the hidden-state budget")
                limit = max_hidden // value.nbytes
            hidden.append(value)
            i += step
        mx.eval(hidden)
        # A separate worker may read only the next layer. It cannot call
        # MLX. On cancellation the context joins it before any file closes.
        pipeline = mode == "pipeline" and max_prefetch
        with (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemma-prefetch")
            if pipeline
            else nullcontext()
        ) as worker:
            result = _span(net, cache, hidden, worker, max_prefetch)
        del hidden, value
    return result
