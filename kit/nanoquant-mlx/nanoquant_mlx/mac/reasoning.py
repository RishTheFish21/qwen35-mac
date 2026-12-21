"""Optional bounded reasoning for the pinned Gemma text template.

Generate a private model channel, then prefill its closing marker and return
only the final answer. Discard the private prefix and KV at turn completion.
This path uses the target model's own weights. No text is sent to a service.
"""

from contextlib import closing


def encode(tok, text):
    return list(tok.encode(text, add_special_tokens=False))


def thinking_prompt(tok, ids):
    """Convert a non-thinking model prefix to the corresponding thinking frame."""
    ids = list(ids)
    suffix = encode(tok, "<|turn>model\n<|channel>thought\n<channel|>")
    close = encode(tok, "<channel|>")
    if (
        not ids
        or ids[0] != tok.bos_token_id
        or ids[-len(suffix) :] != suffix
        or len(close) != 1
        or suffix[-1] != close[0]
    ):
        raise ValueError("Expected the Gemma generation frame")
    system = encode(tok, "<|turn>system\n")
    think = encode(tok, "<|think|>\n")
    end = encode(tok, "<turn|>\n")
    if ids[1 : 1 + len(system)] == system:
        p = 1 + len(system)
        return ids[:p] + think + ids[p:-1]
    if ids[1 : 1 + len(encode(tok, "<|turn>user\n"))] != encode(tok, "<|turn>user\n"):
        raise ValueError("Unsupported initial conversation role")
    return [ids[0]] + system + think + end + ids[1:-1]


def positions(tok, ids, limit, thinking):
    if type(thinking) is not int or not 0 <= thinking <= 2048 or limit < 1:
        raise ValueError("Use between zero and 2,048 reasoning tokens and a positive reply limit")
    return len(thinking_prompt(tok, ids)) + thinking + 1 + limit if thinking else len(ids) + limit


def generate(session, tok, ids, limit, thinking=0, *, heartbeat=None):
    """Yield only answer IDs. Keep time to first answer inclusive of both phases."""
    if not thinking:
        yield from session.generate(ids, limit)
        return
    if positions(tok, ids, limit, thinking) > session.context:
        raise ValueError("The prompt and both generation budgets exceed the context")
    prompt = thinking_prompt(tok, ids)
    end = encode(tok, "<channel|>")
    opening = encode(tok, "<|channel>")
    if len(opening) != 1:
        raise ValueError("Expected a single channel delimiter")
    old = session.eos
    lookup = session.lookup
    try:
        session.eos = old | set(end + opening)
        # A private channel should not become a source for prompt-copy drafts.
        session.lookup = 0
        hidden = []
        with closing(session.generate(prompt, thinking)) as private:
            for token in private:
                hidden.append(token)
                if heartbeat is not None:
                    heartbeat()
        thinking_stats = session.stats
        # If the model used the whole allowance, close this channel explicitly.
        # The answer still gets its full separate token limit.
        with closing(session.generate(prompt + hidden + end, limit)) as answer:
            yield from answer
        stats = session.stats
        stats.ttft += thinking_stats.elapsed
        stats.elapsed += thinking_stats.elapsed
        stats.reasoning_tokens = len(hidden)
        stats.reasoning_limited = not thinking_stats.ended
        stats.prompt_tokens = len(prompt) + 1
        stats.reused = thinking_stats.reused
        for field in ("accepted", "proposed", "passes"):
            setattr(stats, field, getattr(stats, field) + getattr(thinking_stats, field))
    finally:
        session.eos = old
        session.lookup = lookup
        session.reset()
