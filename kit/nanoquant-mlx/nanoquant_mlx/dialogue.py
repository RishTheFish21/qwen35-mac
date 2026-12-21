"""Assistant-only scale tuning with a KL anchor and explicit end-of-turn targets."""
import json
import mlx.core as mx
import mlx.nn as nn

from .runtime import prompt_ids


def grouped_logits(model, inputs):
    """Flatten short Qwen2 turns for matmul, keeping attention local to each turn."""
    if model.args.model_type != "qwen2" or not model.args.tie_word_embeddings:
        return model(inputs)
    batch, length = inputs.shape
    pos = mx.arange(batch*length)
    turn = pos // length
    mask = (pos[:,None] >= pos[None,:]) & (turn[:,None] == turn[None,:])
    hidden = model.model.embed_tokens(inputs.reshape(1,-1))
    for layer in model.layers:
        hidden = layer(hidden,mask=mask)
    out = model.model.norm(hidden)
    return model.model.embed_tokens.as_linear(out).reshape(batch,length,-1)


def dialogue_batches(tokenizer, text, batch_size=4):
    rows = []
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Assistant training requires an EOS token")
    for line in text.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        prefix = list(prompt_ids(tokenizer, [dict(role="user", content=record["prompt"])]))
        answer = tokenizer.encode(record["answer"], add_special_tokens=False)
        if not prefix or not answer:
            raise ValueError("Missing prompt or answer")
        ids = prefix + answer + [eos]
        rows.append((ids, len(prefix)-1))
    if not rows:
        raise ValueError("No dialogues")
    rows.sort(key=lambda pair: len(pair[0]))
    batches = []
    for start in range(0, len(rows), batch_size):
        group = rows[start:start+batch_size]
        width = max(len(ids) for ids,_ in group)-1
        inputs, labels, masks = [], [], []
        for ids, offset in group:
            pad = width+1-len(ids)
            inputs.append(ids[:-1]+[eos]*pad)
            labels.append(ids[1:]+[eos]*pad)
            masks.append([0]*offset+[1]*(len(ids)-1-offset)+[0]*pad)
        batches.append((mx.array(inputs),mx.array(labels),mx.array(masks)))
    return batches


def response_loss(logits, teacher, labels, mask, temperature, alpha=.5):
    # Normalize per turn, including the assistant's very first prediction and EOS.
    pred = logits.astype(mx.float32)
    hard = nn.losses.cross_entropy(pred, labels)
    t = nn.log_softmax(teacher.astype(mx.float32)/temperature, axis=-1)
    s = nn.log_softmax(pred/temperature, axis=-1)
    kl = temperature**2 * mx.sum(mx.exp(t)*(t-s), axis=-1)
    combined = alpha*hard + (1-alpha)*kl
    return mx.mean(mx.sum(combined*mask, axis=-1) / mx.sum(mask, axis=-1))
