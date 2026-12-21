import re
LANGUAGES = ('spa','fra','arb','jpn','zho','por')
MIN_LENGTH=128
MAX_LENGTH=512


def classify(name, row):
    if name == "smol":
        messages = row["messages"]
        if messages and len(messages) > 2 and messages[0]["role"] == "system":
            # Keep the task instruction with its input while retaining the same
            # Qwen effort prefix for every calibration and validation document.
            lead = messages[0]["content"]
            messages = [
                {**messages[1], "content": lead + "\n" + messages[1]["content"]},
                *messages[2:],
            ]
        if (
            not messages
            or len(messages) < 2
            or messages[0]["role"] != "user"
            or messages[1]["role"] != "assistant"
            or not all(isinstance(m["content"], str) for m in messages[:2])
        ):
            return None
        q, a = [m["content"].strip() for m in messages[:2]]
        origin = row["source"]
        if origin == "self-oss-instruct":
            key = "code"
        elif origin == "smol-contraints":
            key = "instructions"
        elif origin.startswith("smol-summarize-"):
            key = "summary"
        elif origin == "smol-magpie-ultra-short":
            if re.search(
                r"(?i)calculate|equation|probability|\\frac|\\times|\d+\s*[+*/=-]\s*\d+",
                q + " " + a,
            ):
                key = "math"
            elif chr(96) * 3 not in q + a:
                key = "chat"
            else:
                return None
        else:
            return None
    elif name == "aya":
        key = row["language_code"]
        if key not in LANGUAGES:
            return None
        q, a = row["inputs"], row["targets"]
    elif name == "wiki":
        text = row["text"]
        if not text or text.strip().startswith("=") or len(text) < 750:
            return None
        key = "prose"
        q, a = "", text
    else:
        raise ValueError("Unexpected training source")
    if (
        not isinstance(q, str)
        or not isinstance(a, str)
        or not a.strip()
        or (name != "wiki" and len(q) < 12)
        or len(a) < 50
        or len(q) + len(a) > 12000
        or re.search(
            r"(?i)(MMLU|GSM8K|multiple.choice|human.eval|<\|(?:im|endof)|^(?:A\.|A\)) )",
            q + "\n" + a,
            re.MULTILINE,
        )
    ):
        return None
    return key, q.strip(), a.strip()


def render(codec, key, prompt, answer):
    content = codec.encode(prompt + "\n" + answer if prompt else answer)
    prefix = [] if key == "prose" else codec.user(prompt)
    sequence = prefix + codec.encode(answer) + [codec.end] if prefix else content
    if len(sequence) < MIN_LENGTH or min(MAX_LENGTH, len(sequence)) - len(prefix) < 32:
        return None
    return sequence[:MAX_LENGTH], len(prefix), content[:MAX_LENGTH]


def blocks(path, name):
    import pyarrow.parquet as pq

    columns = {
        "smol": ["messages", "source"],
        "aya": ["inputs", "targets", "language_code"],
        "wiki": ["text"],
    }[name]
    yield from pq.ParquetFile(path).iter_batches(
        batch_size=512, columns=columns, use_threads=False
    )
