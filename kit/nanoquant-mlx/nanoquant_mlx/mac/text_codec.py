"""Low-memory, text-only codec for the pinned Gemma 4 chat templates."""

import json
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from nanoquant_mlx.mac.assets import manifest, verify


class Stream:
    def __init__(self, raw):
        self.raw = raw
        self.reset()

    def reset(self):
        self.ids = []
        self.stream = DecodeStream(skip_special_tokens=False)
        self.last_segment = ""
        self.prefix = ""

    def add_token(self, token):
        self.ids.append(token)
        self.last_segment = self.stream.step(self.raw, token) or ""
        self.prefix += self.last_segment

    def finalize(self):
        text = self.raw.decode(self.ids, skip_special_tokens=False)
        self.last_segment = text[len(self.prefix) :] if text.startswith(self.prefix) else ""


class Codec:
    """Only the single user-to-model frame with reasoning disabled.

    Use the canonical tokenizer for general conversations, tool definitions,
    other model releases or multimodal content. The CLI retains exact historical
    token IDs rather than turning them back into chat-template inputs.
    """

    def __init__(self, path):
        cfg = json.loads((path / "config.json").read_text())
        sparse = cfg.get("text_config", cfg).get("enable_moe_block")
        src = manifest(
            "12b" if cfg["model_type"] == "gemma4_unified" else "26b" if sparse else "31b"
        )
        for fn in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
            verify(path / fn, *src["files"][fn])
        self.raw = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.bos_token_id = self.raw.token_to_id("<bos>")
        self.eos_token_ids = set(cfg["eos_token_id"])
        if self.bos_token_id != 2 or self.raw.token_to_id("<turn|>") not in self.eos_token_ids:
            raise ValueError("Unexpected Gemma text tokenizer markers")
        self.detokenizer = Stream(self.raw)

    def encode(self, text, add_special_tokens=True, verbose=False):
        return self.raw.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids):
        return self.raw.decode(ids, skip_special_tokens=False)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if (
            len(messages) != 1
            or messages[0]["role"] != "user"
            or enable_thinking
            or not isinstance(messages[0]["content"], str)
            or not add_generation_prompt
        ):
            raise ValueError("Expected a single non-reasoning Gemma user turn")
        text = messages[0]["content"].strip()
        frame = "<bos><|turn>user\n" + text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        return self.encode(frame, add_special_tokens=False) if tokenize else frame
