import argparse
import json
import math
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import time
import sys
import uuid

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

from .checkpoint import build
from .runtime import load, prompt_ids


def generate(model, tok, messages, limit, temperature=0):
    if not 1 <= limit <= 4096 or not 0 <= temperature <= 2:
        raise ValueError("Use 1–4096 tokens and temperature between 0 and 2")
    ids = prompt_ids(tok, messages)
    if not len(ids) or len(ids)+limit > getattr(model.args, "max_position_embeddings", 32768):
        raise ValueError("Empty input or context limit exceeded")
    yield from stream_generate(model, tok, prompt=ids, max_tokens=limit,
                               sampler=make_sampler(temp=temperature))


def serve(path, port):
    model, tok = load(path)

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/v1/models":
                return self.send_error(404)
            self.send_json(dict(object="list", data=[dict(id=path.name, object="model")]))

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1048576:
                    raise ValueError("Invalid body length")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict) or data.get("stream"):
                    raise ValueError("Expected a non-streaming JSON request")
                messages = data["messages"]
                if not isinstance(messages, list) or not messages or any(
                    not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                    or not isinstance(m.get("content"), str) for m in messages
                ):
                    raise ValueError("Invalid messages")
                if data.get("model", path.name) != path.name:
                    raise ValueError(f"Loaded model is {path.name}")
                parts = list(generate(model, tok, messages, int(data.get("max_tokens", 256)),
                                      float(data.get("temperature", 0))))
                last = parts[-1]
                message = dict(role="assistant", content="".join(r.text for r in parts))
                self.send_json(dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()),
                    model=path.name, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=last.finish_reason)],
                    usage=dict(prompt_tokens=last.prompt_tokens, completion_tokens=last.generation_tokens,
                               total_tokens=last.prompt_tokens+last.generation_tokens)))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                self.send_json({"error": {"message": str(exc)}}, 400)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Serving {path.name} on http://127.0.0.1:{server.server_port}/v1", flush=True)
        server.serve_forever()


def evaluate(path, corpus, prompt, limit, cases=None):
    import hashlib
    mx.clear_cache()
    mx.reset_peak_memory()
    model, tok = load(path)
    ids = tok.encode(corpus)
    if len(ids) < 2:
        raise ValueError("Need at least two tokens")
    nll = 0
    for start in range(0, len(ids)-1, 256):
        seq = mx.array(ids[start:start+257])[None, :]
        logits = model(seq[:, :-1]).astype(mx.float32)
        nll += nn.losses.cross_entropy(logits, seq[:, 1:], reduction="sum").item()
    messages = [dict(role="user", content=prompt)]
    parts = list(generate(model, tok, messages, limit))
    last = parts[-1]
    report = dict(model=path.name, device=mx.device_info()["device_name"],
                  weight_bytes=sum(f.stat().st_size for f in path.glob("model*.safetensors")),
                  corpus_sha256=hashlib.sha256(corpus.encode()).hexdigest(), predictions=len(ids)-1,
                  perplexity=math.exp(nll/(len(ids)-1)), nats_per_byte=nll/len(corpus.encode()),
                  prompt=prompt, answer="".join(r.text for r in parts), tokens=last.generation_tokens,
                  decode_tps=last.generation_tps, prefill_tps=last.prompt_tps,
                  mlx_peak_bytes=mx.get_peak_memory())
    if cases:
        results = []
        for line in cases.read_text().splitlines():
            item = json.loads(line)
            reply = "".join(p.text for p in generate(model, tok, [dict(role="user", content=item["prompt"])], limit))
            results.append(dict(**item, reply=reply, correct=reply.strip().casefold() == item["answer"].strip().casefold()))
        report.update(exact_match=sum(r["correct"] for r in results)/len(results), cases=results)
    return report


def main():
    parser = argparse.ArgumentParser(prog="nanoquant-mlx")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("hybrid", help="Choose binary blocks by measuring final output distributions")
    p.add_argument("baseline", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path, help="Output prefix. The binary block count is appended.")
    p.add_argument("calibration", type=Path)
    p.add_argument("--counts", nargs="+", type=int, required=True)
    p.add_argument("--strategy", choices=("greedy", "uniform"), default="greedy",
                   help="Uniform uses equally spaced blocks as a control for a single count")
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--samples", type=int, default=2)
    p = sub.add_parser("allocate", help="Redistribute rank and affine precision under a byte cap")
    p.add_argument("base", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--bits", type=float, help="Mean bits per incoming binary projection weight. Default keeps the source byte cap.")
    p.add_argument("--chunk", type=int, default=128)
    p = sub.add_parser("reconstruct", help="Dense tuning, LB-ADMM and latent STE per block")
    p.add_argument("--cholesky", action="store_true", help="Use SciPy Cholesky for the ridge systems")
    p.add_argument("--progress", type=Path, help="Save and reuse completed blocks in this directory")
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--bits", type=float, default=2.)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--pre-epochs", type=int, default=1)
    p.add_argument("--post-epochs", type=int, default=2)
    p.add_argument("--pre-lr", type=float, default=1e-4)
    p.add_argument("--post-lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=128)
    p = sub.add_parser("distill", help="Fit only the packed student's scales to teacher logits")
    p.add_argument("base", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--dialogues", action="store_true", help="Use prompt/answer JSONL and assistant-only loss")
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=128)
    p = sub.add_parser("refine")
    p.add_argument("base",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("calibration",type=Path)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--lr",type=float,default=1e-4)
    for cmd in ("compress", "convert", "baseline", "generate", "chat", "serve", "eval"):
        p = sub.add_parser(cmd)
        p.add_argument("model", type=Path)
        if cmd in ("compress", "convert", "baseline"):
            p.add_argument("output", type=Path)
        if cmd == "compress":
            p.add_argument("--bits", type=float, default=2)
            p.add_argument("--steps", type=int, default=32)
            p.add_argument("--blocks", type=int)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--calibration", type=Path)
        elif cmd == "baseline":
            p.add_argument("--affine-bits", type=int, choices=[2,3,4,8], default=4)
            p.add_argument("--group-size", type=int, choices=[32,64,128], default=64)
        elif cmd == "convert":
            p.add_argument("--checkpoint", type=Path, required=True)
        elif cmd == "serve":
            p.add_argument("--port", type=int, default=8080)
        elif cmd in ("generate", "eval", "chat"):
            p.add_argument("--max-tokens", type=int, default=64)
            if cmd == "generate":
                p.add_argument("prompt")
            elif cmd == "eval":
                p.add_argument("corpus", type=Path)
                p.add_argument("--prompt", default="What is the capital of France?")
                p.add_argument("--cases", type=Path)
    a = parser.parse_args()
    if a.cmd in ("chat","generate","serve") and a.model.name.startswith("gemma"):
        # Route recognized Gemma packages through the same watchdog as ./mac.
        from .mac.launch import MODELS, inventory
        root=a.model.resolve().parent
        selected=next((k for k in inventory(root) if MODELS[k][0]==a.model.name),None)
        if selected is not None:
            cmd=[sys.executable,"-m","nanoquant_mlx.mac","--models",str(root),"-m",selected]
            if a.cmd=="serve":
                cmd.extend(["--serve","--port",str(a.port)])
            else:
                cmd.extend(["--max-tokens",str(a.max_tokens)])
                if a.max_tokens>=4096:
                    cmd.extend(["--context","8192"])
                if a.cmd=="generate":
                    cmd.extend(["--",a.prompt])
            os.execv(sys.executable,cmd)
    if a.cmd == "hybrid":
        from .hybrid import hybrid
        return hybrid(**{k: v for k, v in vars(a).items() if k != "cmd"})
    if a.cmd == "allocate":
        from .allocate import allocate
        return allocate(**{k: v for k, v in vars(a).items() if k != "cmd"})
    if a.cmd == "reconstruct":
        from .reconstruct import reconstruct
        return reconstruct(**{k: v for k, v in vars(a).items() if k != "cmd"})
    if a.cmd == "distill":
        from .distill import distill
        return distill(**{k: v for k, v in vars(a).items() if k != "cmd"})
    if a.cmd == "refine":
        from .refine import refine
        return refine(a.base,a.model,a.output,a.calibration,a.epochs,a.lr)
    if a.cmd in ("compress", "convert", "baseline"):
        opts = {k: v for k, v in vars(a).items() if k not in ("model", "cmd", "output")}
        return build(a.model, a.output, baseline=a.cmd == "baseline", **opts)
    if a.cmd == "serve":
        return serve(a.model, a.port)
    if a.cmd == "eval":
        print(json.dumps(evaluate(a.model, a.corpus.read_text(), a.prompt, a.max_tokens, a.cases), indent=2))
        return
    model, tok = load(a.model)
    history = []
    while True:
        try:
            question = a.prompt if a.cmd == "generate" else input("You > ")
        except (EOFError, KeyboardInterrupt):
            break
        if question == "/exit":
            break
        history.append(dict(role="user", content=question))
        reply = ""
        for r in generate(model, tok, history, a.max_tokens):
            print(r.text, end="", flush=True)
            reply += r.text
        print()
        if a.cmd == "generate":
            break
        history.append(dict(role="assistant", content=reply))


if __name__ == "__main__":
    main()
