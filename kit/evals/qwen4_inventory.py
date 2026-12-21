"""Bounded, pinned metadata survey. Never load a checkpoint or run remote code."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import prod
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1] / "artifacts/phase1/qwen4"
REPOS = {
    "source": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"),
    "control": ("mlx-community/Qwen4-35B-A3B-4bit-text", "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"),
}
INDEX = "model.safetensors.index.json"
WIDTH = {"F32": 4, "BF16": 2, "F16": 2, "U32": 4, "I32": 4, "I64": 8, "U8": 1}


def fetch(url, cap, partial=False):
    args = ["curl", "--proto", "=https", "-fsSL", "--max-time", "55",
            "--retry", "2", "--max-filesize", str(cap)]
    if partial:
        args.extend(["--range", f"0-{cap-1}", "--write-out", "%{http_code}"])
    data = subprocess.check_output([*args, url])
    if partial:
        if data[-3:] != b"206" or len(data) != cap + 3:
            raise ValueError("Server did not honor exact header range")
        return data[:-3]
    return data


def role(name):
    if "ngram_embedding" in name:
        return "ngram"
    if "visual" in name or "vision" in name:
        return "vision"
    if "mtp" in name:
        return "mtp"
    if ".experts." in name or ".switch_mlp." in name:
        return "experts"
    if ".shared_expert." in name:
        return "shared"
    if "embed_tokens" in name or "lm_head" in name:
        return "vocabulary"
    return "other"


def parse_header(raw, size):
    if len(raw) < 8:
        raise ValueError("No header")
    base = 8 + int.from_bytes(raw[:8], "little")
    if base > len(raw) or base > size:
        raise ValueError("Truncated header")
    fields = json.loads(raw[8:base])
    fields.pop("__metadata__", None)
    end = 0
    for key, item in sorted(fields.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        start, stop = item["data_offsets"]
        if start != end or stop <= start or any(n <= 0 for n in item["shape"]):
            raise ValueError(f"Invalid extent for {key}")
        if prod(item["shape"]) * WIDTH[item["dtype"]] != stop - start:
            raise ValueError(f"Incorrect tensor byte count for {key}")
        end = stop
    if end + base != size:
        raise ValueError("Shard size mismatch")
    return base, fields


def survey(label, offline=False):
    repo, rev = REPOS[label]
    folder = ROOT / label
    folder.mkdir(exist_ok=True, parents=True)
    pin = ROOT / (label + ".json")
    if not pin.exists() and not offline:
        info = json.loads(fetch(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", 4 << 20))
        if info["sha"] != rev or info["id"] != repo:
            raise ValueError("Unexpected repository revision")
        files = {x["rfilename"]: {"size": x["size"], "hash": x.get("lfs", {}).get("sha256", x["blobId"])}
                 for x in info["siblings"]}
        pin.write_text(json.dumps(dict(repo=repo, revision=rev, files=files), indent=2))
    manifest = json.loads(pin.read_text())
    if (manifest["repo"], manifest["revision"]) != (repo, rev):
        raise ValueError("Pin mismatch")
    files = manifest["files"]

    def get(name):
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
            raise ValueError("Unexpected filename")
        desc = files[name]
        shard = name.endswith(".safetensors")
        path = folder / (name + ".header" if shard else name)
        new = not path.exists()
        if not shard and desc["size"] > 1 << 20:
            raise ValueError("Metadata too large")
        if new and not offline:
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
            raw = fetch(url, (256 << 10) if shard else desc["size"], shard)
        else:
            raw = path.read_bytes()
        if shard:
            base, fields = parse_header(raw, desc["size"])
            if new:
                path.write_bytes(raw[:base])
            return name, base, fields
        digest = hashlib.sha256(raw) if len(desc["hash"]) == 64 else hashlib.sha1(
            f"blob {len(raw)}\0".encode() + raw)
        if digest.hexdigest() != desc["hash"] or len(raw) != desc["size"]:
            raise ValueError(f"Metadata checksum mismatch for {name}")
        if new:
            path.write_bytes(raw)
        return json.loads(raw)

    with ThreadPoolExecutor(max_workers=4) as pool:
        config, index = pool.map(get, ["config.json", INDEX])
        shards = sorted(set(index["weight_map"].values()))
        totals = Counter()
        seen = {}
        for name, base, fields in pool.map(get, shards):
            for key, item in fields.items():
                if key in seen or index["weight_map"].get(key) != name:
                    raise ValueError(f"Index disagreement for {key}")
                start, stop = item["data_offsets"]
                totals[role(key)] += stop - start
                seen[key] = dict(shard=name, offset=base + start, size=stop - start,
                                 shape=item["shape"], dtype=item["dtype"])
    if len(seen) != len(index["weight_map"]) or sum(totals.values()) != index["metadata"]["total_size"]:
        raise ValueError("Incomplete inventory")
    result = dict(repo=repo, revision=rev, bytes=dict(totals), tensors=seen)
    (folder / "inventory.json").write_text(json.dumps(result, indent=2))
    print(label, len(seen), dict(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    for label in REPOS:
        survey(label, args.offline)
