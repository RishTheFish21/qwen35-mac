"""Frozen inputs and output-independent selection for completed Qwen4 responses."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import re
import subprocess
import unicodedata
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist

from q35_completed import CAPABILITY, DEADLINES
from qwen4_inventory import REPOS, ROOT

PROJECT = ROOT.parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
VERSION = "q35-completed-v1"
SALT = "q35-answer-diagnostic-v1"
DOMAINS = (
    "knowledge",
    "math",
    "instructions",
    "reading",
    "multilingual",
    "programming",
)


def canonical(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(data):
    return sha(canonical(data))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def tagged(salt, key):
    return sha(f"{salt}/{key}".encode())


def power(discordance, margin, prob=0.8):
    """Independent pairs, true tie, lower end of a two-sided normal 95% interval."""
    if not (0 < discordance <= 1 and 0 < margin < 1 and 0.5 <= prob < 1):
        raise ValueError("Invalid planning parameters")
    dist = NormalDist()
    return math.ceil(
        discordance * ((dist.inv_cdf(0.975) + dist.inv_cdf(prob)) / margin) ** 2
    )


def planning(discordance=41 / 280):
    return {
        "assumption": "independent pairs, true tie, normal two-sided 95% interval",
        "development_discordance": discordance,
        "margin_pp": 3,
        "power": 0.8,
        "pairs_for_3pp": power(discordance, 0.03),
        "pairs_for_1pp": power(discordance, 0.01),
        "half_width_pp": {
            str(n): 100 * NormalDist().inv_cdf(0.975) * math.sqrt(discordance / n)
            for n in (28, 72, 400, 1300)
        },
        "diagnostic": 28,
        "pilot": 72,
        "selection_target": 400,
        "capability_tokens": CAPABILITY,
        "deadlines_s": list(DEADLINES),
        "domains": list(DOMAINS),
    }


def development_questions():
    """Load the 280 previously inspected questions only. Never load reserved answers."""
    from nanoquant_mlx.qwen4_chat import Codec
    from optimizer import quality

    class Capture:
        def __init__(self):
            self.codec = Codec(ROOT / "control")
            self.prompts = {}

        def apply_chat_template(self, messages, **kwargs):
            prompt = messages[0]["content"]
            ids = self.codec.user(prompt)
            self.prompts[tuple(ids)] = prompt
            return ids

    groups = quality.splits()
    adapter = Capture()
    rows = quality.bank(adapter, groups["develop"] + groups["check"])
    tasks = {}
    for seq, key, labels, gold, subject in rows:
        tasks[key] = {
            "key": f"mmlu-{key}",
            "subject": subject,
            "labels": labels,
            "gold": labels[gold],
            "prompt": adapter.prompts[tuple(seq)],
        }
    if len(tasks) != 280:
        raise ValueError("Unexpected development bank")
    return tasks


def diagnostic(tasks):
    grouped = defaultdict(list)
    for qid, task in tasks.items():
        grouped[task["subject"]].append(qid)
    if len(grouped) != 14 or any(len(rows) != 20 for rows in grouped.values()):
        raise ValueError("Expected 20 inspected items per subject")

    def ordered(subject):
        return sorted(grouped[subject], key=lambda q: tagged(SALT, f"{subject}/{q}"))

    return [ordered(s)[n] for n in (0, 1) for s in sorted(grouped)]


def task_hash(row):
    return fingerprint(
        [row["key"], normalized(row["prompt"]), row["labels"], row["gold"]]
    )


def validate_groups(groups):
    owners = {}
    for partition, items in groups.items():
        for row in items:
            for kind in ("source", "normalized", "family", "document", "translation"):
                value = row.get(kind)
                if value is None:
                    continue
                if (kind, value) in owners and (
                    kind in ("source", "normalized") or owners[kind, value] != partition
                ):
                    raise ValueError(f"Repeated {kind} across protected items")
                owners[kind, value] = partition
    return len(owners)


def register():
    """Build a local exclusion set. Reserving an ID never licenses a confirmatory claim."""
    import pyarrow.parquet as pq
    from optimizer import quality
    from q35_arc_report import SHA

    tasks = development_questions()
    ids = diagnostic(tasks)
    old = json.loads((RESULTS / "gemma-confirm-protocol.json").read_bytes())
    reserved = json.loads((RESULTS / "gemma-subjects-protocol.json").read_bytes())
    arc = ROOT.parents[1] / "arc-challenge.parquet"
    gsm = ROOT.parents[1] / "gsm8k-test.parquet"
    if (
        digest(gsm) != old["split"]
        or digest(arc) != SHA
        or reserved["split_sha256"] != quality.subjects.SHA
    ):
        raise ValueError("Changed source dataset")
    math_total = pq.ParquetFile(gsm).metadata.num_rows
    prior_96 = set(random.Random(2026).sample(range(math_total), 96))
    kl = set(sorted(range(math_total), key=lambda q: tagged("q35-kl-v1", q))[:32])
    old256 = set(old["direct"]["keys"])
    old64 = set(old["worked"]["keys"])
    prior = prior_96 | kl | old256 | old64
    hold = set(reserved["question_ids"])
    if (
        len(hold) != 672
        or hold.intersection(tasks)
        or len(kl & old256) != 7
        or len(kl & old64) != 1
        or not old64 <= old256
        or not prior <= set(range(math_total))
    ):
        raise ValueError("Different exposure history")
    exposed = [
        {
            "source": tagged("mmlu", q),
            "normalized": sha(normalized(t["prompt"]).encode()),
            "item": task_hash(t),
        }
        for q, t in tasks.items()
    ]
    protected = [{"source": tagged("mmlu", q)} for q in sorted(hold)]
    validate_groups({"development": exposed, "protected": protected})
    return {
        "version": VERSION,
        "input_hashes": {
            "mmlu": quality.subjects.SHA,
            "gsm8k": old["split"],
            "arc": SHA,
        },
        "diagnostic_salt": SALT,
        "diagnostic_ids": ids,
        "diagnostic_sha256": fingerprint([task_hash(tasks[q]) for q in ids]),
        "mmlu_development": sorted(exposed, key=lambda x: x["source"]),
        "protected_metadata_only": protected,
        "gsm8k_excluded_ids": sorted(prior),
        "gsm8k_available_before_family_filter": math_total - len(prior),
        "gsm8k_without_kl": {"direct": len(old256 - kl), "worked": len(old64 - kl)},
        "excluded_cohorts": {
            "arc": pq.ParquetFile(arc).metadata.num_rows,
            "expert_fit": 92,
            "expert_replication": 92,
            "gsm_initial": 96,
        },
        "partitions": {
            "calibration": "historical traces, independent expansion pending",
            "development": "inspected MMLU, ARC and GSM exclusions",
            "runtime_validation": "synthetic workloads only",
            "confirmation": "locked out pending full family and corpus checks",
        },
        "confirmation_enabled": False,
        "planning": planning(),
    }


def verify_control():
    """Trust a previous transfer hash only for the exact same SSD inode and timestamps."""
    from nanoquant_mlx.mac.volumes import binding
    from nanoquant_mlx.qwen4_store import Store
    from qwen4_fetch import META, SHARDS, check

    folder = ROOT / "control"
    receipt = json.loads((folder / "verified.json").read_bytes())
    pin = json.loads((ROOT / "control.json").read_bytes())
    for row in (receipt, pin):
        if (row["repo"], row["revision"]) != REPOS["control"]:
            raise ValueError("Different model revision")
    if set(receipt["files"]) != {
        *SHARDS,
        *META,
        "config.json",
        "model.safetensors.index.json",
    }:
        raise ValueError("Incomplete checkpoint proof")
    disk = binding(PROJECT)
    snapshot = {}
    if disk:
        path = (
            PROJECT
            / ".cache"
            / ("migration-" + str(disk.volume_id).upper()[:8])
            / "verified.json"
        )
        if path.is_file():
            data = json.loads(path.read_bytes())
            if data["uuid"].upper() == str(disk.volume_id).upper():
                snapshot = data
    for name, expected in receipt["files"].items():
        path = folder / name
        desc = pin["files"][name]
        if (
            expected != desc["hash"]
            or path.is_symlink()
            or path.stat().st_size != desc["size"]
        ):
            raise ValueError("Unexpected source hash or length")
        rel = str(path.relative_to(PROJECT))
        record = snapshot.get("external", {}).get(rel, {})
        s = path.stat()
        if (
            len(expected) == 64
            and record.get("inode") == s.st_ino
            and record.get("ctime") == s.st_ctime_ns
            and record.get("mtime") == s.st_mtime_ns
            and record.get("size") == s.st_size
            and snapshot["hashes"].get(record["first"]) == expected
        ):
            continue
        check(path, desc)
    with Store(folder) as store:
        for layer in range(40):
            store.expert_fields(layer)
    return {
        "source": receipt["repo"],
        "revision": receipt["revision"],
        "checkpoint_sha256": fingerprint(receipt["files"]),
        "inventory_sha256": digest(folder / "inventory.json"),
        "tokenizer_sha256": digest(folder / "tokenizer.json"),
        "template_sha256": digest(folder / "chat_template.jinja"),
    }


def host():
    return {
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "os": platform.mac_ver()[0],
        "python": platform.python_version(),
        "mlx": version("mlx"),
        "tokenizers": version("tokenizers"),
    }


def code_identity():
    package = PROJECT / "nanoquant-mlx/nanoquant_mlx"
    paths = [*package.glob("*.py"), *package.glob("mac/*.py"), package / "mac/q35.json"]
    paths += [
        PROJECT / "evals" / f"q35_{n}.py"
        for n in ("protocol", "completed", "trials", "study", "cli")
    ]
    return fingerprint({str(p.relative_to(PROJECT)): digest(p) for p in paths})


def label(name):
    if not isinstance(name, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9-]{0,72}", name
    ):
        raise ValueError("Invalid job label")
    return name
