"""Check a pinned local Mac environment and inventory its package notices offline.

Only report package names, version and notice metadata, and reproducible digests.
A local inventory alone cannot establish provenance or redistribution permission.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from importlib.metadata import distribution
from pathlib import Path


def pins(text):
    result = {}
    for line in text.replace("\\\n", " ").splitlines():
        if not line.strip():
            continue
        name, *checks = line.split()
        parsed = re.fullmatch(r"([a-z0-9]+(?:-[a-z0-9]+)*)==([A-Za-z0-9_.+]+)", name)
        if (
            not parsed
            or not checks
            or len(checks) != len(set(checks))
            or any(not re.fullmatch("--hash=sha256:[a-f0-9]{64}", h) for h in checks)
        ):
            raise ValueError("Need fully pinned versions and unique SHA-256 entries")
        package, version = parsed.groups()
        if package in result:
            raise ValueError("Repeated package")
        result[package] = (version, len(checks))
    if not result:
        raise ValueError("Empty lock")
    return result


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256")


def license_label(metadata):
    for key in ("License-Expression", "License"):
        value = metadata.get(key)
        if value and len(value) < 240 and "\n" not in value and value != "UNKNOWN":
            return {"field": key, "text": value}
    classifiers = [
        s.split(" :: ")[-1]
        for s in metadata.get_all("Classifier", [])
        if s.startswith("License :: ")
    ]
    return (
        {"field": "Classifier", "text": " / ".join(classifiers)}
        if classifiers
        else None
    )


def audit(name, version, count):
    d = distribution(name)
    if (
        re.sub(r"[-_.]+", "-", d.metadata["Name"].lower()) != name
        or d.version != version
        or not d.files
    ):
        raise ValueError(f"Different or incomplete package {name}")
    root = Path(d.locate_file("")).resolve()
    notices = []
    checked = 0
    # Skip interpreter-specific entry points and install-time metadata. Validate
    # SHA-256s from the installed RECORD before indexing a wheel notice.
    for entry in d.files:
        if entry.parts[0] == ".." or not entry.hash or entry.hash.mode != "sha256":
            continue
        file = Path(d.locate_file(entry))
        if (
            not file.resolve().is_relative_to(root)
            or not file.is_file()
            or file.is_symlink()
        ):
            raise ValueError(f"Unexpected path in {name}")
        h = digest(file)
        if (
            base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode()
            != entry.hash.value
        ):
            raise ValueError(f"Installed file differs in {name}")
        checked += 1
        if ".dist-info" in entry.parts[0] and any(
            t in str(entry).lower() for t in ("license", "copying", "notice")
        ):
            notices.append(
                {
                    "file": str(entry),
                    "bytes": file.stat().st_size,
                    "sha256": h.hexdigest(),
                }
            )
    if not checked:
        raise ValueError(f"No verified wheel records for {name}")
    return {
        "name": name,
        "version": version,
        "accepted_hashes": count,
        "declared": license_label(d.metadata),
        "checked_files": checked,
        "notices": sorted(notices, key=lambda x: x["file"]),
    }


def inventory(path):
    items = [audit(k, v, c) for k, (v, c) in sorted(pins(path.read_text()).items())]
    return {
        "format": "qwen35-dependency-record-v1",
        "lock_sha256": digest(path).hexdigest(),
        "distributions": items,
        "missing_notice_file": [x["name"] for x in items if not x["notices"]],
        "scope": "One Apple silicon Python 3.12 installation. A dependency inventory, without a licensing conclusion. No model or executable dependencies included in the source archive.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--lock",
        type=Path,
        default=Path(__file__).with_name("q35-mac-hashes.txt"),
    )
    p.add_argument("--write", type=Path)
    a = p.parse_args()
    result = inventory(a.lock)
    if a.write:
        with a.write.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
    print(
        "Distributions",
        len(result["distributions"]),
        "· checked files",
        sum(x["checked_files"] for x in result["distributions"]),
    )
    print("No separate wheel notice located", result["missing_notice_file"])
