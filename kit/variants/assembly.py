"""Materialize the common 3/3/4 banks once, with independently checked APFS clones."""

from __future__ import annotations

import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from convert import pack, ranges
from refit import common
from share import parts

from . import PINS, fixed

DATA = Path(__file__).resolve().parent / "data"
bundle = pack.bundle
RESERVE = 12 * common.GIB
CONVERT = ".qwen-conversion-pending"
MARKER = common.MARKER


def target(name):
    if name not in PINS:
        raise ValueError("Unknown 3/3/4 build")
    p = DATA / (name + ".json")
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 1 << 20:
        raise ValueError("Missing target description")
    raw = ranges.require(p.read_bytes(), p.stat().st_size, PINS[name])
    d = json.loads(raw)
    rows = d["recipe"]["banks"]
    if (
        len(rows) != 40
        or len(d["files"]) != 57
        or any(
            r["layer"] != i
            or r["code"] != "334"
            or r["method"] != "h64x64-feedback-routed"
            or r["sha256"] != d["files"][bundle.bank_filename(i)]["sha256"]
            for i, r in enumerate(rows)
        )
    ):
        raise ValueError("Unrecognized expert plan")
    return raw, d


def donor(name):
    if name == "mixed6":
        return common.target(common.catalog(), name)[1]
    return target(name)[1]


def matching(desc, reuse):
    return [
        i
        for i in range(40)
        if reuse is not None
        and reuse["files"][bundle.bank_filename(i)]
        == desc["files"][bundle.bank_filename(i)]
        and reuse["recipe"]["banks"][i] == desc["recipe"]["banks"][i]
    ]


def plan(name, base=None):
    if base == name:
        raise ValueError("Use a different existing profile")
    _, d = target(name)
    copied = matching(d, donor(base) if base else None)
    if len(copied) != (11 if base == "mixed6" else 40 if base else 0):
        raise ValueError("Updated bank assignments")
    community = pack.template(pack.catalog(), "community")[1]
    lookup = [bundle.lookup_filename(i) for i in range(16)]
    if any(community["files"][k] != d["files"][k] for k in lookup):
        raise ValueError("Different lexical lookup")
    unchanged = lookup + [bundle.bank_filename(i) for i in copied]
    shared = sum(d["files"][k]["bytes"] for k in unchanged)
    return {
        "profile": name,
        "base": base,
        "sha256": d["sha256"],
        "payload": d["payload"],
        "fixed": d["files"][bundle.STATIC_FILE]["bytes"],
        "copied": copied,
        "fit": [i for i in range(40) if i not in copied],
        "shared": shared,
        "new": d["payload"] - shared,
        "precision": {k: v["bits"] for k, v in d["recipe"]["static"].items()},
    }


def existing(path):
    if path is None:
        return None
    for marker in (CONVERT, MARKER):
        if os.path.lexists(path / marker):
            raise ValueError("Finish the source build first")
    actual = bundle.inspect_bundle(path)[0]
    for name in (*PINS, "mixed6"):
        if actual == donor(name):
            return name
    raise ValueError("Only a finished Mixed6 or 3/3/4 model can supply reusable banks")


def locations(a):
    if a.out.is_symlink() or a.out.name in ("", ".", ".."):
        raise ValueError("Use a fresh output folder")
    parent = a.out.parent.resolve(strict=True)
    a.out = parent / a.out.name
    if not parent.is_dir():
        raise ValueError("Missing output parent")
    for key in ("community", "blocks", "trace", "original", "reuse"):
        loc = getattr(a, key)
        if loc is None:
            continue
        if loc.is_symlink() or not loc.is_dir():
            raise ValueError(f"Invalid input directory for {key}")
        root = loc.resolve(strict=True)
        if root == a.out or root in a.out.parents or a.out in root.parents:
            raise ValueError("Keep inputs separate from outputs")
        if key in ("community", "reuse") and root.stat().st_dev != parent.stat().st_dev:
            raise ValueError("Cloned bundles must be on the same APFS volume")
        setattr(a, key, root)
    return parent


def size(p, n):
    if p.is_symlink() or not p.is_file() or p.stat().st_size != n:
        raise ValueError(f"Missing or wrong-sized {p.name}")


def pending(p, tag):
    size(p, len(tag))
    if p.stat().st_nlink != 1 or p.read_text() != tag:
        raise ValueError("Resume requires the original pending build and settings")


def preflight(a):
    parent = locations(a)
    common.deployment(a.community, "community")
    if os.path.lexists(a.community / MARKER) or os.path.lexists(a.blocks / CONVERT):
        raise ValueError("Finish the base conversion first")
    spec = plan(a.profile, existing(a.reuse))
    key = common.pin(["fit334-v1", spec, common.CATALOG, PINS[a.profile]])
    if a.resume:
        if not a.out.is_dir() or parent.stat().st_dev != a.out.stat().st_dev:
            raise ValueError("Need a pending output on the same device")
        pending(a.out / MARKER, key)
    elif os.path.lexists(a.out):
        raise FileExistsError("Use a new directory or resume an incomplete build")
    for i, (_, _, n, _) in enumerate(pack.catalog()["ranges"]):
        size(a.blocks / f"block-{i:04d}.bf16", n)
    if spec["fit"]:
        if not a.original or not a.trace or os.path.lexists(a.trace / MARKER):
            raise ValueError(
                "Supply the verified --original and --trace inputs for missing banks"
            )
        c = common.catalog()
        for i in spec["fit"]:
            trace = c["traces"][i]
            size(a.trace / trace["file"], trace["bytes"])
        for name in {entry[0] for i in spec["fit"] for entry in c["weights"][i]}:
            size(a.original / name, c["shards"][name]["size"])
    new_names = [bundle.STATIC_FILE, *[bundle.bank_filename(i) for i in spec["fit"]]]
    d = target(a.profile)[1]
    need = sum(d["files"][k]["bytes"] for k in new_names if not (a.out / k).is_file())
    if shutil.disk_usage(parent).free < RESERVE + need + (64 << 20):
        raise ValueError("Insufficient free space for the new files and reserve")
    return spec, key


def fit(a, desc, indices, guard):
    from refit import experts
    from refit.alg import q35_rounding as rounding

    c = common.catalog()
    if (
        experts.layers(desc) != list(range(40))
        or rounding.SOURCE.is_symlink()
        or rounding.SOURCE.stat().st_size > 1 << 20
    ):
        raise ValueError("Unexpected recipe or rounding source")
    ranges.require(
        rounding.SOURCE.read_bytes(),
        rounding.SOURCE.stat().st_size,
        c["algorithms"]["q35_rounding.c"],
    )
    with ExitStack() as stack:
        src = experts.Sources(stack, a.original, c)
        kernel = stack.enter_context(rounding.compiled(a.out))
        for i in indices:
            start = perf_counter()
            name = bundle.bank_filename(i)
            meta = desc["files"][name]
            new = pack.component(
                a.out,
                name,
                meta["bytes"],
                meta["sha256"],
                lambda fd, layer=i: experts.bank(
                    fd, c, desc, a.trace, src, kernel, layer, a.workers, guard
                ),
                guard,
            )
            print(
                f"{'Fitted' if new else 'Verified'} {name} in {perf_counter() - start:.1f} s",
                flush=True,
            )
        src.check()


def materialize(a, spec, guard):
    blob, desc = target(a.profile)
    for name, sha in pack.SUPPORT.items():
        p = a.community / name
        if p.is_symlink() or not p.is_file() or not 0 < p.stat().st_size <= 24 << 20:
            raise ValueError("Unexpected support file")
        parts.publish(
            p, a.out / name, {"bytes": p.stat().st_size, "sha256": sha}, guard
        )
    for i in range(16):
        name = bundle.lookup_filename(i)
        parts.publish(a.community / name, a.out / name, desc["files"][name], guard)
    print("Verified metadata and 16 cloned lookup files", flush=True)
    n = fixed.build(a.community, a.blocks, a.out, desc, guard)
    print(f"Verified fixed.bin for {a.profile}, {n} BF16 projections", flush=True)
    for i in spec["copied"]:
        name = bundle.bank_filename(i)
        parts.publish(a.reuse / name, a.out / name, desc["files"][name], guard)
        print(f"Verified shared {name}", flush=True)
    if spec["fit"]:
        fit(a, desc, spec["fit"], guard)
    pack.component(
        a.out,
        bundle.INDEX,
        len(blob),
        PINS[a.profile],
        lambda fd: ranges.pwrite(fd, 0, blob),
        guard,
    )
    if bundle.inspect_bundle(a.out)[0] != desc:
        raise ValueError("Unmatched packed bundle")
    guard()
