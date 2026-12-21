"""Plan or launch local Qwen4 chat on an Apple silicon Mac."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
sys.path[:0] = [str(KIT), str(KIT / "nanoquant-mlx")]
from qwen_app import plan, rank

PICKER = """try
return POSIX path of (choose folder with prompt "Choose a completed Qwen4 bundle containing packed.json")
on error number -128
return ""
end try"""


def parameters(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--folder",
        type=Path,
        action="append",
        help="A finished model directory. Repeat only when ranking measured models.",
    )
    source.add_argument(
        "--pick", action="store_true", help="Select a model folder with Finder"
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print live memory eligibility without starting a chat",
    )
    parser.add_argument("--json", action="store_true", help="Use JSON for the plan")
    parser.add_argument(
        "--workspace", choices=("auto", *rank.WORKSPACES), default="auto"
    )
    parser.add_argument("--storage", choices=("auto", *plan.MODES), default="auto")
    parser.add_argument("--think-tokens", type=int, choices=(512, 2048))
    parser.add_argument(
        "--rank",
        action="store_true",
        help="Choose from a complete embedded development comparison",
    )
    parser.add_argument(
        "--within",
        choices=rank.DEADLINES,
        help="Rank by correct warm responses within this many seconds",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Start the local server without opening a browser",
    )
    parser.add_argument("--port", type=int)
    parser.add_argument("--idle-minutes", type=int, default=20)
    a = parser.parse_args(argv)
    a.rank = a.rank or bool(a.within)
    if not a.rank and a.folder and len(a.folder) > 1:
        parser.error("Use --rank for more than one bundle")
    if a.rank and (a.storage == "in-place" or a.think_tokens is not None):
        parser.error(
            "Ranking chooses the thinking allowance and requires temporary expert files"
        )
    if a.json and not a.plan:
        parser.error("--json requires --plan")
    if a.plan and (a.no_open or a.port is not None or a.idle_minutes != 20):
        parser.error("Server options require a chat session")
    if (
        a.port is not None
        and not 1024 <= a.port <= 65535
        or not 1 <= a.idle_minutes <= 120
    ):
        parser.error("Use port 1024 to 65535 and an idle timeout of 1 to 120 minutes")
    return a


def choose_folder():
    path = subprocess.check_output(
        ["/usr/bin/osascript", "-e", PICKER], text=True
    ).removesuffix("\n")
    return Path(path) if path else None


def scorecard(workspace):
    from qwen_app.cards import CARDS

    if workspace == "auto":
        workspace = next((k for k in rank.WORKSPACES if k in CARDS), None)
    if workspace not in CARDS:
        raise ValueError(
            "This kit has no complete ranking for that workspace. Choose a single folder without --rank."
        )
    f = HERE / f"{workspace}.json"
    if f.is_symlink() or not f.is_file() or f.stat().st_size > 1 << 20:
        raise ValueError("Missing or invalid scorecard")
    raw = f.read_bytes()
    data = json.loads(raw)
    if (
        hashlib.sha256(raw).hexdigest() != CARDS[workspace]
        or rank.workspace(data) != workspace
    ):
        raise ValueError("Mismatched scorecard")
    return rank.verified(data)


def conditions():
    from nanoquant_mlx.mac import guard

    vm = guard.vm()
    return {
        "ram": guard.sysctl("hw.memsize", "=Q"),
        "headroom": vm["free"] + vm["files"],
        "internal_free": shutil.disk_usage(Path("/System") / "Volumes" / "Data").free,
        "pressure": guard.pressure(),
        "powered": guard.on_ac(),
    }


def pick(a, folders, state):
    report = scorecard(a.workspace) if a.rank else None
    items = []
    paths = {}
    for path in folders:
        key, root, shape = plan.available(path.expanduser())
        if key in paths:
            raise ValueError("Use one folder per profile")
        paths[key] = root
        items.extend(plan.layouts(key, shape, root, state))
    if report is None:
        chosen = plan.choose(items, a.storage, a.workspace, a.think_tokens or 2048)
        kind = a.workspace
        storage = a.storage
    else:
        chosen = plan.measured(items, state, report, a.within or "cap")
        kind = rank.workspace(report)
        storage = "staged"
    eligible = [
        r
        for r in items
        if kind in ("auto", r["workspace"]) and storage in ("auto", r["storage"])
    ]
    return paths, {
        "conditions": state,
        "options": eligible,
        "selected": chosen,
        "ranked": a.rank,
        "deadline_s": int(a.within) if a.within else None,
        "scope": rank.SCOPE
        if a.rank
        else "Live memory forecast for one model. No measured score is used.",
    }


def display(result):
    state = result["conditions"]
    print(
        f"Qwen4 35B · {state['ram'] / plan.GIB:.0f} GiB Mac · {state['headroom'] / plan.GIB:.2f} GiB free plus reclaimable"
    )
    for r in result["options"]:
        status = ", ".join(r["blocked"]) or "available"
        print(
            f"  {r['profile']:<11} {r['workspace']:<9} {r['storage']:<9} {r['min_headroom'] / plan.GIB:>5.3f} GiB required · {status}"
        )
    selected = result["selected"]
    if not selected:
        print(
            "No eligible launch. Check memory, power and storage before trying again."
        )
        return
    s = selected
    print(
        f"Selected {s['profile']} · 16K context · Low · up to {s['thinking']} thinking tokens · {s['workspace']} workspace"
    )
    if s["temporary"]:
        print(
            f"Verified staging uses {s['temporary'] / plan.GIB:.3f} GiB of temporary internal storage."
        )
    else:
        print("Weights stay in place. Reading from an external drive may be slower.")
    if s["workspace"] == "small":
        print(
            "Prefetch is off. Prompts from 1,920 tokens onward can be slower and give different answers."
        )
    if result["ranked"]:
        print(result["scope"])
        target = (
            f"within {result['deadline_s']} seconds"
            if result["deadline_s"]
            else "at completion"
        )
        print(
            f"Development result {target} was {s['correct']} of {s['out_of']} · equal-domain score {s['weighted_score']:.1%}."
        )


def command(folder, row, a):
    base = [str(KIT / "qwen35"), *plan.arguments(folder, row)]
    service = [*base, "--serve", "--stats", "--idle-minutes", str(a.idle_minutes)]
    if not a.no_open:
        service += ["--open"]
    if a.port is not None:
        service += ["--port", str(a.port)]
    return [*base, "--plan"], service


def main(argv):
    os.umask(0o077)
    a = parameters(argv)
    if a.pick:
        folder = choose_folder()
        if not folder:
            return
        a.folder = [folder]
    paths, result = pick(a, a.folder, conditions())
    row = result["selected"]
    if row:
        env = dict(
            os.environ,
            PYTHONNOUSERSITE="1",
            PYTHONSAFEPATH="1",
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        for var in (
            "PYTHONPATH",
            "PYTHONHOME",
            "NQ_RUN_DIR",
            "NQ_BUNDLE_SHA256",
            "NQ_LIMIT_BYTES",
        ):
            env.pop(var, None)
        check, service = command(paths[row["profile"]], row, a)
        actual = json.loads(
            subprocess.check_output(check, cwd=KIT, env=env, timeout=60)
        )
        plan.validate(row, actual)
    if a.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
    if a.plan:
        return
    if not row:
        raise ValueError("No model was started")
    print("Keep power and the model drive connected. Control-C stops chat.", flush=True)
    os.execve(service[0], service, env)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (
        KeyError,
        ValueError,
        OSError,
        ImportError,
        subprocess.SubprocessError,
    ) as e:
        raise SystemExit(f"Qwen chat unavailable. {e}") from e
