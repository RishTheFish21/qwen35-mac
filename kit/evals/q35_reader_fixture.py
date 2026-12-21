"""Local synthetic short-answer exercise, independent of any external test set."""

import random
import re

from q35_completed import parse_answer


def item(domain, i, prompt, gold, rule, *, family=None, labels=None):
    key = f"{domain}-{i:02d}"
    return {
        "key": key,
        "domain": domain,
        "prompt": prompt,
        "gold": gold,
        "rule": rule,
        "family": family or key,
        "labels": labels,
    }


def ledger(i, render):
    """Build one distinct synthetic ledger. Fit length after chat rendering."""
    if type(i) is not int or not 0 <= i < 12:
        raise ValueError("Expected one of the twelve reading seeds")
    length = (4096, 8192)[i % 2]
    rng = random.Random(31764 + i)
    # Distinct keys across ledgers. Records never share a drawer or parcel.
    ids = rng.sample(range(10000, 99999), 440)
    drawers = ids[:220]
    parcels = ids[220:]
    seals = rng.sample(range(100000, 999999), 660)
    target = (i // 2) % 3
    head = (
        "Ledger for archive "
        + str(i + 1)
        + ". This is an excerpt. Each listed assignment connects a drawer to one parcel. Each initial seal belongs to one parcel. "
        "A confirmed update replaces the initial seal, even if the update is listed first. "
        "Proposals never take effect. The entries are not chronological.\n"
    )
    tail = (
        f"\nWhich seal is in effect for the parcel in drawer {drawers[0]}? "
        "Reply with the six-digit number only."
    )
    records = []
    for j in range(1, 220):
        records.extend(
            [
                f"Drawer {drawers[j]} holds parcel {parcels[j]}.",
                f"Parcel {parcels[j]} initial seal {seals[j]}.",
            ]
        )
        if j % 2:
            records.append(
                f"Confirmed update for parcel {parcels[j]} uses seal {seals[220 + j]}."
            )
        if j % 3 == 0:
            records.append(
                f"Proposal for parcel {parcels[j]} suggests seal {seals[440 + j]}."
            )
    rng.shuffle(records)
    important = [
        f"Drawer {drawers[0]} holds parcel {parcels[0]}.",
        f"Parcel {parcels[0]} initial seal {seals[0]}.",
        f"Proposal for parcel {parcels[0]} suggests seal {seals[440]}.",
    ]
    if target != 0:
        important.append(
            f"Confirmed update for parcel {parcels[0]} uses seal {seals[220]}."
        )
    places = ((0.06, 0.88, 0.48), (0.91, 0.64, 0.81, 0.08), (0.09, 0.15, 0.83, 0.67))[
        target
    ]

    def make(n, pad=0):
        lines = records[:n]
        for pos, s in sorted(zip(places, important, strict=True), reverse=True):
            lines.insert(int(n * pos), s)
        return head + "\n".join(lines) + "\nAlignment marks" + " ." * pad + tail

    # The four supported templates differ in length by one token. Use the
    # longest template to choose identical distractor records at every effort.
    slack = 25 - len(render("Ledger"))
    if slack not in (0, 1):
        raise ValueError("Changed ledger template")
    lo, hi = 0, len(records)
    if len(render(make(hi))) + slack <= length:
        raise ValueError("Need more distractors")
    while hi - lo > 1:
        k = (lo + hi) // 2
        if len(render(make(k))) + slack <= length:
            lo = k
        else:
            hi = k
    pad = length - len(render(make(lo)))
    prompt = make(lo, pad)
    if not 0 <= pad <= 24 or len(render(prompt)) != length:
        raise ArithmeticError("Unable to render a fixed-length ledger")
    return item(
        "reading", i, prompt, str(seals[0 if target == 0 else 220]), "numeric"
    ) | {"requested_tokens": length}


def questions(task):
    """Only vary the final drawer. Require an unambiguous lookup in the actual text."""
    prompt = task["prompt"]
    paragraph, tail = prompt.rsplit(
        "\nWhich seal is in effect for the parcel in drawer ", 1
    )
    if not re.fullmatch(r"\d{5}\? Reply with the six-digit number only\.", tail):
        raise ValueError("Unrecognized question")
    original = tail[:5]

    def pairs(pattern):
        xs = re.findall("^" + pattern + r"\.$", paragraph, flags=re.MULTILINE)
        d = dict(xs)
        if len(d) != len(xs):
            raise ValueError("Ambiguous ledger")
        return d

    assigned = pairs(r"Drawer (\d{5}) holds parcel (\d{5})")
    first = pairs(r"Parcel (\d{5}) initial seal (\d{6})")
    updates = pairs(r"Confirmed update for parcel (\d{5}) uses seal (\d{6})")
    final = first | updates
    if final.get(assigned.get(original)) != task["gold"]:
        raise ValueError("Wrong original ledger")
    out = [task]
    for i, updated in enumerate((True, False), 1):
        drawer = next(
            (
                k
                for k, v in assigned.items()
                if k != original and v in first and (v in updates) == updated
            ),
            None,
        )
        if drawer is None:
            raise ValueError("Missing independent branch")
        out.append(
            task
            | {
                "key": f"{task['key']}-follow-{i}",
                "prompt": paragraph
                + "\nWhich seal is in effect for the parcel in drawer "
                + drawer
                + tail[5:],
                "gold": final[assigned[drawer]],
            }
        )
    if len({r["gold"] for r in out}) != 3:
        raise ValueError("Duplicate answers")
    return out


def grade(task, response):
    if task["rule"] != "numeric" or task["labels"] is not None:
        raise ValueError("Numeric exercise required")
    value = parse_answer(response.strip(), None)
    expected = parse_answer(str(task["gold"]), None)
    return None if value is None else value == expected
