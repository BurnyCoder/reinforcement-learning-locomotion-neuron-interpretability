"""Fixed, full-sentence velocity grammar. See reports/experiments/car-ppo/direction.md."""

import json
import re
from pathlib import Path

from locomotion.freeze import fingerprint
from locomotion.runtime import read, save_json

# re.fullmatch excludes position qualifications and extra sentences.
# https://docs.python.org/3/library/re.html#re.fullmatch
CLAUSE = (
    r"(larger(?: \(more positive\))?|smaller(?: \(more negative\))?|(?:large )?(?:positive|negative)) "
    r"(?:when|if) velocity is (positive|negative)(?: or zero)?"
)
PAIR = re.compile(
    r"response is " + CLAUSE + r"(?:,? and |; |, |\. )(?:response is )?" + CLAUSE + r"\.?"
)
EXPLICIT = (
    "response follows the sign of velocity: positive velocity yields positive response, "
    "negative velocity yields negative response."
)


def read_direction(rule):
    """Return +1 for right or −1 for left when the entire rule entails one ordering."""
    text = " ".join(rule.lower().split())
    if text == EXPLICIT:
        return 1
    match = PAIR.fullmatch(text)
    if not match:
        return None
    a, first, b, second = match.groups()
    if first == second:
        return None
    a, b = [v.split(" (")[0].removeprefix("large ") for v in (a, b)]
    if {a, b} not in ({"positive", "negative"}, {"larger", "smaller"}):
        return None
    return 1 if (a in {"larger", "positive"}) == (first == "positive") else -1


def plan(root):
    """Produce a complete, falsifiable list without consulting any test or outcome file."""
    writer = root / "language/write"
    frozen = root / "language/frozen.json"
    n = len(read(frozen)["entries"])
    if root.name != "car-ppo" or n != 256:
        raise ValueError("Incomplete PPO descriptions")
    rows = []
    for i in range(n):
        reply = read(writer / f"{i:04d}.json")
        rule = json.loads(reply["text"])["rule"]
        rows.append({"target": i, "sign": read_direction(rule), "rule": rule})
    return {"writer": fingerprint(frozen), "grammar": fingerprint(Path(__file__)), "rows": rows}


def selection(root):
    """Rebuild the panel before scoring. Reject any change in ordering, rule or selection."""
    path = root / "direction-plan.json"
    records = plan(root)
    if not path.exists():
        if (root / "test").exists() or (root / "edits/test").exists():
            raise ValueError("Cannot create the direction plan after opening the test")
        save_json(path, records)
    if read(path) != records:
        raise ValueError("Velocity claims changed after selection")
    return {r["target"]: r["sign"] for r in records["rows"] if r["sign"] is not None}
