"""Freeze and verify the field-only diagnostic outside the original studies.

The adapters reuse the exact H2 response order and the H2 independent pairs.
No name or covariance sign is selected using a test observation.
"""

import json
from pathlib import Path

import numpy as np

from locomotion import language as lm
from locomotion import prompts, rules
from locomotion.runtime import read
from publication.blind import summary_hash
from transfer.ruleset import panel
from transfer.tasks import FEATURES
from transfer.trials import sample

from . import rule_fields as metric

EARLIER = ("ant-sb3", "car-ars", "car-ppo", "pointmass")
FILES = (
    "reports/field-protocol.md",
    "src/supplement/rule_fields.py",
    "src/supplement/field_inventory.py",
    "scripts/rule_fields.py",
)


def arrays(root, split):
    """Use the original H2 sampling convention, including Ant's full test trips."""
    if root.name == "ant-sb3":
        return rules.language_data(root, split)
    data = sample(root, split)
    return data["obs"], panel(root, root.name, data), data["start"]


def rule_text(folder, item):
    """Require the model's archived output to reconstruct the frozen description."""
    raw = read(folder / "write" / f"{item['target']:04d}.json")
    try:
        answer = json.loads(raw["text"])
    except json.JSONDecodeError:
        answer = {}
    valid = isinstance(answer, dict) and all(
        isinstance(answer.get(k), str) and answer[k].strip() for k in prompts.FIELDS
    )
    text = " ".join(answer[k].strip() for k in prompts.FIELDS) if valid else ""
    if item["description"] != text:
        raise ValueError("Rule did not reconstruct its frozen description")
    return answer["rule"] if valid else ""


def inventory(root):
    """Derive a deterministic lookup from the stored writer and discovery only."""
    writer = root / "language" / "frozen.json"
    frozen = read(writer)
    entries = frozen["entries"]
    if root.name == "ant-sb3":
        names, widths = lm.OBS_NAMES, lm.WIDTHS
    else:
        names, widths = FEATURES[root.name], read(root / "rules/summary.json")["widths"]
    obs, y, starts = arrays(root, "discovery")
    if obs.shape != (len(starts), len(names)) or len(set(names)) != len(names):
        raise ValueError("Observation vocabulary and archived columns disagree")
    if len(entries) != 2 * sum(widths) or [e["target"] for e in entries] != list(range(y.shape[1])):
        raise ValueError("Missing or reordered targets")
    if frozen["inputs"]["data_sha256"] != lm.digest(obs, y, starts):
        raise ValueError("Different writer inputs")
    fields = [metric.extract(names, rule_text(writer.parent, item)) for item in entries]
    return {
        "key": root.name,
        "retrospective": root.name in EARLIER,
        "source": {f: summary_hash(Path(f)) for f in FILES},
        "writer": summary_hash(writer),
        "names": list(names),
        "widths": list(widths),
        "selected": fields,
        "signs": metric.orientation(obs, y, starts).tolist(),
    }


def freeze(root, dest, create):
    """Prevent any new prospective selection once the first test has started."""
    file = dest / "freeze.json"
    if not file.exists():
        if not create:
            raise FileNotFoundError("Run and publish the inventory first")
        if root.name not in EARLIER and any(
            (root / s).exists() for s in ("test", "edits/test", "language/judge")
        ):
            raise ValueError("Cannot freeze a new inventory after opening the test")
    data = inventory(root)
    lm.pin(file, data)
    return data


def comparison(root, record):
    """Score only the signed field check. Reader answers are not prediction inputs."""
    folder = root / "language" / "judge"
    meta = read(folder / "inputs.json")
    obs, values, starts = arrays(root, "test")
    rows = np.asarray(meta["rows"])
    truth = np.asarray(read(folder / "truth.json")["labels"])
    if (
        meta["test_sha256"] != lm.digest(obs, values, starts)
        or meta["frozen_sha256"] != record["writer"]
    ):
        raise ValueError("Reader panel is bound to another test or different text")
    if not np.array_equal(starts[rows], meta["starts"]):
        raise ValueError("Wrong trip labels")
    metric.verify_labels(values, starts, rows, truth)
    ranks = lm.signed_truth(obs, rows).T
    scores = metric.field_scores(
        np.asarray(record["signs"]), record["selected"], record["widths"], truth, ranks
    )
    main, shuffled, all_fields = scores
    count = sum(record["widths"])
    by_pair = (main - shuffled).reshape(2, count, len(rows)).mean(axis=1)
    result = lm.intervals(*by_pair)
    for k, basis in enumerate(("native", "rotated")):
        part = slice(k * count, (k + 1) * count)
        lists = record["selected"][part]
        result[basis].update(
            named=sum(bool(names) for names in lists),
            targets=count,
            accuracy=float(main[part].mean()),
            shuffled=float(shuffled[part].mean()),
            uniform=float(all_fields[part].mean()),
            neutral=0.5,
        )
    return {
        "key": record["key"],
        "retrospective": record["retrospective"],
        "pairs": meta["starts"],
        "panel": summary_hash(folder / "inputs.json"),
        "estimates": result,
        "paired_gains": by_pair.tolist(),
        "per_target": {
            k: x.mean(axis=1).tolist()
            for k, x in zip(("assigned", "shuffled", "uniform"), scores, strict=True)
        },
    }
