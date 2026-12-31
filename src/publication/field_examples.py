"""Reproduce the exact observations Qwen saw. All computations use discovery only.

The twelve rows were sampled by rank for explanation. They are unsuitable for
evaluating prediction accuracy. Keep the separately scored new pairs intact.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from locomotion import language as lm
from locomotion import prompts
from locomotion.runtime import log, read
from supplement.field_inventory import arrays, rule_text
from transfer import prompts as other
from transfer.actor import stream

from .heldout import tree_response
from .replay import save


def order(values):
    """Report observable ties after rounding. Numeric zero has one value with either sign."""
    if len(values) != 12:
        raise ValueError("Expected the three groups of four")
    ranks = sorted(map(float, values))
    if not np.isfinite(ranks).all():
        raise ValueError("Invalid printed response")
    return len(set(ranks)), ranks[3] == ranks[4] or ranks[7] == ranks[8]


def validate_lines(lines, names):
    """Preserve even trailing zeroes in the values actually printed to the language model."""
    rows = []
    values = []
    for line in lines:
        fields = [word.split("=") for word in line.split()]
        if [k for k, _ in fields] != [*names, "response"]:
            raise ValueError("Observation order disagrees with writer vocabulary")
        rows.append([v for _, v in fields[:-1]])
        values.append(fields[-1][1])
    return rows, values


def examples(root):
    """Check all ranks, requests, signed responses and rule texts against the frozen data."""
    key = root.name
    ant = key == "ant-sb3"
    folder = root / "language"
    frozen = read(folder / "frozen.json")
    entries = frozen["entries"]
    # Match the collection context in run.py. Parallel reductions can change the
    # low bits of rotated responses and invalidate the exact data digest.
    # https://github.com/joblib/threadpoolctl#setting-the-maximum-size-of-thread-pools
    with threadpool_limits(limits=1, user_api="blas"):
        x, y, start = arrays(root, "discovery")
    if lm.digest(x, y, start) != frozen["inputs"]["data_sha256"] or y.shape[1] != len(entries):
        raise ValueError("Discovery record changed")
    names = list(lm.OBS_NAMES if ant else other.FEATURES[key])
    widths = lm.WIDTHS if ant else read(root / "rules/summary.json")["widths"]
    rules = []
    for layer, width in enumerate(widths):
        bank = read(root / f"rules/layer-{layer}.json")
        if len(bank["rules"]) != width:
            raise ValueError("Incomplete mathematical model")
        rules.extend(bank["rules"])
    items = []
    rows = []
    lookup = {}
    for i, entry in enumerate(entries):
        # The policies have separate original rank tie-break seeds.
        seed = i if ant else stream(key, "discovery", i, 501)
        ids, ties = lm.examples(y[:, i], seed)
        if (
            entry["target"] != i
            or not np.array_equal(ids, entry["rows"])
            or bool(ties) != entry["bands_overlap"]
        ):
            raise ValueError("Wrong set or order of rank examples")
        expected = prompts.writer(x[ids], y[ids, i]) if ant else other.writer(key, x[ids], y[ids, i])
        raw = read(folder / "write" / f"{i:04d}.json")
        if raw["request"]["messages"] != [{"role": "user", "content": expected}]:
            raise ValueError(f"{key} target {i} does not match the recorded prompt")
        visible, response = validate_lines(expected.splitlines()[1:-1], names)
        indices = []
        for row in visible:
            ix = lookup.setdefault(tuple(row), len(rows))
            if ix == len(rows):
                rows.append(row)
            indices.append(ix)
        # Native short rules were fitted using unrounded observations. No rotated
        # rule is substituted for an unavailable fit, including constant slots.
        tree = None
        if i < len(rules) and rules[i] is not None:
            tree = [f"{v:.6g}" for v in tree_response(rules[i], x[ids])]
        text = json.loads(raw["text"]) if rule_text(folder, entry) else {}
        distinct, tied = order(response)
        items.append(
            {
                "rows": indices,
                "tree": list(map(float, tree)) if tree else None,
                "response": response,
                "distinct": distinct,
                "tied": tied,
                "constant": entry["constant"],
                "prediction": text.get("prediction", "").strip(),
                "exceptions": text.get("exceptions", "").strip(),
            }
        )
    return {"key": key, "names": names, "widths": list(widths), "obs": rows, "items": items}


def foot_contrast(data, site):
    """Recheck a counterexample to the two signs mentioned in the Ant foot rule.

    Compare adjacent printed rows, never interpret them as successive frames.
    This is an illustration picked after inspection, not a held-out test.
    """
    i = data["widths"][0] + 165
    item = data["items"][i]
    cols = [data["names"].index(n) for n in ("goal_dx", "vz")]
    pairs = []
    for k, row in enumerate(item["rows"], 1):
        x, v = (float(data["obs"][row][j]) for j in cols)
        if x > 0 and v < 0:
            pairs.append((k, float(item["response"][k - 1])))
    for (a, high), (b, low) in pairwise(pairs):
        if b == a + 1 and high > 0 > low:
            return (
                f"**What made this neuron fire?** [Inspect Qwen’s examples]({site}?example=ant-sb3.{i}#rule-fields). "
                f"In rows {a} and {b}, the goal lies toward positive x (`goal_dx` above zero) "
                "and the torso is moving down (`vz` below zero). "
                f"Yet the responses are {high:+.2f} and {low:+.2f} standard deviations from the mean. "
                "Those signs alone cannot predict the response. The rows are separate observations from discovery. "
                "The film asks a different question about what happens when we force the response high."
            )
    raise ValueError("Check the foot example against the original writer prompt")


def export(base, studies):
    """Keep the original landing page small. Fetch just the requested policy on demand."""
    note = ""
    for study in studies:
        key = study["key"]
        root = base / "results"
        path = (root if key == "ant-sb3" else root / "transfer") / key
        data = examples(path)
        if (
            data["names"] != list(study["names"])
            or data["widths"] != list(study["widths"])
            or len(data["items"]) != len(study["rules"])
        ):
            raise ValueError("Rule viewer and evidence do not agree")
        save(Path(base) / f"docs/qwen-{key}.json", data)
        log(f"{key} verified {len(data['items'])} Qwen prompts")
        if key == "ant-sb3":
            from .hold_gallery import SITE

            note = foot_contrast(data, SITE)
    return note
