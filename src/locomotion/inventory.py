"""Reconstruct the native discovery inventory offline from archived records.

The display follows rules.predict. Test, pilot, and rotated target values never
enter these rows. Discovery swap means are exploratory selection statistics.
"""

import json
from pathlib import Path

import numpy as np

from .ant import OBS_NAMES
from .prompts import FIELDS
from .runtime import read

LAYERS, WIDTH = 4, 256
NATIVE = LAYERS * WIDTH


def _rule(tree, mean, std):
    """Render every split, keeping the original thresholds and de-standardizing leaves.

    Compare float32 inputs as in rules.predict. Child indices and inequality follow
    https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html
    """
    if tree is None:
        if std != 0:
            raise ValueError("Missing discovery rule for a varying unit")
        return f"activation = {mean}"

    def visit(node, indent):
        left = tree["left"][node]
        if left == -1:
            yield f"{indent}activation = {mean + std * tree['value'][node]}"
            return
        field = OBS_NAMES[tree["feature"][node]]
        yield f"{indent}if {field} <= {tree['threshold'][node]}"
        yield from visit(left, indent + "  ")
        yield f"{indent}else"
        yield from visit(tree["right"][node], indent + "  ")

    return "\n".join(visit(0, ""))


def _descriptions(folder):
    """Prefer the frozen H2 descriptions. During writing, mirror language.write validation."""
    descriptions = [None] * NATIVE
    frozen = folder / "frozen.json"
    writer = folder / "write"
    if frozen.exists():
        record = read(frozen)
        if "qwen" not in record["writer"]["file"].lower():
            return descriptions
        for item in record["entries"]:
            target, text = item["target"], item["description"]
            if 0 <= target < NATIVE and isinstance(text, str) and text.strip():
                descriptions[target] = text.strip()
        return descriptions

    manifest = writer / "model.json"
    if not manifest.exists() or "qwen" not in read(manifest)["file"].lower():
        return descriptions
    for path in writer.glob("[0-9][0-9][0-9][0-9].json"):
        target = int(path.stem)
        if target >= NATIVE:
            continue
        reply = read(path)
        if reply.get("finish") != "stop":
            continue
        try:
            answer = json.loads(reply["text"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if isinstance(answer, dict) and all(
            isinstance(answer.get(k), str) and answer[k].strip() for k in FIELDS
        ):
            descriptions[target] = " ".join(answer[k].strip() for k in FIELDS)
    return descriptions


def _swaps(folder):
    """Require the complete discovery panel and a single paired swap per unit per reset."""
    missing = [None] * NATIVE
    path = folder / "summary.json"
    if not path.exists():
        return missing
    summary = read(path)
    if not summary["complete"] or summary["phase"] != "discovery":
        return missing
    n = summary["planned_starts"]
    if n < 1 or summary["starts"] != n:
        return missing
    effects = np.empty((n, 2, NATIVE))
    for start in range(n):
        path = folder / f"start_{start:03d}.npz"
        if not path.exists():
            return missing
        with np.load(path, allow_pickle=False) as data:
            if int(data["index"]) != start or str(data["signature"]) != summary["signature"]:
                raise ValueError(f"Inconsistent discovery archive at {path}")
            mask = data["arm"] == "swap"
            ids = np.ravel_multi_index((data["layer"][mask], data["unit"][mask]), (LAYERS, WIDTH))
            paired = data["d5"][:, mask]
            if not np.array_equal(np.sort(ids), np.arange(NATIVE)):
                raise ValueError(f"Missing or duplicated discovery units at {path}")
            if paired.shape != (2, NATIVE) or not np.isfinite(paired).all():
                raise ValueError(f"Invalid paired swaps at {path}")
            effects[start] = paired[:, np.argsort(ids)]
    return effects.mean(axis=(0, 1)).tolist()


def inventory(root: Path) -> list[dict]:
    """Return all native neurons in layer-major order once all four rule files exist."""
    folder = root / "rules"
    layers = [folder / f"layer-{i}.json" for i in range(LAYERS)]
    if not (folder / "stats.npz").exists() or not all(path.exists() for path in layers):
        return []
    with np.load(folder / "stats.npz", allow_pickle=False) as stats:
        mean, std, positive = (stats[key] for key in ("mean", "std", "positive"))
    if any(array.shape != (LAYERS, WIDTH) for array in (mean, std, positive)):
        raise ValueError("Expected statistics for all 1,024 Ant units")
    # Allow roundoff in the weighted mean of identical 0/1 indicators only.
    if not np.all((positive >= -1e-12) & (positive <= 1 + 1e-12)):
        raise ValueError("Impossible discovery firing frequency")
    positive = np.clip(positive, 0, 1)
    descriptions = _descriptions(root / "language")
    swaps = _swaps(root / "steering" / "discovery")
    rows = []
    for layer, path in enumerate(layers):
        data = read(path)
        if len(data["rules"]) != WIDTH or not (
            np.array_equal(data["mean"], mean[layer]) and np.array_equal(data["std"], std[layer])
        ):
            raise ValueError(f"Rules and discovery statistics disagree at {path}")
        for unit, tree in enumerate(data["rules"]):
            index = layer * WIDTH + unit
            mu, sd = float(mean[layer, unit]), float(std[layer, unit])
            rows.append(dict(
                layer=layer, unit=unit, mean=mu, std=sd,
                positive=float(positive[layer, unit]),
                rule=_rule(tree, mu, sd), description=descriptions[index],
                swap=swaps[index], control=None,
            ))
    return rows
