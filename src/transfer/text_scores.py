"""Report descriptive transfer text results only after complete offline replay."""

import numpy as np

from locomotion import language as lm
from locomotion.runtime import log, read, save_json
from publication.blind import profile


def _mean(values):
    """Empty sparse or untied subsets have undefined accuracy."""
    return float(np.mean(values)) if np.size(values) else None


def _panels(folder, frozen, truth, choices, actual, null):
    """Expose every target, including invalid choices and discovery constants."""
    units = []
    for i, entry in enumerate(frozen):
        r = read(folder / f"{i:04d}/choices.json")
        untied = truth[i] != 0
        row = {
            "target": i,
            "constant": entry["constant"],
            "accuracy": _mean(actual[i]),
            "shuffled_accuracy": _mean(null[i]),
            "untied_accuracy": _mean(actual[i, untied]),
            "ties": int((~untied).sum()),
            "valid": int(np.count_nonzero(choices[i])),
        }
        if "wrong" in r:
            row["wrong_accuracy"] = _mean(lm.points(truth[i], np.array(r["wrong"])))
        if "sparse" in r:
            extra = r["sparse"]
            row["sparse_n"] = len(extra["choices"])
            row["sparse_accuracy"] = _mean(
                lm.points(np.array(extra["truth"]), np.array(extra["choices"]))
            )
        units.append(row)
    return units


def score(study):
    """Rebuild the blinded experiment and retain its calibration regardless of test performance."""
    study.write(None, None)
    calibration = study.calibrate(None)
    study.judge(None, None)
    folder = study.folder / "judge"
    frozen = read(study.folder / "frozen.json")["entries"]
    truth = np.asarray(read(folder / "truth.json")["labels"])
    absent = np.array(read(folder / "absent.json")["choices"])
    choices = np.array([read(folder / f"{i:04d}/choices.json")["choices"] for i in range(study.size)])
    if truth.shape != choices.shape or truth.shape != (study.size, 32) or absent.shape != (32,):
        raise ValueError("Incomplete panel")
    actual = lm.points(truth, choices)
    baseline = lm.shuffled(truth, choices, widths=study.widths)
    units = _panels(folder, frozen, truth, choices, actual, baseline)
    effects = (actual - baseline).reshape(2, sum(study.widths), -1).mean(axis=1)
    summary = lm.intervals(*effects)
    for name, ids in zip(("native", "rotated"), np.split(np.arange(study.size), 2), strict=True):
        untied = truth[ids] != 0
        wrong = [units[i]["wrong_accuracy"] for i in ids if "wrong_accuracy" in units[i]]
        sparse = [
            units[i]["sparse_accuracy"] for i in ids if units[i].get("sparse_accuracy") is not None
        ]
        summary[name].update(
            accuracy=_mean(actual[ids]),
            shuffled_accuracy=_mean(baseline[ids]),
            untied_accuracy=_mean(actual[ids][untied]),
            untied_shuffled_accuracy=_mean(baseline[ids][untied]),
            untied_gain=_mean((actual[ids] - baseline[ids])[untied]),
            ties=int((~untied).sum()),
            valid_fraction=_mean(choices[ids] != 0),
            no_description_accuracy=_mean(lm.points(truth[ids], absent)),
            wrong_n=len(wrong),
            wrong_accuracy=_mean(wrong),
            sparse_n=len(sparse),
            sparse_accuracy=_mean(sparse),
            profile=profile(truth[ids], choices[ids], absent),
        )
    for k in ("native", "rotated", "difference"):
        summary[k]["conclusion"] = (
            "inconclusive"
            if not calibration["passed"]
            else "supported"
            if summary[k]["ci95"][0] > 0
            else "no established advantage"
        )
    summary.update(
        key=study.key,
        complete=True,
        replay_verified=True,
        total=study.size,
        completed=len(frozen),
        calibration=calibration,
    )
    save_json(study.folder / "units.json", {"units": units})
    save_json(study.folder / "summary.json", summary)
    log(f"{study.key} H2 {summary}")
    return summary
