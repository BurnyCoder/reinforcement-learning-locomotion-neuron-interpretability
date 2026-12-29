"""Display paired first-start trajectories without synthesizing missing decisions.

The plotted position comes from the simulator state. The explanatory inputs and
motor commands stay aligned with the pre-action observation used in the fit.
"""

import numpy as np
from scipy.stats import binomtest

from locomotion.freeze import fingerprint
from locomotion.runtime import read


def rate_note(arms):
    """Report separate exact binomial intervals even when all observed contrasts tie.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html
    """
    estimates = []
    for arm, row in arms.items():
        ci = binomtest(row["arrived"], row["starts"]).proportion_ci(method="exact")
        estimates.append(f"{arm} {ci.low:.2%} to {ci.high:.2%}")
    return (
        "Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are "
        + ", ".join(estimates)
        + ". These quantify each rate separately. Identical paired outcomes "
        "can give an empirical bootstrap interval of zero width even with uncertain future success."
    )


def paths(folder, frames):
    """Retain the first trip, all selected decision times and the true terminal point."""
    controls = folder / "controls/summary.json"
    runs = {"actor": read(folder / "pilot/summary.json")}
    if controls.exists():
        record = read(controls)
        runs.update(zero=record, random=record)
    traces = {}
    frames = np.asarray(frames, dtype=int)
    if not (frames[0] == 0 and np.all(np.diff(frames) > 0)):
        raise ValueError("Invalid pilot decision indices")
    for arm, report in runs.items():
        name = f"{arm}/0000.npz"
        path = folder / ("pilot" if arm == "actor" else "controls") / name
        if fingerprint(path) != report["files"][name]:
            raise ValueError("Pilot trajectory changed")
        with np.load(path, allow_pickle=False) as data:
            state = data["state"]
            if int(data["index"]) != 0 or str(data["arm"]) != arm or str(data["key"]) != folder.name:
                raise ValueError("Unmatched pilot trace")
            n = len(state) - 1
            if arm == "actor":
                first, seed = state[0], int(data["seed"])
                if frames[-1] != n - 1:
                    raise ValueError("Last sample must precede the terminal state")
            elif int(data["seed"]) != seed or not np.array_equal(first, state[0]):
                raise ValueError("Control must share the original start")
            # Long paths keep a compact view, always retaining the same selected times.
            stride = np.rint(np.linspace(0, n, min(241, n + 1))).astype(int)
            index = np.union1d(stride, frames[frames <= n])
            traces[arm] = {
                "frame": index.tolist(),
                "xy": state[index, :2].tolist(),
                "arrived": bool(data["arrived"].any()),
                "fell": bool(data["fell"].any()),
            }
    return traces
