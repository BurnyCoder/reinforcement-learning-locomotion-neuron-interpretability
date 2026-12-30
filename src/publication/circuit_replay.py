"""Export each pair of matched visits to a lossless, indexed browser playback."""

import json
from hashlib import sha256

import numpy as np

from locomotion.runtime import read

from .circuit_movie import choose, paths, verified


def turns(positions):
    """Last recorded pose before a reversal. Ignore pauses until motion resumes."""
    dx = np.diff(positions)
    if not np.isfinite(dx).all():
        raise ValueError("Invalid recorded MountainCar position")
    moving = np.flatnonzero(dx)
    right = dx[moving] > 0
    return moving[1:][right[1:] != right[:-1]].tolist()


def describe_turns(m, tracks):
    """Check that the pictured cars descend toward the low point before moving uphill."""
    # Gym 0.21 draws h(x) = .45 sin(3x) + .55 with a minimum at -pi/6.
    # https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py
    bottom = -np.pi / 6
    x = [p["states"][:, 0] for p in tracks]
    if not all(q[0] == m["initial"][0] < bottom < q.max() for q in x):
        raise ValueError("Revisit the opening slope of the four-car example")
    (crossing,) = {int(np.flatnonzero(q >= bottom)[0]) for q in x}
    if not all(np.all(np.diff(q[: crossing + 1]) > 0) for q in x):
        raise ValueError("The opening direction changed")
    marks = [turns(q) for q in x]
    a, b, c, d = map(len, marks)
    if not (a == b == c >= 2 and d > a):
        raise ValueError("Revisit the description of the return trips")
    peaks = [float(q[t[0]]) for q, t in zip(x, marks, strict=True)]
    lows = [float(q[t[1]]) for q, t in zip(x, marks, strict=True)]
    if not (max(peaks[:3]) < peaks[3] < 0 and lows[3] > lows[2]):
        raise ValueError("Wrong order of the illustrated turning points")
    m.update(turns=marks, crossed=crossing)
    return (
        f"On its first swing the lower-right car gets farthest to the right. "
        f"It turns back at position {peaks[3]:+.3f}, compared with {peaks[2]:+.3f} for purple. "
        f"On the return it only gets back to {lows[3]:+.3f}, while purple reaches {lows[2]:+.3f}. "
        f"The lower-right car reverses direction {d} times before finishing. "
        f"Each other car reverses {a} times. These counts describe the filmed visit."
    )


def pack(panel):
    """Three little-endian floats per action. The last pose has only position and velocity."""
    states, actions = panel["states"], panel["commands"]
    if len(states) != len(actions) + 1:
        raise ValueError("Missing or repeated terminal pose")
    data = np.empty(3 * len(actions) + 2, dtype="<f4")
    data[::3], data[1::3], data[2::3] = states[:, 0], states[:, 1], actions
    for actual, original in zip([data[::3], data[1::3], data[2::3]], [*states.T, actions], strict=True):
        if not np.array_equal(actual, original):
            raise ValueError("The browser export would round a recorded number")
    return data.tobytes()


def summary(items):
    """Each reset with a match contributes both visits, even when a branch timed out."""
    ids = {(r["start"], r["visit"]) for r in items}
    starts = {i for i, _ in ids}
    if ids != {(i, k) for k in (0, 1) for i in starts} or len(ids) != len(items):
        raise ValueError("Incomplete paired export")
    gaps = np.array([r["difference"] for r in items])
    return {
        "visits": len(gaps),
        "mean": float(gaps.mean()),
        "matches": len(starts),
        "positive": int((gaps > 0).sum()),
        "negative": int((gaps < 0).sum()),
        "tied": int((gaps == 0).sum()),
        "median": float(np.median(gaps)),
    }


def export(root, folder):
    """All four panels on all matched suffixes, anchored to the filmed example nearest the median."""
    key, trials, items = verified(root)
    report = read(root / "circuit/summary.json")["results"]
    choice = report[key]
    movie = read(root / "movie.json")
    selected = choose(items)
    if selected != movie["selected"]:
        raise ValueError("Movie and viewer use different examples")
    d = summary(items)
    if d["mean"] != choice["delay_diff"]["mean"] or d["matches"] != choice["matches"]:
        raise ValueError("Displayed gap does not reproduce the experiment")
    result = {
        **d,
        "rule": read(root / "freeze.json")["rules"][8],
        "weight": read(root / "freeze.json")["configs"][key]["head"][2],
        "selected": items.index(selected),
        "choice": key,
        "rate": movie["fps"] / 2,
        "interval": choice["delay_diff"]["interval"],
        "starts": choice["starts"],
        "original": report["original"]["delay"]["mean"],
        "new": choice["delay"]["mean"],
        "cases": [],
    }
    binary = bytearray()
    for item in items:
        trial = trials[item["start"]]
        tracks = []
        for panel in paths(root, key, trial, item):
            tracks.append(
                {
                    "offset": len(binary) // 4,
                    "n": len(panel["commands"]),
                    "hit": panel["hit"],
                    "turns": turns(panel["states"][:, 0]),
                }
            )
            binary.extend(pack(panel))
        result["cases"].append({**item, "tracks": tracks})
    result["bytes"] = len(binary)
    result["sha256"] = sha256(binary).hexdigest()
    (folder / "ars-replay.bin").write_bytes(binary)
    (folder / "ars-replay.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result
