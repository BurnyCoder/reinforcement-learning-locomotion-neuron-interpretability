"""Report both candidates and the contrasts that prevented acceptance.

Use the same experiment record for the paper, video caption and explorer.
"""

from pathlib import Path

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read

from .blind import summary_hash
from .hold_gallery import SITE
from .ledger import machine, samples


def peers(root, data):
    """Unpack the averages so a fast peer or a damaging control remains visible."""
    plan = read(root / "freeze.json")
    values, falls = [], []
    for path in sorted(data["files"]):
        with np.load(root / "trips" / path, allow_pickle=False) as block:
            names = block["names"].tolist()
            ii = [
                [names.index(f"peer-{k}-{j}") for j in range(len(units))]
                for k, units in enumerate(plan["peers"])
            ]
            x = block["x"]
            values.append((x[ii, -1] - x[ii, 0]) / data["seconds"])
            falls.append(block["fell"][ii])
    v = np.asarray(values)
    result = []
    counts = np.sum(falls, axis=0)
    for k, units in enumerate(plan["peers"]):
        selected = np.asarray(data["per_start"][f"target-{k}"])
        np.testing.assert_allclose(
            v[:, k].mean(axis=1), data["per_start"][f"peer-{k}"], atol=1e-12, rtol=0
        )
        result.append(
            [
                {
                    "unit": unit,
                    "mean": float(v[:, k, j].mean()),
                    "falls": int(counts[k, j]),
                    "faster": int(np.sum(v[:, k, j] > selected)),
                }
                for j, unit in enumerate(units)
            ]
        )
    return result


def load(root):
    """Only admit a complete matched study whose raw recordings pass both scorers."""
    if not (root / "movie.json").exists():
        return None
    from hopper_hold.analysis import summarize
    from hopper_hold.design import locked

    from .hopper_movie import evidence

    proof = read(root / "audit.json")
    data = read(root / "summary.json")
    if not proof["verified"] or proof["source"] != summary_hash(root / "summary.json"):
        raise ValueError("No matching independent verification")
    if root.resolve() != Path("results/hopper-hold").resolve():
        raise ValueError("Build from the checkout root to verify the recorded paths")
    if data != summarize(locked()):
        raise ValueError("Hopper contrasts changed")
    _, _, meta = evidence(root)
    movie = read(root / "movie.json")
    if any(v != movie[k] for k, v in meta.items()) or movie["geometry_error"] > 1e-6:
        raise ValueError("Film from a different start")
    for name, value in movie["sha256"].items():
        if fingerprint(root.parent.parent / "docs" / name) != value:
            raise ValueError("Film file changed")
    return {
        **data,
        "movie": movie,
        "proof": proof,
        "resources": machine(samples(root)),
        "peers": peers(root, data),
    }


def relative(data):
    """Express gains against intact speed and show when controls also did well."""
    speed = data["table"]["original"]["speed"]
    ratios = []
    leads = []
    for k, t in enumerate(data["tests"]):
        ratios.append(f"L{k} U{t['unit']} {t['contrasts'][0]['mean'] / speed:+.1%}")
        leads.extend(f"L{k} U{p['unit']}" for p in data["peers"][k] if p["faster"] == data["n"])
    extra = (
        "Individual controls also improved speed. Suppressing any one of "
        + ", ".join(leads)
        + " beat the selected neuron in the same layer on every start."
        if leads
        else "No individual peer beat the corresponding candidate on every start."
    )
    return (
        "Changes in mean speed relative to intact were "
        + " and ".join(ratios)
        + ". The tests compare against control averages. "
        + extra
    )


def interpretation(t):
    """List each failed condition rather than inferring a verdict from the observed mean."""
    failures = [c["label"] for c in t["contrasts"] if not c["passed"]]
    if t["new_falls"]:
        failures.append("new fall")
    if t["pass"] == bool(failures):
        raise ValueError("Contradictory suppression verdict")
    name = f"L{t['layer']} U{t['unit']}"
    if failures:
        return f"{name} did not pass. Unmet conditions include " + ", ".join(failures) + "."
    return f"{name} passed all three speed comparisons without a new fall."


def pulse(data):
    """Distinguish a detectable change in command from an improvement in the task."""
    row = data["burst"]
    count = data["n"]
    return (
        f"Silencing L1 U172 throughout the trip changed a bounded motor command on {row['all']} of {count} starts. "
        f"Silencing it only at the scheduled sampling times changed a command on {row['grid']} of {count}. "
        f"The secondary prediction {'passed' if row['pass'] else 'failed'}. "
        "These counts concern command differences, regardless of whether movement improved."
    )


def caption(data):
    """Distinguish the three filmed outcomes from the grouped speed estimates."""
    movie = data["movie"]
    distance = movie["distance"]
    labels = ("teal", "purple", "orange")
    endings = [
        f"{label} fell at {t:.2f} s"
        for label, t, fell in zip(labels, movie["durations"], movie["falls"], strict=True)
        if fell
    ]
    end = ", ".join(endings).capitalize() + "." if endings else "All three finished upright."
    return (
        "Read from the top down. Teal uses the original policy. Purple adds a change in a fixed random direction. "
        "Orange holds L1 U233 at zero from the first decision. Each row has the same starting body, scale and clock. "
        "Follow the white torso markers against the vertical lines. "
        f"By {data['seconds']:.2f} seconds, teal had travelled {distance[0]:.2f} units, purple {distance[1]:.2f} "
        f"and orange {distance[2]:.2f}. {end} "
        f"This is start {movie['start']:03d}, closest to the median change for this neuron. "
        f"The bottom numbers compare speed across all {data['n']} starts. Purple shows just one of the random controls."
    )


def preview(data):
    """Tie the placement of the replay to the prespecified full-trip criterion."""
    t = data["tests"][1]
    clip = data["movie"]
    c = t["contrasts"][0]
    name = clip["name"]
    link = SITE + name + ".mp4"
    return (
        "### Hopper · Does silencing one neuron change the pace?\n\n"
        f"**{interpretation(t)}** The mean speed change from the original was {c['mean']:+.3f} units per second "
        f"(95% interval {c['ci'][0]:+.3f} to {c['ci'][1]:+.3f}). "
        + relative(data)
        + "\n\n"
        + caption(data)
        + "\n\n"
        f"[![Hopper from the side in three synchronized lanes, original, random and held at zero.](docs/{name}.gif)]({link})\n\n"
        f"[MP4]({link}) · [All starts]({SITE}#hopper-film) · "
        f"[Qwen’s examples for L1 U233]({SITE}?example=hopper.{256 + t['unit']}#rule-fields) · "
        f"[Filmed trial]({clip['path']}) · [Both neurons and controls](reports/experiments/hopper-hold/experiment.md)"
    )


def describe(r, data):
    r.section("Hopper from reset to the end of the trip")
    r.text(
        f"We compared {data['branches']} branches on each of {data['n']} fresh starts, "
        f"recording {data['decisions']:,} decisions. Speed is net forward distance divided by "
        f"the scheduled {data['seconds']:.2f} seconds. Distance stops accumulating after a fall. "
        "Peer controls suppress a different matched neuron for the full trip. Dense controls draw a direction "
        "per body and keep it fixed, matching the magnitude of the candidate's suppression at the current state."
    )
    paths = []
    labels = {"original": "Original", "sham": "Sham", "grid": "Grid only", "burst": "Burst unit"}
    for i, test in enumerate(data["tests"]):
        labels.update(
            {
                f"target-{i}": f"L{test['layer']} U{test['unit']}",
                f"peer-{i}": f"Peers L{i}",
                f"dense-{i}": f"Dense L{i}",
            }
        )
    for key, v in data["table"].items():
        paths.append(
            [
                labels[key],
                f"{v['speed']:.4f}",
                f"{v['return']:.1f}",
                f"{v['falls']}/{v['n']}",
                f"{v['rms']:.3f}",
                f"{v['negative']:.1%}",
            ]
        )
    r.table(["Arm", "Speed", "Return", "Falls", "RMS edit", "Negative"], paths)
    r.text(
        "RMS edit is the root mean square hidden displacement over actual decisions. Negative is the fraction with a negative response after the edit, which cannot occur naturally after rectification. Pooled control counts are descriptive. Resampling gives each start equal weight."
    )
    estimates = []
    for i, test in enumerate(data["tests"]):
        for c in test["contrasts"]:
            estimates.append(
                [
                    f"L{i} vs {c['label']}",
                    f"{c['mean']:+.4f}",
                    f"{c['ci'][0]:+.4f}",
                    f"{c['ci'][1]:+.4f}",
                    f"{c['lower']:+.4f}",
                    f"{c['threshold']:.2f}",
                ]
            )
    r.table(["Contrast", "Mean", "Low", "High", "Lower", "Margin"], estimates)
    r.text(
        "Low and high give the paired 95% interval. Lower is the simultaneous one-sided limit with Bonferroni correction across the six comparisons. Each limit must exceed its margin. "
        + " ".join(map(interpretation, data["tests"]))
    )
    r.text(relative(data))
    r.text(
        "This breakdown was added after examining the registered comparisons. Faster counts the starts on which the individual control beat its layer's candidate. Falls reduce the distance estimate."
    )
    r.table(
        ["Control", "Speed", "Faster", "Falls"],
        [
            [f"L{k} U{p['unit']}", f"{p['mean']:.4f}", str(p["faster"]), str(p["falls"])]
            for k, group in enumerate(data["peers"])
            for p in group
        ],
    )
    r.text(pulse(data))
    when = [v[1] for v in data["burst"]["first"] if v[1] >= 0]
    wins = sum(
        v > o for v, o in zip(data["per_start"]["burst"], data["per_start"]["original"], strict=True)
    )
    if when:
        r.text(
            f"First differences occurred between decision indices {min(when)} and {max(when)}. Full suppression of the burst increased speed on {wins} of {data['n']} starts."
        )
    r.text(caption(data))
    r.typ.append(
        f'#figure(image("../docs/hopper-speed.png",width:92%),caption:[Hopper at the end of the illustrated trial. #link("{SITE}hopper-speed.mp4")[Replay]])'
    )
    r.text(
        f"Independent replay of the distance calculation from reward and control costs agreed within {data['proof']['max_distance_error']:.3g} units. All sham trajectories matched. The inference concerns one fixed policy and reset law."
    )
    m = data["resources"]
    if m and m["worker"].get("cpu") is not None:
        r.text(
            f"The collection workers averaged {m['worker']['cpu']:.1f}% of CPU capacity and {m['worker']['ram']:.1f}% of system memory. The physics runs used the CPU. Machine GPU usage includes concurrent workloads."
        )
