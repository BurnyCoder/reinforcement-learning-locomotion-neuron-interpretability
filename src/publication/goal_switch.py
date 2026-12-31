"""Describe the same-state goal switch, including the effect on the entire body."""

import numpy as np

from locomotion.runtime import read

from .hold_gallery import SITE
from .ledger import machine, samples

URL = SITE + "goal-switch.html"


def cell_deltas(data, key, part="tips", foot=0):
    """Use a separate unmodified reference at each history and target."""
    y = np.asarray(data["cells"][key][part]) - data["cells"]["original"][part]
    return y if part == "torso" else y[:, :, foot]


def paired(data, key):
    """Average two histories equally. Keep east and south in their physical signs."""
    e, s = cell_deltas(data, key).mean(axis=0)
    return np.array([e, s, e - s])


def load(folder):
    """Reconcile the raw body blocks against the published comparison before reporting."""
    from foot_goal.analysis import summarize

    if not (folder / "summary.json").exists():
        return None
    data = read(folder / "summary.json")
    y = []
    for i in range(data["bodies"]):
        with np.load(folder / f"bodies/{i:03}.npz", allow_pickle=False) as trial:
            y.append(trial["motion"][..., 1])
    stats = summarize(np.asarray(y))
    np.testing.assert_allclose(data["by_body"], stats.pop("by_body"), atol=1e-14)
    if any(v != data[k] for k, v in stats.items()):
        raise ValueError("Mismatch in matched goal summary")
    data["resources"] = machine(samples(folder))
    if (folder / "film.json").exists():
        from .goal_movie import checked

        data["film"] = checked(folder.parent)
    with np.load(folder / f"bodies/{data['example']:03}.npz", allow_pickle=False) as film:
        tips = film["motion"][..., 1]
        data["example_changes"] = (tips[:, :, 2] - tips[:, :, 0]).tolist()
    return data


def finding(data):
    """Keep the difference of changes distinct from the absolute height of the foot."""
    e, s, d = paired(data, "full")
    c = data["contrasts"]["interaction"]
    torso = cell_deltas(data, "full", "torso").mean(axis=0)
    rises = cell_deltas(data, "full").mean(axis=0) - torso
    if not data["controls"] or not data["reversal"] or e <= 0 or s >= 0:
        raise ValueError("Review change in goal interaction before publication")
    if not all(cell_deltas(data, "full", foot=i).mean(axis=0)[1] < 0 for i in range(4)):
        raise ValueError("Review the four-foot comparison")
    return (
        f"The same hold raised the marked foot by {e:.3f} units for an eastern goal "
        f"and lowered it by {-s:.3f} for a southern one. The difference was {d:.3f} "
        f"(95% interval {c['ci'][0]:.3f} to {c['ci'][1]:.3f}). "
        f"After averaging the two warm-ups, {data['paired_reversal']} of {data['bodies']} bodies showed both signs. "
        f"To the south, all four feet were lower on average and the torso dropped by {-torso[1]:.3f}. "
        f"Relative to the torso the marked foot actually rose by {rises[1]:.3f} on average. "
        "The effect involves the whole gait."
    )


def movie_link(film):
    return SITE + film["movie"] + "?v=" + film["sha256"][:8]


def chapters_note(film):
    """Compare one body with itself. Use physical changes from the film receipt."""
    url = movie_link(film)
    length = film["frames"] / film["fps"]
    lines = [
        (
            f"**[Watch the {length:g}-second comparison]({url})** at half speed. Each chapter starts "
            "at the switch. East and south in the last two columns refer to the current target. "
            "A positive number means the held foot was higher on average than the original. "
            "The maximum is the highest activation in the discovery sample."
        ),
        "",
        "| Jump to | Warm-up | Neuron held at | East | South |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for chapter, part in zip(film["chapters"], film["parts"], strict=True):
        t = chapter["start"] // 1000
        e, s = (v - u for u, v in part["means"])
        warm, label = chapter["title"].split(" warm-up - ")
        # Preserve the archived chapter titles while spelling out the reference in print.
        label = {"Observed maximum": "Sample maximum", "Twice maximum": "Twice sample maximum"}[label]
        lines.append(
            f"| [{t // 60}:{t % 60:02}]({url}#t={t}) | {warm} | {label} | {e:+.3f} | {s:+.3f} |"
        )
    lower = film["parts"][2]
    if not all(v < u for u, v in lower["means"]):
        raise ValueError("Check lower-dose example")
    lines.extend(
        [
            "",
            (
                "The third chapter shows a counterexample. At the sampled maximum after an eastward "
                "warm-up, the foot drops for **both** targets. These rows describe a single body. "
                "The group estimates above use all the new bodies."
            ),
        ]
    )
    return "\n".join(lines)


def gallery_note(data):
    """Explain how to read the four-pane comparison from the foot film."""
    h = cell_deltas(data, "full")
    film = data.get("film")
    more = ("\n\n" + chapters_note(film)) if film else ""
    if note := data.get("prompt_note"):
        more += "\n\n" + note
    link = movie_link(film) if film else URL
    return (
        "**Does changing only the target matter?** We restored the same starting state and "
        "switched the goal. " + finding(data) + "\n\n"
        f"[**Play the four walks together**]({URL}) · [All controls](reports/experiments/foot-goal/experiment.md) · "
        "[Test specified before the new walks](reports/foot-goal-protocol.md)\n\n"
        f"[![Four synchronized Ant walks. Compare original and held within each target row.](docs/goal-switch-screen.png)]({link})\n\n"
        "The two rows use different targets. Compare orange with teal **within each row**. "
        "The gold ring identifies foot 1. The tiny charts trace its height above the ground. "
        "The numbers beside the robots change as you play. The means use the whole hold. "
        f"In the screenshot, body {data['example']:03} shows a small mean rise "
        f"({data['example_changes'][0][0]:+.3f}) in the top row even though the orange foot is lower at this instant. "
        f"The bottom row shows a mean change of {data['example_changes'][0][1]:+.3f}.\n\n"
        f"With the first four actions toward the east, the average changes across bodies were {h[0, 0]:+.3f} east "
        f"and {h[0, 1]:+.3f} south. [Switch the warm-up to south]({URL}?warm=south) "
        f"to see the other starting gait ({h[1, 0]:+.3f} east, {h[1, 1]:+.3f} south). "
        "Use **Sample maximum** to try a weaker hold." + more
    )


def report(r, data, details=False):
    """Turn the planned contrasts and alternatives into a table in physical units."""
    r.section("Does the goal change the effect of the same hold?")
    r.text(finding(data))
    r.text(
        "The original film used a hold at twice the sampled maximum of L1 U165. "
        "We ran the same intervention on fresh bodies, using four unedited decisions toward each "
        "direction to prepare two poses. For each pose we placed the goal nine units east or south. "
        "Each comparison subtracts its own unedited gait at the same target. "
        "We resampled whole bodies, keeping both histories and all controls together."
    )
    c = data["contrasts"]
    labels = ["East minus south", "East lift", "South drop", "Beyond peers", "Beyond directions"]
    names = ["interaction", "east", "south_drop", "over_peers", "over_random"]
    rows = []
    for title, key in zip(labels, names, strict=True):
        item = c[key]
        rows.append(
            [
                title,
                f"{item['mean']:+.3f}",
                f"{item['ci'][0]:+.3f}",
                f"{item['ci'][1]:+.3f}",
                f"{item['lower']:+.3f}",
            ]
        )
    r.table(["Foot 1 contrast", "Mean", "Low 95%", "High 95%", "Adj. low"], rows)
    r.text(
        "South drop is positive when the foot descends. The last two rows compare the difference "
        "between directions with the corresponding difference for eight peer neurons and eight random "
        "directions matched to the delivered change. All five one-sided lower bounds exceed zero "
        "after dividing the error budget among five contrasts. The middle two columns show ordinary "
        "two-sided percentile intervals. The bounds are approximate for this fixed controller."
    )
    rows = []
    for key, label in (
        ("original", "Original"),
        ("sham", "Sham"),
        ("full", "Twice maximum"),
        ("maximum", "Maximum"),
        ("peers", "Peer holds"),
        ("random", "Random"),
    ):
        v = data["cells"][key]
        e, s, d = paired(data, key)
        rows.append([label, f"{e:+.3f}", f"{s:+.3f}", f"{d:+.3f}", f"{np.mean(v['stable']):.1%}"])
    r.table(["Hold", "East", "South", "Difference", "Stable"], rows)
    r.text(
        "The second table uses the physical sign in both directions. Stability requires a healthy body "
        "with no inversion throughout the hold. All starts remain in the comparison. The lower dose is "
        "a descriptive check. The whole-body response and the greater-than-observed activation prevent "
        "a specific claim about the natural function of this neuron."
    )
    r.md.append(f"[See both targets from each pose]({URL})")
    r.typ.append(f'#link("{URL}")[Replay both goals from the same body state]')
    if film := data.get("film"):
        r.typ.append(f'#link("{movie_link(film)}")[Watch both warm-ups and both hold strengths]')
        r.md.append(chapters_note(film))
    if details:
        diagnostics(r, data)


def diagnostics(r, data):
    r.section("History, posture and delivered changes")
    rows = []
    for h, history in enumerate(("East", "South")):
        for j, goal in enumerate(("East", "South")):
            deltas = [cell_deltas(data, "full", foot=i)[h, j] for i in range(4)]
            torso = cell_deltas(data, "full", "torso")[h, j]
            rows.append([history, goal, *[f"{v:+.3f}" for v in [*deltas, torso, deltas[0] - torso]]])
    r.table(
        [
            "First goal",
            "Current goal",
            "Tip 1",
            "Tip 2",
            "Tip 3",
            "Tip 4",
            "Torso",
            "Tip 1 relative to torso",
        ],
        rows,
    )
    r.text(
        "Each value is the mean change from the original gait. The final column is a post hoc "
        "translation check. It subtracts torso height from tip height in world coordinates. "
        "Body rotation and joint changes can still contribute."
    )
    rows = []
    for key in ("sham", "full", "maximum", "peers", "random"):
        x = data["cells"][key]
        for j, g in enumerate(("East", "South")):
            rms, outside, stable, healthy = [
                np.asarray(x[k])[:, j].mean() for k in ("rms", "outside", "stable", "healthy")
            ]
            height = np.asarray(x["tips"])[:, j, 0].mean()
            original = np.asarray(data["cells"]["original"]["tips"])[:, j, 0].mean()
            rows.append(
                [
                    key,
                    g,
                    f"{original:.3f}",
                    f"{height:.3f}",
                    f"{rms:.2f}",
                    f"{outside:.1%}",
                    f"{healthy:.1%}",
                    f"{stable:.1%}",
                ]
            )
    r.table(
        ["Arm", "Goal", "Original tip", "Arm tip", "RMS change", "Outside", "Healthy", "Stable"], rows
    )
    r.text(
        "RMS change is the mean across branches of the root-mean-square edit norm within each branch. "
        "Outside counts decisions with at least one layer coordinate outside the sampled discovery range. "
        "A sham changes no command, yet naturally occurring states can exceed a sampled range. "
        "Use that row for untreated range checks. The unedited recorder does not inspect hidden activations."
    )
    r.text(
        f"Across {data['branches']:,} branches there were {data['steps']:,} decisions after the switch, "
        f"{data['warm_steps']:,} warm-up decisions and {data['hits']} early arrivals. "
        f"The largest absolute discrepancy in mean tip height against MuJoCo was {data['max_tip_error']:.3g}. "
        f"The default replay is body {data['example']:03}, closest to the median difference across targets. "
        f"The interaction was positive for {data['positive_interaction']} of {data['bodies']} bodies."
    )
    m = data.get("resources")
    if m:
        w = m["worker"]
        r.text(
            f"The CPU rollout processes used {w['cpu']:.2f}% CPU and {w['ram']:.2f}% of physical RAM on average. "
            f"Machine-wide readings averaged {m['cpu']:.2f}% CPU, {m['ram']:.2f}% RAM, {m['gpu']:.2f}% GPU "
            f"and {m['vram']:.2f}% VRAM during concurrent Hopper language inference. "
            "The GPU readings include other work. No external inference or training was used."
        )
