"""Bind playable Ant examples to the frozen candidate, raw reset, and all-start effects."""

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read
from sustained.design import HOLD, WARM

from .holds import heading, unit

REPO = "reinforcement-learning-locomotion-neuron-interpretability"
SITE = f"https://burnycoder.github.io/{REPO}/"
RAW = f"https://github.com/BurnyCoder/{REPO}/blob/main/"


def validate(root, data):
    """Refuse to mix media from a different sample or incomplete video export."""
    films = read(root / "movies.json")
    test = root / "replicate"
    if films["source"] != fingerprint(test / "summary.json"):
        raise ValueError("Unverified replication for films")
    docs = root.parent.parent / "docs"
    clips = films["clips"]
    for clip, row in zip(clips, data["replicate"]["outcomes"], strict=True):
        c = row["candidate"]
        name = "ant-" + c["name"]
        p = test / f"{row['illustration']:03d}.npz"
        if (
            clip["index"] != c["index"]
            or clip["name"] != name
            or clip["start"] != row["illustration"]
            or clip["path"] != "results/ant-hold/replicate/" + p.name
            or fingerprint(p) != clip["digest"]
            or clip["still"] != WARM + HOLD
            or clip["frames"] != 2 * clip["poses"]
            or clip["poses"] != 1 + max(clip["decisions"])
        ):
            raise ValueError("Movie and replication selection disagree")
        for ext in (".mp4", ".png", ".gif"):
            if fingerprint(docs / (name + ext)) != clip["sha256"][name + ext]:
                raise ValueError("Film digest mismatch")
    return clips


def distribution(root, data):
    """Show every paired change by actual goal bearing. No outcome-based exclusions."""
    result = {}
    for phase in ("replicate", "bearings"):
        rows = data[phase]["outcomes"]
        sample = []
        stable = []
        for i in range(data[phase]["n"]):
            with np.load(root / phase / f"{i:03d}.npz") as f:
                names = f["names"].tolist()
                pose = f["pose"]
                stable.append(bool(f["stable"][0]))
                a = float(np.degrees(np.arctan2(*f["axis"][::-1])))
                sample.append(
                    [
                        a,
                        *[
                            r["candidate"]["sign"] * (pose[names.index(f"{j}_full"), j] - pose[0, j])
                            for j, r in enumerate(rows)
                        ],
                    ]
                )
        for j, r in enumerate(rows):
            x = np.array(sample)[:, j + 1]
            ix = int(np.argmax(abs(x)))
            r["diagnostic"] = {
                "stable_n": sum(stable),
                "stable_mean": float(x[stable].mean()),
                "extreme": ix,
                "extreme_effect": float(x[ix]),
                "omit_one": float(np.delete(x, ix).mean()),
            }
            np.testing.assert_allclose(x.mean(), r["arms"]["full"]["effect"]["mean"], atol=1e-10)
            if phase == "replicate":
                np.testing.assert_allclose(
                    x[r["illustration"]], data["movies"][j]["effect"], atol=1e-10
                )
        result[phase] = np.round(sample, 6).tolist()
    return result


def estimate(contrast, j):
    """Direction fixed by the screen, with a different physical unit for torso rotation."""
    label = "°" if j == 1 else " units"
    m, lo, hi = contrast["mean"], *contrast["ci"]
    return f"{m:+.2f}{label} [{lo:+.2f}, {hi:+.2f}]"


def showcase(data):
    """Loop previews in GitHub and link the full-resolution MP4 and raw start explicitly."""
    rep = data["replicate"]
    circ = data["bearings"]
    clips = data["movies"]
    seconds = clips[0]["bare_seconds_per_pose"] * HOLD
    lines = [
        "## Watch a single neuron change the walk",
        (
            f"Each replay starts with identical bodies and goals. **Teal** follows the original policy. "
            f"**Purple** gets a random change of the same size in the same layer. **Orange** holds one "
            f"neuron at its largest value seen in discovery for {seconds:g} simulated seconds. "
            "The gold arrow tracks the torso. The map shows where the Ant actually traveled. "
            f"[Choose a clip and inspect each start]({SITE}#films)."
        ),
        (
            f"Each row compares the edited Ant with its unedited twin at release. The first column of estimates "
            f"covers {rep['n']} fresh starts near the positive x axis. The second uses {circ['n']} new starts "
            "with goals around the full circle. Brackets show paired 95% intervals. The last column gives the "
            f"fraction reaching the goal within the limited recovery window in the first test, compared with "
            f"{rep['outcomes'][0]['arms']['original']['arrival']:.1%} for the original."
        ),
    ]
    table = [
        "| Neuron and outcome | Narrow sector | Full circle | Arrival with edit |",
        "| --- | ---: | ---: | ---: |",
    ]
    for j, (r, b) in enumerate(zip(rep["outcomes"], circ["outcomes"], strict=True)):
        c = r["candidate"]
        table.append(
            f"| {unit(c)} · {heading(c)} | {estimate(r['contrasts']['original'], j)} | "
            f"{estimate(b['arms']['full']['effect'], j)} | {r['arms']['full']['arrival']:.1%} |"
        )
    lines.extend(
        [
            "\n".join(table),
            (
                "**Only slowing remained clear on average across the full circle.** The sideways and turning "
                "effects depend on the tested setting. These edits also change other movements. "
                "Each film follows the start closest to the median effect, even when other starts failed. "
                "Select any animation for the full-resolution video."
            ),
        ]
    )
    details = [
        (
            "A rightward shift relative to the original goal direction appears downward on this map. "
            "Watch the orange path drop below the original."
        ),
        "Compare the gold arrows at release. The body turns even as it makes less progress.",
        "The edited Ant stays near its starting point through the hold. After release it catches up and reaches the goal in this example.",
    ]
    for j, (r, clip) in enumerate(zip(rep["outcomes"], clips, strict=True)):
        c = r["candidate"]
        title = f"{unit(c)} · {heading(c)}"
        video = f"{SITE}{clip['name']}.mp4"
        lines.extend(
            [
                f"### {title}",
                f"{details[j]} [MP4]({video}) · [Start {clip['start']:03d}]({clip['path']})",
                f"[![{title}. Synchronized replay of the original, random control and single-neuron hold.](docs/{clip['name']}.gif)]({video})",
            ]
        )
    lines.append(
        "[How to reproduce the videos](docs/ant-holds.md#replay-the-films) · "
        "[All controls and uncertainty](reports/experiments/ant-hold/experiment.md) · "
        "[What the interventions establish](reports/reviews/18-ant-holds.md)"
    )
    return "\n\n".join(lines)


def illustrated(r, clip, row):
    """Use a lossless still for print and keep the link to the moving version."""
    c = row["candidate"]
    name = clip["name"]
    link = SITE + name + ".mp4"
    raw = RAW + clip["path"]
    caption = (
        f"{unit(c)} at release on start {clip['start']:03d}. Left to right, intact actor, first "
        "matched random direction, and sustained edit. The lower panel separates one "
        "trajectory from the replication mean. The arrow shows the torso axis."
    )
    r.md.append(
        f"[![{caption}]({SITE}{name}.png)]({link})\n\n[Watch the film]({link}) · [Recorded poses]({raw})"
    )
    r.typ.append(
        f'#figure(image("../docs/{name}.png", width: 100%), caption: [{caption} '
        f'#link("{link}")[Film] · #link("{raw}")[Recorded poses]])'
    )
