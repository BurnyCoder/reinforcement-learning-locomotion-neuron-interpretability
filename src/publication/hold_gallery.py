"""Bind playable Ant examples to the frozen candidate, raw reset, and all-start effects."""

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read
from sustained.design import HOLD, WARM

from .holds import unit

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
