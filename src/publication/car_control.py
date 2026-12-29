"""Check the supplementary ARS replay independently of the policy and produce the comparison table."""

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read

from .hold_gallery import RAW, SITE
from .transfer_audit import car_motion


def sample(root):
    """Check all saved decisions and rederive every filmed delay from the actual endpoints."""
    from .ledger import machine, samples

    out = {}
    for phase in ("replay", "controls"):
        path = root / phase / "summary.json"
        if not path.exists():
            break
        data = read(path)
        keys = ("original", "held_zero") if phase == "replay" else ("random",)
        delays = []
        counts = 0
        arms = []
        if not data["complete"] or data["phase"] != phase or data["matched"] != len(data["hashes"]):
            raise ValueError("Incomplete MountainCar intervention records")
        for name, expected in sorted(data.pop("hashes").items()):
            file = path.parent / name
            if fingerprint(file) != expected:
                raise ValueError("Changed car replay")
            with np.load(file) as f:
                for j in (0, 1):
                    lens = []
                    for key in keys:
                        pre = f"{j}_{key}_"
                        s = f[pre + "state"]
                        u = f[pre + "action"]
                        goal = car_motion(s, u)
                        np.testing.assert_equal(goal[-1], f[pre + "hit"])
                        np.testing.assert_equal(len(s), len(u) + 1)
                        if np.max(abs(u)) > 1:
                            raise ValueError("Command outside range")
                        lens.append(len(u))
                        counts += len(u)
                        if key == "held_zero":
                            np.testing.assert_array_equal(
                                f[pre + "dose"], -f[pre + "h"][:, data["candidate"]["unit"]]
                            )
                        if key == "random":
                            table = f["arms"]
                            np.testing.assert_equal(table[j, 10, 0], len(u))
                    if phase == "replay":
                        delays.append((int(f["index"]), j, lens[1] - lens[0]))
                if phase == "controls":
                    arms.append(table)
        if phase == "replay":
            mid = np.median([row[-1] for row in delays])
            i, j, d = min(delays, key=lambda v: abs(v[-1] - mid))
            data.update(
                illustration=[i, j],
                exact_median=mid,
                example_delay=d,
                mean_delay=np.mean([x[-1] for x in delays]),
            )
        else:
            before = out["replay"]
            for key in (
                "illustration",
                "example_delay",
                "exact_median",
                "candidate",
                "matched",
                "missing",
            ):
                np.testing.assert_equal(data[key], before[key])
            matrix = np.stack(arms)[:, :, :, 0]
            for arm, ix in (("original", [0]), ("peer", range(2, 10)), ("random", range(10, 18))):
                delta = (matrix[:, :, 1] - matrix[:, :, ix].mean(2)).mean(1)
                np.testing.assert_allclose(data["delay"][arm]["mean"], delta.mean())
                np.testing.assert_allclose(data["delay"][arm]["median"], np.median(delta))
                np.testing.assert_allclose(data["delay"][arm]["positive"], np.mean(delta > 0))
            np.testing.assert_allclose(data["delay"]["original"]["mean"], before["mean_delay"])
        out[phase] = {**data, "verified_commands": counts}
        out[phase]["machine"] = machine([r for r in samples(root) if r["run"] == phase])
    film = root / "movie.json"
    if film.is_file():
        video = read(film)
        if video["illustration"] != out["replay"]["illustration"]:
            raise ValueError("Unassigned car film")
        for name, expected in video["sha256"].items():
            if expected != fingerprint(root.parent.parent / "docs" / name):
                raise ValueError("Changed car film")
        out["clip"] = video
    return out


def describe(r, extra):
    """Specify what was known at design time and keep control draws within start."""
    p = extra["replay"]
    unit = p["candidate"]["unit"]
    r.md.append("## Sustained MountainCar comparisons")
    r.typ.append("#pagebreak()\n= Sustained MountainCar comparisons")
    r.text(
        f"The ARS controller already showed slower arrivals when unit {unit} was kept at zero. "
        f"Replaying both directions on {p['matched']} matched starts reproduced the original and "
        "suppressed runs at all previously recorded checkpoints. Independent dynamics checks "
        f"covered {p['verified_commands']:,} commands. The mean delay was {p['mean_delay']:.2f} decisions. "
        f"The median over individual recipients was {p['exact_median']:.1f}. The large difference "
        "between these summaries indicates that the effect varied substantially."
    )
    if not (c := extra.get("controls")):
        return
    r.text(
        f"The additional exploratory study compared continuous suppression with zeroing "
        f"{len(p['candidate']['peers'])} previously matched neurons in turn and changing the layer "
        "along fixed random directions. Each random change replays the signed size of the full "
        "suppression at that decision, then stops at the end of that tape. Control draws were "
        "averaged within recipient and the two recipients within start."
    )
    rows = []
    for k, label in [
        ("held", "Held zero"),
        ("original", "Original"),
        ("peer", "Other neurons"),
        ("random", "Random directions"),
    ]:
        d = c["delay"].get(k)
        rows.append(
            [
                label,
                f"{c['steps'][k]:.2f}",
                f"{c['arrived'][k]:.1%}",
                f"{c['outside'][k]:.1%}",
                f"{d['mean']:+.2f}" if d else "—",
                f"{d['ci'][0]:+.2f}" if d else "—",
                f"{d['ci'][1]:+.2f}" if d else "—",
            ]
        )
    r.table(["Arm", "Steps", "Arrival", "Outside", "Delay", "Low", "High"], rows)
    r.text(
        "Delay subtracts each arm’s remaining decisions from those under suppression. "
        "Low and high give paired 95% limits. Outside counts steps with at least one hidden "
        "coordinate beyond its discovery range. Large delays can also reflect a timeout. "
        "These comparisons are conditional on finding paired visits."
    )
    if clip := extra.get("clip"):
        i, j = c["illustration"]
        caption = (
            f"Start {i}, recipient {j}. This example is closest to the median delay across "
            f"all recipients. The extra {c['example_delay']:.0f} decisions illustrate a single trip."
        )
        name = clip["name"]
        r.md.append(f"[![{caption}]({SITE}{name}.png)]({SITE}{name}.mp4)")
        r.typ.append(
            f'#figure(image("../docs/{name}.png",width:92%),caption:[{caption} #link("{SITE}{name}.mp4")[Film]])'
        )
        r.md.append(f"[All paired recordings]({RAW}results/car-hold/controls/summary.json)")


def progress(data):
    """Sampled machine data and isolated CPU worker costs are distinct."""
    out = []
    for phase in ("replay", "controls"):
        if not (row := data.get(phase)):
            continue
        m = row["machine"]
        if m and m["worker"]["cpu"] is not None:
            out.append(
                f"{phase.capitalize()} worker CPU {m['worker']['cpu']:.1f}% and RAM "
                f"{m['worker']['ram']:.1f}%. Machine CPU {m['cpu']:.1f}%, RAM {m['ram']:.1f}%, "
                f"GPU {m['gpu']:.1f}% and VRAM {m['vram']:.1f}%."
            )
    return " ".join(out)
