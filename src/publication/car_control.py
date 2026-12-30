"""Check the supplementary ARS replay independently of the policy and produce the comparison table."""

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read

from .hold_gallery import RAW, SITE
from .transfer_audit import car_motion

COMPARISONS = (("original", [0]), ("peer", range(2, 10)), ("random", range(10, 18)))


def paired_delays(indices, times):
    """Keep the original reset index. The two recipients share a single sampling unit."""
    shifts = [(times[:, :, 1] - times[:, :, ix].mean(2)).mean(1) for _, ix in COMPARISONS]
    return [[int(i), *row] for i, *row in zip(indices, *shifts, strict=True)]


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
        indices = []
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
                    indices.append(int(f["index"]))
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
            table = np.stack(arms)
            data["points"] = paired_delays(indices, table[:, :, :, 0])
            # A second calculation with reset counts checks the sampled intervals too.
            n = len(arms)
            chosen = np.random.default_rng([20261229, 952]).integers(n, size=(10000, n))
            counts_by_start = np.stack([np.bincount(draw, minlength=n) for draw in chosen])
            for col, (arm, ix) in enumerate(COMPARISONS, 1):
                delta = np.asarray(data["points"])[:, col]
                np.testing.assert_allclose(data["delay"][arm]["mean"], delta.mean())
                np.testing.assert_allclose(data["delay"][arm]["median"], np.median(delta))
                np.testing.assert_allclose(data["delay"][arm]["positive"], np.mean(delta > 0))
                np.testing.assert_allclose(
                    data["delay"][arm]["ci"], np.percentile(counts_by_start @ delta / n, [2.5, 97.5])
                )
            for arm, ix in (*COMPARISONS, ("held", [1])):
                for k, label in enumerate(("steps", "arrived", "outside")):
                    np.testing.assert_allclose(data[label][arm], table[:, :, ix, k].mean())
            np.testing.assert_allclose(data["delay"]["original"]["mean"], before["mean_delay"])
        out[phase] = {**data, "verified_commands": counts}
        out[phase]["machine"] = machine([r for r in samples(root) if r["run"] == phase])
    film = root / "movie.json"
    if film.is_file():
        video = read(film)
        if video["illustration"] != out["replay"]["illustration"]:
            raise ValueError("Unassigned car film")
        i, j = video["illustration"]
        row = table[indices.index(i), j]
        np.testing.assert_array_equal(video["decisions"], row[[0, 10, 1], 0])
        np.testing.assert_array_equal(row[[0, 10, 1], 1], 1)
        np.testing.assert_equal(video["still"], video["decisions"][0])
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
        "After averaging the two visits for each start, the respective median delays and fractions "
        "of starts with positive delay were "
        + ", ".join(
            f"{c['delay'][key]['median']:+.2f} and {c['delay'][key]['positive']:.1%} against {s}"
            for key, s in (
                ("original", "the original"),
                ("peer", "other units"),
                ("random", "random directions"),
            )
        )
        + "."
    )
    r.text(
        "Delay subtracts each arm’s remaining decisions from those under suppression. "
        "Low and high give paired 95% limits. Outside counts steps with at least one hidden "
        "coordinate beyond its discovery range. All arms reached the flag. "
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
        r.md.append(
            f"[Paired outcomes and trajectory hashes]({RAW}results/car-hold/controls/summary.json)"
        )


def showcase(data):
    """Keep the selected example and both exploratory controls together in the README."""
    c, v = data["controls"], data["clip"]
    a, b, d = v["decisions"]
    n = c["candidate"]["unit"]
    original = c["delay"]["original"]
    lo, hi = original["ci"]
    return (
        "### A car that needs longer to climb the hill\n\n"
        f"Holding MountainCar ARS neuron **{n}** at zero changed how the car built momentum. "
        f"From the same saved state the original took **{a}** decisions to reach the flag, the first random "
        f"direction took **{b}**, and the edited car took **{d}**. The {d - a}-decision delay is "
        "closest to the median across individual visits.\n\n"
        "Watch the cars roll left before they climb toward the flag on the right. "
        "The push bar shows the motor command. The velocity tells you which way the car is actually moving. "
        "The graph below tracks position along the road, so its lowest point is the farthest left the car goes. "
        "Orange reverses direction later. Teal and purple are already near the flag when orange is still low on the hill. "
        "Each car freezes at its first arrival.\n\n"
        f"[![Three cars start together. With unit {n} suppressed the orange car reaches the flag later.]"
        f"(docs/{v['name']}.gif)]({SITE}{v['name']}.mp4)\n\n"
        f"Across {c['matched']} matched starts, the average delay was **{original['mean']:.1f} "
        f"decisions** (paired 95% interval {lo:.1f} to {hi:.1f}). After averaging both visits, "
        f"{original['positive']:.1%} of starts showed a delay. Suppression took {c['delay']['peer']['mean']:.1f} "
        f"decisions longer than zeroing other units and {c['delay']['random']['mean']:.1f} longer than "
        "changes of the same size in random directions. All arms reached the flag. These additional "
        "controls were designed after seeing the original delay.\n\n"
        f"[MP4]({SITE}{v['name']}.mp4) · [Explore every matched start]({SITE}#car-movie) · "
        f"[Qwen’s examples for the held neuron]({SITE}?example=car-ars.{n}#rule-fields) · "
        "[Control comparisons](reports/experiments/car-hold/experiment.md) · "
        "[Reproduce the film](docs/transfer.md#sustained-mountaincar-comparison)"
    )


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
