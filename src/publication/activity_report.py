"""Display exact changes missed by the sparse samples, with no change to H1."""

import numpy as np

from locomotion.runtime import COUNT, read

from .activity_sampling import SPLITS, changed, hidden, layout, root_for, source
from .field_report import NAMES


def counts(row):
    """Count each unit once per split. The same unit may recur in multiple splits."""
    seen = set()
    n = len(row["units"])
    if len(row["reference"]) != n:
        raise ValueError("Missing discovery values")
    totals = [n]
    for split in SPLITS:
        p = row["splits"][split]
        for j, (v, low, high, t, d, where, varies) in enumerate(
            zip(
                row["reference"],
                p["lo"],
                p["hi"],
                p["trips"],
                p["different"],
                p["first_change"],
                p["varying"],
                strict=True,
            )
        ):
            if not (
                0 <= t <= p["starts"]
                and t <= d <= p["frames"]
                and bool(t) == bool(d) == (where is not None) == (low != v or high != v)
                and low <= high
                and (high > low) == varies
            ):
                raise ValueError(f"Impossible observation counts in {split}, position {j}")
            if where and not (0 <= where[0] < p["starts"] and 0 <= where[1] < p["frames"]):
                raise ValueError("Witness outside the recording")
        all_ids = set(changed(p))
        sample_ids = set(changed(p, True))
        if not sample_ids <= all_ids or (split == "discovery" and sample_ids):
            raise ValueError("Sample and full recording disagree")
        seen.update(all_ids)
        if split == "test":
            totals.append(len(sample_ids))
        totals.append(len(all_ids))
    return [*totals, len(seen)]


def load_activity(base):
    """Require the same samples as the archived count, including every silent unit."""
    result = {}
    for key in NAMES:
        path = base / "activity-sampling" / (key + ".json")
        if not path.exists():
            continue
        row = read(path)
        root = root_for(base, key)
        if row["key"] != key:
            raise ValueError("Activity record mismatch")
        for split in SPLITS:
            _, meta, sample = source(root, split)
            p = row["splits"][split]
            if p["sample_digest"] != meta["sample_digest"] or p["starts"] != COUNT[split]:
                raise ValueError("Unverified sampling record")
            with np.load(sample) as a:
                x = hidden(a, row["widths"])
                if len(x) != p["sampled"] or p["frames"] < len(x) or x.shape[1] != sum(row["widths"]):
                    raise ValueError("Incompatible samples")
                if split == "discovery":
                    ids = np.flatnonzero(np.ptp(x, axis=0) == 0)
                    if layout(row["widths"], ids) != row["units"]:
                        raise ValueError("Unverified unit indices")
                    np.testing.assert_array_equal(x[0, ids], row["reference"])
                np.testing.assert_array_equal(
                    np.any(x[:, ids] != row["reference"], axis=0),
                    p["sample_changes"],
                )
        counts(row)
        result[key] = row
    return result


def finding(ant):
    """State the paired distinction in plain language."""
    n, d, _, sample, full, anywhere = counts(ant)
    return (
        f"{n} Ant neurons stayed constant in the discovery sample. "
        f"{d} changed between sampled frames on those same trips. "
        f"On new test trips we saw {sample} change in the sample and {full} in the full recordings. "
        f"Across discovery, validation and test, {anywhere} distinct neurons changed from their sampled value."
    )


def describe(r, items, assets="../docs"):
    """Preserve both denominators without pooling neurons across policies."""
    r.section("When can sampling miss a response?")
    if "ant-sb3" in items:
        r.text(finding(items["ant-sb3"]))
    r.text(
        "Start with the neurons whose sampled discovery responses were exactly constant. "
        "Count how many ever differed from that value in each recording. "
        "The test sample is a subset of the full test. The last column counts distinct units across all three full splits."
    )
    r.table(
        ["Actor", "Constant", "Discovery", "Validation", "Test sample", "Full test", "Any"],
        [[NAMES[key], *map(str, counts(row))] for key, row in items.items()],
    )
    r.text(
        "Each cell below gives sampled observations / all recorded observations. "
        "Trips ending at reset contribute their initial observation. Long trips contribute more to these counts."
    )
    r.table(
        ["Actor", "Discovery", "Validation", "Test"],
        [
            [
                NAMES[key],
                *[
                    f"{s['sampled']:,} / {s['frames']:,}"
                    for s in (row["splits"][name] for name in SPLITS)
                ],
            ]
            for key, row in items.items()
        ],
    )
    r.text(
        "This retrospective check leaves every original score and exclusion in place. "
        "A quiet sample cannot establish inactivity on other inputs. A single departure does not show that the neuron controls movement."
    )
    timed = []
    for key, row in items.items():
        for split in SPLITS:
            p = row["splits"][split]
            if "timing" not in p:
                continue
            records = p["timing"]
            if [x["index"] for x in records] != changed(p):
                raise ValueError("Missing or repeated timing records")
            for x in records:
                j = x["index"]
                if (
                    bool(x["grid"]) != p["sample_changes"][j]
                    or not 0 <= x["grid"] <= p["trips"][j]
                    or not 0 <= x["random"] <= p["trips"][j]
                    or not 0 <= x["first_gap"] <= p["different"][j]
                    or sum(v for _, v in x["hits"]) != p["different"][j]
                ):
                    raise ValueError("Inconsistent detection counts")
            timed.append(
                [
                    f"{NAMES[key]} {split}",
                    str(sum(p["different"])),
                    str(sum(x["first_gap"] for x in records)),
                    str(sum(p["trips"])),
                    str(sum(x["grid"] for x in records)),
                    f"{sum(x['random'] for x in records):.2f}",
                ]
            )
    if timed:
        r.section("When did the grid miss activity?")
        r.text(
            "The first two columns count changes from the discovery reference across all frames and neurons, "
            "then only between the first two sampled frames on each trip. The remaining columns count neuron and trip pairs. "
            "Each pair counts once if any change was detected. Rows with no departures are omitted."
        )
        r.table(["Split", "Changes", "First gap", "Full", "Grid", "Random"], timed)
        r.text(
            "Random is the expected count under uniform sampling without replacement from the interior of each saved trip, "
            "keeping both endpoints and the original budget. For M interior frames, d changes and k draws, "
            "the probability of missing every change is C(M−d, k) divided by C(M, k) unless an endpoint already shows a change. "
            "C counts subsets. The original grid necessarily misses these neurons on discovery by selection. "
            "Random timing can miss changes that the grid captured on new trips."
        )
    if (hopper := items.get("hopper")) and "timing" in hopper["splits"]["test"]:
        from .activity_plot import statement

        r.text(statement(hopper))
        caption = "Hopper on held-out trips. Each bar counts active trips at one decision. The last column counts later active frames."
        r.md.append(f"![{caption}]({assets}/hopper-activity.svg)")
        r.typ.append(f'#figure(image("../docs/hopper-activity.svg",width:100%),caption:[{caption}])')
        r.text(
            "The missed burst is a retrospective example of a sampling limitation. "
            "It does not establish a role in takeoff or any other movement."
        )
