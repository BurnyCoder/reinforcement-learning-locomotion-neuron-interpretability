"""Report variable selection separately from Gemma's interpretation of the text."""

import numpy as np

from locomotion.language import intervals
from locomotion.runtime import read

from .blind import summary_hash

NAMES = {
    "ant-sb3": "Ant",
    "car-ars": "Car ARS",
    "car-ppo": "Car PPO",
    "pointmass": "PointMass",
    "swimmer": "Swimmer",
    "hopper": "Hopper",
    "walker": "Walker",
}


def explorer(results, plan, row):
    """Keep the text and all target indices aligned, including empty and rotated records."""
    from supplement.field_inventory import rule_text
    from supplement.rule_fields import extract

    key = plan["key"]
    source = (results if key == "ant-sb3" else results / "transfer") / key / "language"
    if summary_hash(source / "frozen.json") != plan["writer"]:
        raise ValueError("Mismatched writer for field explorer")
    entries = read(source / "frozen.json")["entries"]
    if [r["target"] for r in entries] != list(range(2 * sum(plan["widths"]))):
        raise ValueError("Invalid target order in field explorer")
    rules = [rule_text(source, entry) for entry in entries]
    if [extract(plan["names"], rule) for rule in rules] != plan["selected"]:
        raise ValueError("Displayed rule no longer selects the frozen observation names")
    return {
        "label": NAMES[key],
        "names": plan["names"],
        "widths": plan["widths"],
        "rules": rules,
        "fields": [
            [[i, signs[i]] for i in selected]
            for signs, selected in zip(plan["signs"], plan["selected"], strict=True)
        ],
        "scores": row["per_target"],
    }


def load_fields(folder):
    """Reject mixed source plans, misordered scores and stale confidence intervals."""
    studies = []
    for key in NAMES:
        directory = folder / key
        if not (directory / "summary.json").exists():
            continue
        row = read(directory / "summary.json")
        file = directory / "freeze.json"
        plan = read(file)
        if row["freeze"] != summary_hash(file) or plan["key"] != key or row["key"] != key:
            raise ValueError("Field comparison does not match the saved plan")
        if plan["retrospective"] != row["retrospective"]:
            raise ValueError("Changed analysis timing")
        effects = np.asarray(row["paired_gains"])
        if effects.shape != (2, 32) or np.unique(row["pairs"]).size != 64:
            raise ValueError("Incomplete pairing")
        stats = row["estimates"]
        for name, estimate in intervals(*effects).items():
            for kind, value in estimate.items():
                np.testing.assert_allclose(stats[name][kind], value, rtol=0, atol=1e-12)
        n = sum(plan["widths"])
        counts = [bool(x) for x in plan["selected"]]
        for i, basis in enumerate(("native", "rotated")):
            s = stats[basis]
            block = slice(i * n, (i + 1) * n)
            if s["targets"] != n or s["named"] != sum(counts[block]) or s["neutral"] != 0.5:
                raise ValueError("Invalid field coverage")
            for name, col in (
                ("accuracy", "assigned"),
                ("shuffled", "shuffled"),
                ("uniform", "uniform"),
            ):
                vals = np.asarray(row["per_target"][col])
                if vals.shape != (2 * n,) or not np.all((vals >= -1e-12) & (vals <= 1 + 1e-12)):
                    raise ValueError("Invalid field scores")
                np.testing.assert_allclose(s[name], vals[block].mean(), atol=1e-12, rtol=0)
            np.testing.assert_allclose(s["gain"], s["accuracy"] - s["shuffled"], atol=1e-12, rtol=0)
        record = {k: row[k] for k in ("key", "retrospective", "estimates")}
        studies.append({**record, **explorer(folder.parent, plan, row)})
    return studies


def pp(value):
    """Use a signed, common percentage point scale for all three contrasts."""
    return f"{100 * value:+.2f}".replace("-", "−")


def interval(record):
    lo, hi = record["ci95"]
    return f"{pp(record['gain'])} ({pp(lo)} to {pp(hi)})"


def finding(studies):
    """Only Swimmer has a prospectively designated contrast here."""
    for study in studies:
        if study["key"] == "swimmer":
            native = study["estimates"]["native"]
            lo, hi = native["ci95"]
            if lo > 0:
                outcome = "This supports the prediction that the specific names help."
            elif native["gain"] <= 0:
                outcome = "The point estimate goes against the prediction."
                if hi >= 0:
                    outcome += " The interval includes zero."
            else:
                outcome = "The interval includes zero, leaving the prediction unresolved."
            return (
                f"On Swimmer, prediction accuracy was {native['accuracy']:.2%} with the observations named for each neuron "
                f"and {native['shuffled']:.2%} with shuffled lists. The difference was {pp(native['gain'])} percentage points "
                f"(95% interval {pp(lo)} to {pp(hi)}). {outcome}"
            )
    return "The designated Swimmer comparison is pending."


def describe(r, studies):
    """Show the baselines and coverage in both the manuscript and experiment report."""
    r.section("Did Qwen name useful observations?")
    r.text(
        "We kept only literal observation names in each rule. For example, a rule mentioning velocity "
        "gives the predictor that field. Discovery data supply the sign of its association with the response. "
        "The predictor then ranks two new observations. We average over named fields. Missing names, zero signs "
        "and ties receive half credit. This tests variable selection. It cannot establish that the written sign "
        "is correct or that Gemma understands the rule."
    )
    r.text(
        "Named counts targets with a literal field. Assigned is the mean accuracy using each target’s own list. "
        "Shuffled is the exact expectation after reassigning lists within a layer and basis. Uniform uses all fields equally. "
        "Only varying responses were mixed. Discovery-constant targets remain in both denominators "
        "as unrotated placeholders. Half credit corresponds to 50%. Gains are in percentage points "
        "with paired 95% bootstrap intervals."
    )
    rows = []
    for study in studies:
        for basis in ("native", "rotated"):
            s = study["estimates"][basis]
            rows.append(
                [
                    NAMES[study["key"]] + " " + basis,
                    f"{s['named']}/{s['targets']}",
                    f"{s['accuracy']:.2%}",
                    f"{s['shuffled']:.2%}",
                    f"{s['uniform']:.2%}",
                    interval(s),
                ]
            )
    r.table(["Basis", "Named", "Assigned", "Shuffled", "Uniform", "Gain (pp)"], rows)
    r.text(finding(studies))
    r.text(
        "Native minus rotated gains in percentage points follow. "
        + ". ".join(NAMES[s["key"]] + " " + interval(s["estimates"]["difference"]) for s in studies)
        + "."
    )
    earlier = [NAMES[s["key"]] for s in studies if s["retrospective"]]
    if earlier:
        r.text(
            "Retrospective checks cover "
            + ", ".join(earlier)
            + ". Only the Swimmer native comparison has a designated decision. "
            "The other estimates are descriptive. All calibration failures still apply."
        )
    url = "https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/reports/field-protocol.md"
    r.md.append(f"[Field comparison protocol and limitations]({url})")
    r.typ.append(f'#link("{url}")[Field comparison protocol and limitations]')
