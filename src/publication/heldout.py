"""Reconcile the locked summaries with raw study records, offline and without refitting.

There is deliberately no best-unit search here. Only the original discovery
screen names confirmatory candidates. See reports/preregistration.md.
"""

import numpy as np

from locomotion.runtime import read

from . import ablation
from .primary_audit import trip_energy, verify_archive


def criterion(ci):
    """Apply the registered primary test and the distinct practical margin."""
    lo, hi = ci
    return ("supported" if lo > 0 else "contradicted" if hi <= 0 else "inconclusive", lo > 0.02)


def tree_response(tree, observations):
    """Independent vectorized traversal of the archived depth-three tree.

    sklearn converts inputs to float32 but stores double split thresholds.
    https://scikit-learn.org/stable/modules/tree.html#tree-algorithms
    """
    x = observations.astype(np.float32, copy=False)
    feature, left, right, threshold = (
        np.asarray(tree[k]) for k in ("feature", "left", "right", "threshold")
    )
    node = np.zeros(len(x), dtype=int)
    for _ in range(3):
        rows = np.flatnonzero(left[node] >= 0)
        if not len(rows):
            break
        k = node[rows]
        node[rows] = np.where(x[rows, feature[k]] <= threshold[k], left[k], right[k])
    if (left[node] >= 0).any():
        raise ValueError("A primary rule exceeds the declared depth")
    return np.asarray(tree["value"])[node]


def per_neuron(truth, predicted, starts):
    """Each trip contributes equal weight. The layer pools errors before division."""
    _, ix, counts = np.unique(starts, return_inverse=True, return_counts=True)
    weight = (1 / counts[ix])[:, None]
    baseline = np.sum(weight * np.square(truth), axis=0)
    error = np.sum(weight * np.square(truth - predicted), axis=0)
    scores = [float(1 - e / d) if d > 0 else None for e, d in zip(error, baseline, strict=True)]
    return scores, float(1 - error.sum() / baseline.sum()) if baseline.sum() > 0 else None


def attach_rules(root, inventory, primary):
    """Check all native layer estimates against the signed rule files."""
    from .influence import influence, unit_concentration

    with np.load(root / "test/sample.npz", allow_pickle=False) as sample:
        x, h, start = (sample[k] for k in ("obs", "h", "start"))
    energy, errors, concentration = [], [], []
    for layer, scores in enumerate(primary["layer_scores"]):
        model = read(root / f"rules/layer-{layer}.json")
        mean, sd = np.array(model["mean"]), np.array(model["std"])
        cols = np.flatnonzero(sd > 0)
        predictions = np.column_stack([tree_response(model["rules"][i], x) for i in cols])
        truth = (h[:, layer, cols] - mean[cols]) / sd[cols]
        energy.append(trip_energy(truth, start))
        errors.append(trip_energy(truth - predictions, start))
        unit_scores, pooled = per_neuron(truth, predictions, start)
        concentration.append(unit_concentration(truth, start, cols, unit_scores))
        np.testing.assert_allclose(pooled, scores[0], atol=1e-10, rtol=1e-10)
        for unit, value in zip(cols, unit_scores, strict=True):
            inventory[layer * len(sd) + unit]["test_skill"] = value
        for unit in np.flatnonzero(sd == 0):
            inventory[layer * len(sd) + unit]["test_variable"] = bool(np.ptp(h[:, layer, unit]) > 0)
    primary["reproduction"] = verify_archive(root, primary, np.stack(energy), np.stack(errors))
    with np.load(root / "rules/comparison.npz", allow_pickle=False) as archive:
        primary["influence"] = influence(archive["base"], archive["loss"])
        primary["influence"]["units"] = concentration


def paired_means(data, units):
    """Separate means for swap and random arms, weighting the two directions equally."""
    rows = []
    for arm in ("swap", "random"):
        select = data["arm"] == arm
        ids = data["layer"][select] * 256 + data["unit"][select]
        counts = np.bincount(ids, minlength=units)
        if len(counts) != units or (counts == 0).any() or (arm == "swap" and (counts != 1).any()):
            raise ValueError("Missing or repeated steering arm")
        paired = data["d5"][:, select]
        if paired.shape != (2, len(ids)) or not np.isfinite(paired).all():
            raise ValueError("Bad steering pair")
        rows.append(np.bincount(ids, weights=paired.mean(axis=0)) / counts)
    return np.stack(rows)


def attach_steering(folder, inventory, result):
    """Check each frozen candidate against its own raw swaps and control draws."""
    from .steering_audit import verify

    measures = []
    long = [[] for _ in result["candidates"]]
    for index in range(result["starts"]):
        with np.load(folder / f"start_{index:03d}.npz", allow_pickle=False) as data:
            if int(data["index"]) != index or str(data["signature"]) != result["signature"]:
                raise ValueError("Mismatched steering archive")
            measures.append(paired_means(data, len(inventory)))
            arrays = {key: data[key] for key in ablation.FIELDS}
            for candidate, rows in zip(result["candidates"], long, strict=True):
                rows.append(ablation.summarize_start(arrays, candidate))
    result["audit"] = verify(folder.parents[1], result, measures)
    swaps, random = np.mean(measures, axis=0)
    for i, unit in enumerate(inventory):
        unit.update(test_swap=float(swaps[i]), control=float(random[i]))
    for candidate, rows in zip(result["candidates"], long, strict=True):
        candidate["extended"] = ablation.aggregate(rows, candidate)
        i = 256 * candidate["layer"] + candidate["unit"]
        comp = candidate["contrasts"]
        peers = [256 * candidate["layer"] + p for p in candidate["peers"]]
        for name, effect in (
            ("d5", swaps[i]),
            ("over_random", swaps[i] - random[i]),
            ("over_peers", swaps[i] - swaps[peers].mean()),
        ):
            np.testing.assert_allclose(effect, comp[name]["mean"], rtol=0, atol=1e-12)
        inventory[i]["candidate"] = candidate["supported"]


def attach(root, data):
    """Keep the original discovery values visible alongside any held-out evidence."""
    from .activity_report import load_activity
    from .evidence_notes import attach_checks
    from .field_report import load_fields
    from .goal_switch import load as load_goal
    from .hopper_report import load as load_hopper

    if h := load_hopper(root.parent / "hopper-hold"):
        data["hopper_hold"] = h

    if switch := load_goal(root.parent / "foot-goal"):
        data["goal_switch"] = switch

    if samples := load_activity(root.parent):
        data["activity_sampling"] = samples
    if fields := load_fields(root.parent / "rule-fields"):
        data["field_checks"] = fields
    if data.get("ledger", {}).get("transfer"):
        from .transfer import attach as attach_transfer

        attach_transfer(root, data)
    attach_checks(root.parent, data)
    if data.get("test", {}).get("complete"):
        from .competence import verify

        data["test"]["audit"] = verify(root / "test/trips", data["test"])
    items = data.get("inventory", [])
    if not items:
        return
    if data.get("rules"):
        attach_rules(root, items, data["rules"])
    h3 = data.get("steering", {})
    if h3.get("phase") == "test" and h3.get("complete"):
        from .steering_display import first_start

        attach_steering(root / "steering/test", items, h3)
        h3["paired_paths"] = first_start(root / "steering/test", h3)
    language = data.get("language", {})
    if language.get("complete"):
        audit_path = root / "audit/blind.json"
        if audit_path.is_file():
            from .blind import summary_hash

            audit = read(audit_path)
            if not audit["verified"] or audit["summary_sha256"] != summary_hash(
                root / "language/summary.json"
            ):
                raise ValueError("The published panel differs from the verified reader output")
            language["audit"] = audit
        records = read(root / "language/units.json")["units"]
        if [row["target"] for row in records] != list(range(2 * len(items))):
            raise ValueError("Incomplete or reordered language scores")
        for i, unit in enumerate(items):
            unit["language"] = records[i]
        if language.get("audit", {}).get("verified"):
            from .reader_display import display

            language["panel"] = display(root, records, items)
        for label, half in zip(
            ("native", "rotated"), (records[: len(items)], records[len(items) :]), strict=True
        ):
            for metric in ("accuracy", "shuffled_accuracy"):
                np.testing.assert_allclose(
                    np.mean([r[metric] for r in half]), language[label][metric], atol=1e-12, rtol=0
                )
    if "secondary" in data:
        from .alternatives import verify as verify_secondary

        data["secondary"]["audit"] = verify_secondary(root, data["secondary"])
        for i in range(len(items) // 256):
            models = read(root / f"secondary/layer-{i}.json")["units"]
            if [r["unit"] for r in models] != list(range(256)):
                raise ValueError("Misaligned symbolic rules")
            for model in models:
                items[i * 256 + model["unit"]]["formula"] = model["formula"]
                items[i * 256 + model["unit"]]["nodes"] = model["nodes"]


class Results:
    """Format the same numeric cells for the report and the paper."""

    def __init__(self):
        self.md = []
        self.typ = []

    def section(self, name):
        self.md.append("## " + name)
        self.typ.append("== " + name)

    def text(self, paragraph):
        self.md.append(paragraph)
        self.typ.append(paragraph)

    def table(self, headers, rows):
        """Only fixed labels and numeric results are interpolated into markup."""
        self.md.append(
            "\n".join(
                "| " + " | ".join(row) + " |"
                for row in [headers, ["---"] + ["---:"] * (len(headers) - 1), *rows]
            )
        )
        # A long unbreakable block can overprint the footer. Repeat its header on continuation.
        # https://typst.app/docs/reference/model/table/#definitions-header
        widths = ["1.7fr"] + ["1fr"] * (len(headers) - 1)
        if headers == ["ID", "Panel", "Larger", "Ties", "Correct", "95% interval", "Tree"]:
            widths = ["0.6fr", "1fr", "1fr", "0.7fr", "1fr", "2fr", "1fr"]
        cols = ", ".join(widths)
        long_table = len(rows) > 20
        header = ", ".join(f"[{v}]" for v in headers)
        if long_table:
            header = f"table.header({header})"
        body = ", ".join(f"[{v}]" for row in rows for v in row)
        cells = ", ".join(filter(None, (header, body)))
        self.typ.append(
            f"#block(breakable: {str(long_table).lower()})[\n#set text(size: 8.5pt)\n"
            f'#table(columns: ({cols}), stroke: 0.4pt + rgb("#95aeb1"), '
            f'fill: (_, y) => if y == 0 {{rgb("#e7f3f1")}}, {cells})\n]'
        )


def _competence(r, t):
    r.section("Locked goal-reaching check")
    rows = []
    for arm, name in (
        ("actor", "Original"),
        ("zero", "Zero"),
        ("random", "Random"),
        ("shuffled", "Wrong goal"),
    ):
        m = t["metrics"][arm]
        rows.append(
            [
                name,
                f"{t['success'][arm]:.1%}",
                f"{m['steps']:.1f}",
                f"{m['progress']:.3f}",
                f"{m['unhealthy']:.1%}",
                f"{m['return']:.1f}",
            ]
        )
    r.table(["Condition", "Arrival", "Steps", "Progress", "Unhealthy", "Return"], rows)
    lo, hi = t["ci"]
    verdict = "passed" if t["competent"] else "failed"
    r.text(
        f"Across {t['starts']} starts the original policy gained {100 * t['gain']:+.1f} percentage points "
        f"over the wrong goal (paired 95% interval {100 * lo:+.1f} to {100 * hi:+.1f}). The competence "
        f"check {verdict}. {t['time_zero']} starts already met the arrival criterion. Steps include "
        "capped misses. Unhealthy means at least one unhealthy step. Goals are reused across conditions, "
        "so the paired interval is approximate. The fixed bonus accrues on every step, "
        "including unhealthy ones. A longer trip can therefore earn more reward despite missing the goal."
    )
    if audit := t.get("audit"):
        pairs = audit["pairs"]
        note = (
            f"Both policies arrived on {pairs['both']} starts. Only the correctly instructed actor "
            f"arrived on {pairs['actor_only']}, only the shuffled actor on {pairs['shuffled_only']}, "
            f"and neither on {pairs['neither']}. Curves retain misses in the denominator."
        )
        r.md.extend(["![Fraction arriving by each decision](../docs/first-hits.svg)", note])
        r.typ.append(f'#figure(image("../docs/first-hits.svg", width: 100%), caption: [{note}])')


def _primary(r, primary):
    r.section("H1 · Individual neurons versus rotations")
    lo, hi = primary["ci"]
    verdict, practical = criterion((lo, hi))
    r.text(
        f"Mean native skill {primary['native']:.5f}, mean rotated skill {primary['rotated']:.5f}. "
        f"The difference was {primary['delta']:+.5f} (95% interval {lo:+.5f} to {hi:+.5f}). "
        f"The registered advantage was {verdict}. The lower limit "
        f"{'exceeded' if practical else 'did not exceed'} the 0.02 practical margin. "
        f"Rotation-bank standard deviation was {primary['rotation_sd']:.5f}."
    )
    rows = []
    for i, row in enumerate(primary["layer_scores"]):
        mixed = np.mean(row[1:])
        rows.append(
            [
                str(i),
                str(primary["active_per_layer"][i]),
                f"{row[0]:.5f}",
                f"{mixed:.5f}",
                f"{row[0] - mixed:+.5f}",
                str(primary["newly_variable"][i]),
            ]
        )
    r.table(["Layer", "Varying", "Native", "Rotated", "Gap", "Newly varying"], rows)
    r.text(
        f"Each layer received equal weight. The interval resamples {primary['starts']} starts and "
        f"{primary['rotations']} rotation banks. Newly varying counts refer to previously constant "
        "units outside the primary score. The result is conditional on this checkpoint and tree family."
    )
    if check := primary.get("reproduction"):
        r.text(
            "The offline check reproduced each native error from the archived trees and verified "
            "every rotation error file against the comparison matrix. Pooling within-start "
            "differences before division gave the same primary estimate and interval. Layer "
            "intervals below are pointwise descriptions with no separate hypothesis tests."
        )
        r.table(
            ["Layer", "Gap", "Low 95%", "High 95%"],
            [[str(i), *[f"{v:+.5f}" for v in row]] for i, row in enumerate(check["layers"])],
        )
        note = (
            "The primary contrast is the equal-layer mean. Points to the right of zero favor "
            "individual neurons. The dashed line marks the prespecified practical margin for the "
            "overall estimate. Whiskers show paired bootstrap intervals."
        )
        r.md.extend(["![Prediction skill gaps](../docs/rule-effects.svg)", note])
        r.typ.append(f'#figure(image("../docs/rule-effects.svg", width: 100%), caption: [{note}])')
    if extra := primary.get("influence"):
        low, high = extra["range"]
        r.text(
            f"An exploratory check after seeing the layer results omitted one held-out start at a time. "
            f"The overall difference ranged from {low:+.5f} to {high:+.5f}. These are deletion ranges. "
            "The original estimate retains every start. The next table reports the largest shares of each "
            "layer's baseline squared error from one start and one coordinate, respectively. Worse counts "
            "native rules with negative test skill among units with a defined score."
        )
        r.table(
            ["Layer", "Trip share", "Unit share", "Unit ID", "Median skill", "Worse"],
            [
                [
                    str(i),
                    f"{extra['energy_fraction'][i]:.1%}",
                    f"{row['fraction']:.1%}",
                    str(row["top"]),
                    f"{row['median_skill']:.4f}",
                    f"{row['below_mean']}/{row['eligible']}",
                ]
                for i, row in enumerate(extra["units"])
            ],
        )
        total = sum(row["eligible"] for row in extra["units"])
        negative = sum(row["below_mean"] for row in extra["units"])
        largest = extra["largest_start"]
        label = (
            f"Zero-based start {largest[0]} accounted for the largest share in every layer."
            if len(set(largest)) == 1
            else f"The largest shares came from starts {', '.join(map(str, largest))} in layer order."
        )
        r.text(
            f"{label} "
            f"Of {total} native units with a defined score, {negative} were worse than predicting "
            "their discovery means. Equal weighting of trips does not constrain the size of a "
            "standardized response within each trip."
        )


def _text(r, h2):
    r.section("H2 · Blind description test")
    if not h2["calibration"]["passed"]:
        r.text(
            "Calibration failed. All language comparisons remain inconclusive, including positive estimates."
        )

    def fmt(x):
        return "—" if x is None else f"{x:.3%}"

    rows = []
    for name, label in (("native", "Neurons"), ("rotated", "Rotation panel")):
        group = h2[name]
        rows.append(
            [
                label,
                *[
                    fmt(group[k])
                    for k in (
                        "accuracy",
                        "shuffled_accuracy",
                        "no_description_accuracy",
                        "untied_accuracy",
                        "valid_fraction",
                    )
                ],
            ]
        )
    r.table(["Targets", "Actual", "Shuffled", "Absent", "Untied", "Valid"], rows)
    if "audit" in h2:
        audit = h2["audit"]
        rows = []
        for key, label in (("native", "Neurons"), ("rotated", "Rotation panel")):
            response = audit[key]
            rows.append(
                [
                    label,
                    str(response["answer_patterns"]),
                    fmt(response["single_pattern_fraction"]),
                    fmt(response["same_as_absent"]),
                    fmt(response["first_fraction"]),
                    fmt(h2[key]["untied_shuffled_accuracy"]),
                    fmt(h2[key]["untied_gain"]),
                ]
            )
        r.table(["Targets", "Patterns", "Mode", "Match", "First", "Null", "Gain"], rows)
        r.text(
            f"The audit verified {audit['requests']:,} reader requests against the source poses and raw "
            f"choices. Each pattern is one complete answer sequence on {audit['pair_blocks']} common "
            "pairs. Mode gives the share with the most frequent sequence, Match the share identical "
            "to the absent-description sequence and First the frequency of A. Null and Gain are the "
            "shuffled accuracy and absolute accuracy gain on untied pairs only. Repeated answers alone "
            "cannot identify what prompted a choice."
        )
        if "panel" in h2:
            p = h2["panel"]
            n = len(p["answers"]) // 2
            counts = []
            for name, targets in (("native", p["answers"][:n]), ("rotation", p["answers"][n:])):
                unchanged = sum(a == p["absent"] for a in targets)
                changes = sum(a != b for row in targets for a, b in zip(row, p["absent"], strict=True))
                counts.append(
                    f"{unchanged:,} of {n:,} {name} targets matched the full sequence "
                    f"({changes:,} of {n * len(p['absent']):,} individual answers differed)"
                )
            r.text(
                f"With no description, the common sequence was {p['absent']}. "
                + " and ".join(counts)
                + "."
            )
            caption = (
                "The share choosing A across targets at each question, with half credit for ties "
                "in the reference ordering. Each dashed boundary starts a new request. The last "
                "row shows the answer without any description. The observations vary with the "
                "question, so this display cannot isolate a position effect."
            )
            r.md.extend(["![Blinded choices by pair](../docs/reader-patterns.svg)", caption])
            r.typ.append(
                f'#figure(image("../docs/reader-patterns.svg", width: 100%), caption: [{caption}])'
            )
            cap = h2["panel"]["limits"]
            r.text(
                "The realized choices alone bound the absolute gain over the same shuffles, for any answer key. "
                f"The limits were {100 * cap['native']['bound']:.3f} percentage points for native targets "
                f"and {100 * cap['rotated']['bound']:.3f} for the rotation panel. This exploratory calculation "
                "describes how much predictions vary with the assignment. It cannot evaluate a different reader."
            )
            a, b = [v["omit_request"] for v in (cap["native"], cap["rotated"])]
            r.text(
                "Each batch uses one generated answer array, so errors within it can be dependent. "
                f"Omitting each of the {len(a)} common batches in turn gave gains ranging from "
                f"{100 * min(a):+.3f} to {100 * max(a):+.3f} percentage points for neurons and "
                f"from {100 * min(b):+.3f} to {100 * max(b):+.3f} for the rotation panel. "
                "These are descriptive deletion ranges. The registered intervals resample pairs "
                "and can understate uncertainty from dependence within a batch."
            )
    for name, label in (
        ("native", "Neurons"),
        ("rotated", "Rotation panel"),
        ("difference", "Neuron minus rotation"),
    ):
        group = h2[name]
        lo, hi = group["ci95"]
        r.text(
            f"{label} gain contrast {100 * group['gain']:+.4f} percentage points "
            f"(95% interval {100 * lo:+.4f} to {100 * hi:+.4f}). The decision was {group['conclusion']}."
        )
    for name, label in (("native", "Neurons"), ("rotated", "Rotation panel")):
        group = h2[name]
        r.text(
            f"{label} included {group['ties']:,} exact tied comparisons. "
            f"Reversed descriptions covered {group['wrong_n']} targets with accuracy {fmt(group['wrong_accuracy'])}. "
            f"Active versus quiet pairs covered {group['sparse_n']} targets with mean accuracy {fmt(group['sparse_accuracy'])}."
        )
    if sparse := h2.get("sparse_coverage"):
        r.text(
            f"Of {sparse['eligible']} eligible native targets, {sparse['scored']} had at least one "
            f"active versus quiet comparison. The other {len(sparse['empty_ids'])} had none. "
            f"The mean weights each scored target equally across {sparse['pairs']:,} pairs in total."
        )
    r.text(
        "The comparison reuses common observation pairs and resamples whole pairs. Ties receive half credit. "
        "Invalid predictions receive zero. Discovery-constant placeholders stay in both inventories. "
        "Only varying coordinates were mixed. The two diagnostic panels cover subsets of targets."
    )


def _steering(r, h3):
    r.section("H3 · Paired intervention test")
    n = sum(c["supported"] for c in h3["candidates"])
    r.text(
        f"Of {len(h3['candidates'])} preselected candidates, {n} met all steering criteria. "
        "A positive shift is a displacement component along the direction of the donor contrast. "
        "A nonpositive lower limit fails the positive-effect test."
    )
    for key, label in (
        ("goal_interval", "Sustained donor goal"),
        ("pulse_interval", "One-action layer swap"),
    ):
        estimate = h3[key]
        lo, hi = estimate["ci95"]
        r.text(
            f"{label} gave a mean shift of {estimate['mean']:+.6f} "
            f"(95% interval {lo:+.6f} to {hi:+.6f}) after five decisions."
        )
    if h3["low_sensitivity"] or h3["goal_interval"]["ci95"][0] <= 0:
        r.text(
            "At least one early positive control lacked a positive lower bound. This short horizon "
            "can miss a later turn. An inconclusive steering result cannot exclude later control."
        )
    if "audit" in h3:
        audit = h3["audit"]
        if h3["candidates"]:
            caption = (
                "Each group shows the candidate swap relative to the original path, then minus "
                "the peer and matched random directional effects. The lines show unadjusted "
                "intervals. The tables give the simultaneous one-sided lower bounds for decisions."
            )
            r.md.append(f"![{caption}](../docs/steering-effects.svg)")
            r.typ.append(
                f'#figure(image("../docs/steering-effects.svg",width:100%), caption: [{caption}])'
            )
        r.text(
            "The offline check recovered the frozen candidates, peer groups and shuffled rules, "
            f"then reproduced all {audit['contrasts']} contrasts and their lower limits with "
            f"{audit['resamples']:,} paired draws. The maximum absolute discrepancy between a "
            "random edit's realized length and the intended neuron change was "
            f"{audit['max_dose_error']:.3g} activation units."
        )
    for candidate in h3["candidates"]:
        name = f"Layer {candidate['layer']}, neuron {candidate['unit']}"
        r.text(
            f"{name} predicted the response-change sign with {candidate['sign_accuracy']:.1%} accuracy "
            f"versus {candidate['shuffled_accuracy']:.1%} shuffled. Joint inactivity occurred on "
            f"{candidate['jointly_inactive']} starts. Steering criteria "
            f"{'met' if candidate['supported'] else 'unmet'}."
        )
        rows = []
        for key, label in (
            ("prediction", "Sign gain"),
            ("d5", "Shift"),
            ("over_peers", "Over peers"),
            ("over_random", "Over random"),
        ):
            term = candidate["contrasts"][key]
            rows.append(
                [
                    label,
                    *[f"{v:+.6f}" for v in [term["mean"], *term["ci95"], term["lower"]]],
                    str(term["nonzero"]),
                ]
            )
        r.table(["Contrast", "Mean", "Low 95%", "High 95%", "Adjusted low", "Nonzero"], rows)
        # Keep each candidate's identity and its four contrasts on the same page.
        r.typ[-2:] = ["#block(breakable: false)[\n" + "\n\n".join(r.typ[-2:]) + "\n]"]
    r.text(
        "Sign gain is an accuracy difference. The remaining contrasts use simulator distances. "
        "The adjusted lower bound uses the 0.05/16 bootstrap quantile for the four planned contrasts "
        "in each layer. Both directions remain paired within each reset. Recovery and sustained "
        "ablations are separate descriptive tests."
    )
    extended = [c for c in h3["candidates"] if "extended" in c]
    if extended:
        avg, lo, hi = extended[0]["extended"]["goal"]["shift25"]
        r.text(
            "By decision 25, keeping the alternative goal visible gave a signed shift of "
            f"{avg:+.4f} (pointwise paired 95% interval {lo:+.4f} to {hi:+.4f}). "
            "This descriptive recovery check leaves the five-decision criterion unchanged."
        )
        r.text(
            "The following tables show mean absolute command changes per motor before and after "
            "the output nonlinearity. Shift is projected displacement at decision 25. Speed is "
            "horizontal speed and angle measures the relative torso rotation in degrees at that "
            "decision or earlier arrival. Steps include misses at the cap. Hit uses the destination "
            "shown throughout the run. Flag means at least one unhealthy state. The new goal "
            "row reverses the assigned destinations and is a replay check. The intervals for the "
            "additional outcomes describe the observed starts without a multiplicity correction."
        )
        for candidate in extended:
            ablation.describe(r, candidate)
        changes = []
        for c in extended:
            for kind in ablation.INTERVENTIONS:
                delta, low, high = c["extended"][kind]["versus_original"]
                if low > 0 or high < 0:
                    changes.append(
                        f"layer {c['layer']} neuron {c['unit']} ({ablation.LABEL[kind].lower()}, "
                        f"{100 * delta:+.2f} percentage points)"
                    )
        if changes:
            r.text(
                "The following arrival differences from the original excluded zero in their "
                "pointwise intervals, " + " and ".join(changes) + ". These comparisons were "
                "selected after inspecting all intervals. They cannot establish a selective "
                "steering mechanism or a familywise difference in success."
            )


def _secondary(r, record):
    r.section("Secondary rule comparisons")
    r.text(
        "Each predictor is fitted separately. Removing the goal hides the two offsets from "
        "the tree only. The policy still sees them. The body-frame tree uses torso-relative "
        "velocity and goal direction. Short formulas use at most two terms. Each comparison "
        "uses the first rotation banks from the primary analysis. These are descriptive checks."
    )
    rows = []
    for method, result in record["comparisons"].items():
        label = method.replace("_", " ").replace("depth", "Depth ").capitalize()
        rows.append(
            [
                label,
                *[
                    f"{value:z.5f}"
                    for value in (result["native"], result["rotated"], result["delta"], *result["ci"])
                ],
            ]
        )
    r.table(["Predictor", "Native", "Rotated", "Gap", "Low 95%", "High 95%"], rows)
    c = record["first_layer_random_relu"]
    r.text(
        f"These descriptive checks use {record['rotations']} rotation banks. On layer zero, skill "
        f"was {c['native']:.5f} for the pretrained features and {c['random']:.5f} for random rectified "
        f"features. Difference {c['delta']:+.5f} (95% interval {c['ci'][0]:+.5f} to {c['ci'][1]:+.5f}). "
        f"The mean absolute activation-frequency mismatch was {c['mean_abs_frequency_gap']:.6f}. "
        "These controls cannot isolate the effect of training."
    )
    if "audit" in record:
        audit = record["audit"]
        caption = (
            "First-layer comparisons for depth-three trees. Rotation preserves every learned response "
            "up to a change of basis. Random rectified features project the physical input in new "
            "directions with thresholds chosen to match discovery activation frequencies."
        )
        r.md.append(f"![{caption}](../docs/feature-controls.svg)")
        r.typ.append(f'#figure(image("../docs/feature-controls.svg",width:100%), caption: [{caption}])')
        r.text(
            "The linear fit can use every input. An orthogonal change of the output coordinates "
            "must preserve its total squared error. The largest relative discrepancy across trips "
            f"was {audit['linear_max_relative_error']:.2e}. The depth-three outcomes also matched "
            "the corresponding primary scores. We independently replayed the full-precision "
            "formulas on the original test observations."
        )
        r.section("Validation of short formulas")
        r.text(
            f"Accept the smallest expression within {record['validation_tolerance']:.2f} discovery "
            "variances of the lowest validation error for that coordinate. The table shows mean "
            "validation squared error for each size across the varying neurons and the numbers "
            "selecting each size. A two-term expression can include products and absolute values. "
            "The discovery-constant neurons retain their original constants separately."
        )
        r.table(
            ["Layer", "Constant", "One term", "Two terms", "Selected counts"],
            [
                [str(i), *[f"{v:.4f}" for v in x["validation"]], " / ".join(map(str, x["count"]))]
                for i, x in enumerate(audit["paths"])
            ],
        )


def evidence(data):
    """A missing or partial test stays absent, never converted to an observed zero."""
    r = Results()
    if data.get("test", {}).get("complete"):
        _competence(r, data["test"])
    if "rules" in data:
        _primary(r, data["rules"])
    if data.get("language", {}).get("complete"):
        _text(r, data["language"])
    if data.get("steering", {}).get("inference_ready"):
        _steering(r, data["steering"])
    if "secondary" in data:
        _secondary(r, data["secondary"])
    if holds := data.get("ledger", {}).get("holds"):
        from .holds import summary

        summary(r, holds)
    if posture := data.get("ledger", {}).get("posture"):
        from .posture import summary as posture_summary

        posture_summary(r, posture)
        if posture.get("movies"):
            from .posture_gallery import illustrations

            illustrations(r, posture)
        if holds and holds.get("timing") and posture.get("timing"):
            from .film_arrivals import caption, interpretation
            from .hold_gallery import SITE
            from .steering_gallery import ordered

            r.section("When did the filmed interventions reach the goal?")
            r.md.extend(["![Time to reach the goal](../docs/film-arrivals.svg)", caption()])
            r.typ.append(
                f'#figure(image("../docs/film-arrivals.svg", width: 100%), caption: [{caption()}])'
            )
            film_rows = ordered(holds, posture)
            r.text(interpretation(film_rows))
            wide = posture["bearings"]
            foot = next(i for i, row in enumerate(wide["outcomes"]) if row["name"] == "foot")
            changes = np.asarray(wide["values"])[:, foot, 0]
            r.text(
                f"On the additional full-circle starts, the same intervention increased mean foot height "
                f"on {sum(changes > 0)} trials and decreased it on {sum(changes < 0)}. "
                "Both body pose and target bearing vary across trials. Comparing two such starts cannot "
                "determine the effect of target bearing in isolation."
            )
            replay = SITE + "replay.html?clip=ant-foot"
            r.md.append(
                f"[Replay the recorded starts]({replay}) · [Pose checks](reviews/31-ant-replay.md)"
            )
            r.typ.append(f'#link("{replay}")[Replay the recorded starts in 3D]')
            if all("signals" in row["clip"] for row in film_rows):
                from .film_signals import describe

                describe(r, film_rows)
            if all("release" in row["clip"] for row in film_rows):
                from .release_notes import paper as release_comparison

                release_comparison(r, film_rows)
            r.text(
                "The supplementary goal-switch test holds the warmed body constant and compares "
                "a target to the east with one to the south. The largest observed drop in the "
                "earlier recordings informed this choice. We reserved new resets for the comparison."
            )
    if switch := data.get("goal_switch"):
        from .goal_switch import report as switch_report

        switch_report(r, switch)
    if data.get("transfer"):
        from .transfer import sections

        md, typ = sections(data)
        r.md.extend(md)
        r.typ.extend(typ)
    if car := data.get("ledger", {}).get("car_hold"):
        from .car_control import describe

        describe(r, car)
    if point := data.get("ledger", {}).get("point_hold"):
        from .point_report import describe as describe_point

        describe_point(r, point)
    if h := data.get("hopper_hold"):
        from .hopper_report import describe as describe_hopper

        describe_hopper(r, h)
    if fields := data.get("field_checks"):
        from .field_report import describe as describe_fields

        describe_fields(r, fields)
    if samples := data.get("activity_sampling"):
        from .activity_report import describe as describe_activity

        describe_activity(r, samples)
    return r.md, r.typ
