"""Publish precision limits and central examples without rewriting frozen experiments."""

from locomotion.runtime import read


def annotate_clips(clips, evidence):
    """Keep the original movie ID. The lower tied ID is a separate replay option."""
    for clip in clips:
        key = clip["name"].removeprefix("ant-")
        choice = evidence[key]["illustration"]
        if clip["start"] != choice["published"]:
            raise ValueError(f"Unmatched illustration for {key}")
        clip["protocol_start"] = choice["protocol"]


def precision_note(check):
    """Keep numeric equivalence separate from identical tokens such as signed zeros."""
    if not (same := check["identical_numeric_pairs"]):
        return ""
    n = check["identical_text_pairs"]
    return (
        f"At the precision shown to the reader, {same} of {check['pairs']} pairs had equal "
        f"numeric inputs. In {n} of those pairs, even the printed field values were identical. "
        f"Those identical inputs carried {check['identical_text_untied']:,} unequal response "
        "labels across the native and rotated targets. The other numeric ties differed only "
        "in the signs of rounded zeros. The registered score includes all pairs."
    )


def attach_checks(results, data):
    """Add checks only to the matching complete release, so pilot reports still work."""
    folder = results / "cpu-release"
    if (folder / "secondary.json").is_file() and data.get("language", {}).get("complete"):
        coverage = read(folder / "secondary.json")["sparse"]
        if coverage["scored"] != data["language"]["native"]["sparse_n"]:
            raise ValueError("Sparse panel coverage differs from the scored target count")
        data["language"]["sparse_coverage"] = coverage
    if (folder / "holds.json").is_file():
        checks = read(folder / "holds.json")
        for key, study in (("holds", "ant-hold"), ("posture", "ant-posture")):
            clips = data["ledger"].get(key, {}).get("movies", [])
            annotate_clips(clips, checks[study]["replicate"])
    if (folder / "readers.json").is_file():
        readers = read(folder / "readers.json")
        for detail in data.get("transfer", []):
            key = detail["key"]
            if "language" not in detail or key not in readers:
                continue
            check = readers[key]["reader"]
            if note := precision_note(check):
                detail["precision_note"] = note
                detail["distinct_pairs"] = check["post_hoc_distinct_numeric"]


def example_note(report, study):
    """Explain where the archived illustration differs from the protocol tie break."""
    changed = [
        f"{c['name']} filmed {c['start']:03d}, protocol {c['protocol_start']:03d}"
        for c in study.get("movies", [])
        if c.get("protocol_start", c["start"]) != c["start"]
    ]
    if changed:
        report.text(
            "The two central effects are equally close to the exact median. Rounding the midpoint "
            "favored a later reset in the following clips. " + ". ".join(changed) + ". "
            "The films are preserved. All starts contribute to the estimates."
        )
