"""Use data from both sides of the archive-to-publication boundary."""

import pytest

from publication.evidence_notes import annotate_clips, precision_note


def test_long_velocity_table_can_break_and_repeats_its_header():
    from publication.heldout import Results

    report = Results()
    headers = ["ID", "Panel", "Larger", "Ties", "Correct", "95% interval", "Tree"]
    rows = [[str(i), "Mixed", "Right", "0", "100%", "100.0% to 100.0%", "—"] for i in range(40)]
    report.table(headers, rows)
    source = report.typ[0]
    assert "breakable: true" in source and "table.header(" in source
    assert source.count("[100.0% to 100.0%]") == len(rows)
    assert report.md[0].count("100.0% to 100.0%") == len(rows)


def test_frozen_discovery_uses_the_collection_thread_count(monkeypatch, tmp_path):
    """Test the actual call boundary without requiring a controller or any weights."""
    from threadpoolctl import threadpool_info, threadpool_limits

    from publication import field_examples

    class Checked(Exception):
        pass

    def inspect(root, split):
        assert root == tmp_path and split == "discovery"
        assert all(p["num_threads"] == 1 for p in threadpool_info() if p["user_api"] == "blas")
        raise Checked

    monkeypatch.setattr(field_examples, "read", lambda _: {"entries": []})
    monkeypatch.setattr(field_examples, "arrays", inspect)
    with threadpool_limits(limits=2, user_api="blas"), pytest.raises(Checked):
        field_examples.examples(tmp_path)


def test_clip_preservation_and_stale_index():
    clips = [{"name": "ant-demo", "start": 2}]
    evidence = {"demo": {"illustration": {"published": 2, "protocol": 1}}}
    annotate_clips(clips, evidence)
    assert clips[0]["start"] == 2 and clips[0]["protocol_start"] == 1
    clips[0]["start"] = 0
    with pytest.raises(ValueError):
        annotate_clips(clips, evidence)


def test_no_warning_without_indistinguishable_pairs():
    assert not precision_note({"pairs": 4, "identical_numeric_pairs": 0})


def test_identical_text_is_a_subset_of_numeric_ties():
    note = precision_note(
        {
            "pairs": 7,
            "identical_numeric_pairs": 3,
            "identical_text_pairs": 2,
            "identical_text_untied": 11,
        }
    )
    assert "3 of 7" in note and "2 of those" in note and "11" in note
