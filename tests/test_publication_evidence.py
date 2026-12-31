"""Use data from both sides of the archive-to-publication boundary."""

import pytest

from publication.evidence_notes import annotate_clips, precision_note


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
        dict(pairs=7, identical_numeric_pairs=3, identical_text_pairs=2, identical_text_untied=11)
    )
    assert "3 of 7" in note and "2 of those" in note and "11" in note
