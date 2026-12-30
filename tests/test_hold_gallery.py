"""Check each README example and invalidate a mismatched poster or reset."""

from pathlib import Path
from xml.etree import ElementTree

import pytest

from publication.hold_gallery import validate
from publication.holds import read_study
from publication.records import insert
from publication.steering_gallery import gallery


def test_keep_other_records_when_refreshing_films(tmp_path):
    p = tmp_path / "README.md"
    p.write_text("Intro\n\nNext")
    insert(p, "metrics")
    insert(p, "clip", before="Next", label="movies")
    insert(p, "other clip", before="Next", label="movies")
    text = p.read_text()
    assert text.count("clip") == 1 and text.index("clip") < text.index("Next") < text.index("metrics")


def test_published_films():
    root = Path("results/ant-hold")
    if not (root / "movies.json").is_file():
        pytest.skip("Video release is optional on a pre-replication checkout")
    d = read_study(root)
    assert len(d["movies"]) == len(d["replicate"]["outcomes"]) == 3
    block = gallery(d, None)
    assert "After release." in block and "hip angle difference" not in block
    for clip in d["movies"]:
        assert clip["name"] + ".gif" in block
        assert clip["name"] + ".mp4" in block
        assert clip["path"] in block
    assert "full circle" in block.lower()
    from publication.hold_plot import scatter

    chart = ElementTree.fromstring(scatter(d))
    dots = chart.findall(".//*[@data-start]")
    assert len(dots) == sum(map(len, d["effects"].values())) * len(d["movies"])
    assert sum(dot.get("data-example") == "yes" for dot in dots) == len(d["movies"])
    d["replicate"]["outcomes"][1]["illustration"] += 1
    with pytest.raises(ValueError):
        validate(root, d)
