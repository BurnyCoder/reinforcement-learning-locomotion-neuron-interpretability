"""Check the legacy source installation without importing Gym or a model."""

from pathlib import Path

import pytest

from transfer.legacy import paths, reference_version


@pytest.mark.parametrize(
    "index, expected", [(0, "1.5.1a8"), (1, "1.5.1a6"), (2, "1.7.0"), (5, "1.5.1a8")]
)
def test_version_map_and_isolation(index, expected, tmp_path):
    assert reference_version(index) == expected
    dirs = paths(index, root=tmp_path)
    assert dirs[0] == tmp_path / expected
    assert dirs[-1] == tmp_path / "common"
    assert all(Path(d).is_relative_to(tmp_path) for d in dirs)
    assert not list(tmp_path.iterdir())


def test_no_silent_fallback_for_unknown_archive():
    for index in (-1, 6):
        with pytest.raises(ValueError):
            reference_version(index)
