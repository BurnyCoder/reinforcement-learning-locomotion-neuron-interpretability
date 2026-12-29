"""Check the large study release path without network calls."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZipFile

import pytest

MODULE = spec_from_file_location("release", Path("scripts/release.py"))
release = module_from_spec(MODULE)
MODULE.loader.exec_module(release)


def test_huge_panel_has_short_command_and_exact_membership(tmp_path):
    """Changing status and thousands of calls should leave prior raw traces alone."""
    names = [f"results/ant-sb3/language/judge/{i:04d}/choices.json" for i in range(2048)]
    names.extend(["results/ant-sb3/status.json", "README.md"])
    specs = release.archive_paths(names)
    assert "results/ant-sb3" not in specs
    assert len(" ".join(specs)) < 1000
    assert all(any(name == p or name.startswith(p + "/") for p in specs) for name in names)
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as archive:
        for name in [*names[:3], "results/ant-sb3/language/write/0000.json"]:
            archive.writestr(name, "data")
    root = tmp_path / "out"
    release.extract(path, root, names[:3])
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*.json")) == names[:3]


@pytest.mark.parametrize(
    "filename", ["local/.env", "raw/model.safetensors", "accidental.pem", "models/policy.pth"]
)
def test_disallowed_payload_never_exported(tmp_path, filename):
    """Project release is for scientific outputs. The original weights have a separate repository."""
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(filename, "data")
    with pytest.raises(ValueError):
        release.extract(path, tmp_path / "out", [filename])
