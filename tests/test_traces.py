"""Round-trip checks for large simulation archives without any network use."""

import hashlib
from zipfile import ZipFile

import numpy as np
import pytest
from publication.traces import pack, restore, validate

from locomotion.freeze import fingerprint
from locomotion.runtime import save_json, save_npz


def test_reproducible_archive_round_trip_and_changed_input(tmp_path):
    folder = tmp_path / "pointmass/discovery"
    folder.mkdir(parents=True)
    records = {}
    for i in range(3):
        file = folder / f"actor/{i:04d}.npz"
        save_npz(file, obs=np.arange(i + 1), index=i)
        records[f"actor/{i:04d}.npz"] = fingerprint(file)
    save_json(
        folder / "summary.json",
        {"complete": True, "key": "pointmass", "stage": "discovery", "files": records},
    )
    one, receipt = pack(folder, tmp_path / "a")
    two, _ = pack(folder, tmp_path / "b")
    assert one.read_bytes() == two.read_bytes()
    assert fingerprint(one) == receipt["sha256"]
    assert validate(one, receipt, records)
    copy = tmp_path / "copy"
    restore(one, copy, receipt, records)
    restore(one, copy, receipt, records)
    assert all(fingerprint(copy / name) == sha for name, sha in records.items())
    file = copy / "actor/0000.npz"
    file.write_bytes(b"unsaved local changes")
    with pytest.raises(ValueError):
        restore(one, copy, receipt, records)
    with pytest.raises(ValueError):
        validate(one, {**receipt, "sha256": "other"}, records)
    (folder / "actor/0000.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        pack(folder, tmp_path / "a")


def test_only_declared_npz_paths_are_allowed(tmp_path):
    folder = tmp_path / "swimmer/test"
    wrong = {"../unrelated.txt": hashlib.sha256(b"").hexdigest()}
    save_json(
        folder / "summary.json", {"complete": True, "key": "swimmer", "stage": "test", "files": wrong}
    )
    with pytest.raises(ValueError):
        pack(folder, tmp_path)
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("../unrelated.txt", b"")
    with pytest.raises(ValueError):
        restore(
            archive, folder, {"sha256": fingerprint(archive), "bytes": archive.stat().st_size}, wrong
        )
    assert not (tmp_path / "swimmer/unrelated.txt").exists()
