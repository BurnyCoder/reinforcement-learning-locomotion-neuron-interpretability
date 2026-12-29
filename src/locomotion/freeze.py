"""Freeze the protocol inputs before the first held-out trial."""
import hashlib
from pathlib import Path
from .runtime import COUNT, read, save_json, seed


def fingerprint(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def manifest(root):
    """Bind the frozen rules, candidate list, language models, templates and all split IDs."""
    fixed=["pilot/summary.json","discovery/sample.npz","validation/sample.npz","rules/stats.npz",
           "steering/discovery/summary.json","language/frozen.json","language/reader.json",
           "language/calibrate/calibration.json",*(f"rules/layer-{i}.json" for i in range(4))]
    for phase in ("pilot","discovery","validation","steering/discovery"):
        if not read(root/phase/"summary.json")["complete"]:
            raise ValueError(f"{phase} is incomplete")
    if len(read(root/"language/frozen.json")["entries"])!=2048:
        raise ValueError("not all units and matched directions have been described")
    if not read(root/"language/calibrate/calibration.json")["summary"]["complete"]:
        raise ValueError("reader calibration incomplete")
    files=[root/p for p in fixed]+sorted(Path("src/locomotion").glob("*.py"))
    files.extend([Path("run.py"),Path("reports/preregistration.md"),Path("uv.lock")])
    return {"sha256":{f.as_posix():fingerprint(f) for f in files},
            "streams":{s:[[seed(s,i,j) for j in range(3)] for i in range(n)] for s,n in COUNT.items()}}


def freeze(root,create=False):
    """Refuse to silently change a discovery build after seeing test outcomes."""
    path=root/"freeze.json"
    if not path.exists() and not create:
        raise ValueError("Run freeze and archive the manifest before opening test episodes")
    current=manifest(root)
    if path.exists():
        if read(path)!=current:
            raise ValueError("Frozen experiment changed. Record an explicit protocol amendment.")
    elif (root/"test").exists() or (root/"steering/test").exists():
        raise ValueError("Test outputs predate the discovery manifest")
    else:
        save_json(path,current)
