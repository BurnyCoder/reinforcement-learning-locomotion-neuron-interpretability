"""Run the unmodified study's freeze check on a clean copy of its archived inputs.

Invoke after merging the discovery lock but before any test observations.
A fresh checkout may also rerun this later. The archive excludes test outputs.
https://git-scm.com/docs/git-archive
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from release import extract

ROOT = "results/ant-sb3"
INPUTS = [
    "src/locomotion",
    "src/publication/snapshot.py",
    "uv.lock",
    "reports/preregistration.md",
    "run.py",
    *(
        f"{ROOT}/{rel}"
        for rel in [
            "freeze.json",
            "pilot/summary.json",
            "discovery/sample.npz",
            "discovery/summary.json",
            "validation/sample.npz",
            "validation/summary.json",
            "rules/stats.npz",
            *(f"rules/layer-{i}.json" for i in range(4)),
            "steering/discovery/summary.json",
            "language/frozen.json",
            "language/reader.json",
            "language/write",
            "language/calibrate",
        ]
    ),
]

# -I and the working directory below exclude the live checkout and environment overrides.
CHECK = """
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path('src').resolve()))
from locomotion.freeze import freeze
from publication.snapshot import verify_contents
freeze(Path('results/ant-sb3'))
print(json.dumps(verify_contents(Path.cwd())))
"""


def verify():
    """Use only the current checked-out revision. Never create a substitute manifest."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not (Path(ROOT) / "freeze.json").exists():
        raise FileNotFoundError("Run only after archiving the discovery lock")
    Path("artifacts").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="artifacts") as name:
        folder = Path(name)
        bundle = folder / "check.zip"
        clean = folder / "checkout"
        subprocess.run(
            ["git", "archive", "--format=zip", "--output=" + str(bundle), commit, "--", *INPUTS],
            check=True,
        )
        extract(bundle, clean, [])
        verified = subprocess.check_output([sys.executable, "-I", "-c", CHECK], cwd=clean, text=True)
    return {"revision": commit, "archive_verified": True, **json.loads(verified)}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
