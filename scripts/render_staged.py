"""Render an immutable Git index snapshot while new results keep arriving locally.

Stage all inputs first. Only the generated outputs named here are copied back.
This command never runs a policy, stages results, or changes the live queue.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OUTPUTS = (
    "reports/progress.md",
    "reports/summary.md",
    "reports/findings.typ",
    "reports/paper.pdf",
    "reports/opening.typ",
    "docs/data.json",
    "docs/paired-pilot.svg",
    "docs/first-hits.svg",
    "docs/rule-effects.svg",
    "docs/feature-controls.svg",
    "docs/steering-effects.svg",
    "docs/reader-patterns.svg",
    "docs/overview.png",
    "docs/poster.png",
    "docs/goal-response-discovery.png",
    "docs/goal-response-test.png",
)


def main():
    """Use a private working copy so the report and committed evidence agree."""
    Path("artifacts").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="artifacts") as name:
        target = Path(name)
        subprocess.run(
            ["git", "checkout-index", "-a", "--prefix=" + target.as_posix() + "/"], check=True
        )
        subprocess.run([sys.executable, "-X", "utf8", "run.py", "report"], cwd=target, check=True)
        for file in OUTPUTS:
            if (target / file).exists():
                temp = Path(file).with_suffix(".tmp")
                shutil.copyfile(target / file, temp)
                temp.replace(file)


if __name__ == "__main__":
    main()
