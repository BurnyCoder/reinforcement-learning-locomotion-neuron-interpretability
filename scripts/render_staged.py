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
    "docs/film-arrivals.svg",
    "docs/film-commands.svg",
    "docs/hopper-activity.svg",
    "docs/rule-effects.svg",
    "docs/policies.svg",
    "docs/feature-controls.svg",
    "docs/steering-effects.svg",
    "docs/reader-patterns.svg",
    "docs/ant-bearings.svg",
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
        # Refuse to overwrite notes that changed after this snapshot was staged.
        notebooks = [Path("README.md"), Path("reports/runs.md")]
        notebooks.extend(
            p.relative_to(target)
            for p in (target / "reports/experiments").rglob("*.md")
            if "<!-- run-record -->" in p.read_text(encoding="utf-8")
        )
        for path in notebooks:
            if path.exists() and path.read_bytes() != (target / path).read_bytes():
                staged = subprocess.check_output(["git", "show", ":" + path.as_posix()])
                if path.read_bytes().replace(b"\r\n", b"\n") != staged:
                    raise ValueError(f"Unstaged notes in {path}, preserve them before rendering")
        # A start groups all interventions from its study and shares one original path.
        poses = [p.relative_to(target) for p in (target / "docs/poses").glob("*.json")]
        poses.extend(p.relative_to(target) for p in (target / "docs").glob("qwen-*.json"))
        for file in (*OUTPUTS, *notebooks, *poses):
            if (target / file).exists():
                if (
                    file in poses
                    and Path(file).is_file()
                    and Path(file).read_bytes() == (target / file).read_bytes()
                ):
                    continue
                temp = Path(file).with_suffix(".tmp")
                temp.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(target / file, temp)
                temp.replace(file)


if __name__ == "__main__":
    main()
