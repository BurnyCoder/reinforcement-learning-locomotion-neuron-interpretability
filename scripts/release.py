"""Publish a reproducible snapshot of a pushed commit, never the working tree."""

import argparse
import io
import subprocess
import tempfile
import zipfile
from pathlib import Path

REPO = "BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability"
DATA = "BurnyCoder/locomotion-neuron-interpretability"


def publish():
    """Only distribute versioned research artifacts and third-party source links."""
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", rev, "origin/main"], check=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", help="Last mirrored GitHub commit for additive updates")
    since = parser.parse_args().since
    selection = []
    if since:
        subprocess.run(["git", "merge-base", "--is-ancestor", since, rev], check=True)
        paths = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", since, rev]
        )
        selection = sorted(set(paths.decode().split("\0")[:-1]) | {"README.md"})
        if any(not Path(p).is_file() for p in selection):
            raise ValueError("This release includes deletions. Reconcile the Hub before publishing.")
        if len(selection) > 300:
            # Keep Windows command lines short even for thousands of episode records.
            selection = sorted(
                {str(Path(p).parent) if p.startswith("results/") else p for p in selection}
            )
    raw = subprocess.check_output(["git", "archive", "--format=zip", rev, "--", *selection])
    with tempfile.TemporaryDirectory(dir=".") as name:
        root = Path(name)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for file in archive.namelist():
                if (
                    Path(file).suffix in {".gguf", ".zip", ".pt", ".pkl", ".pem"}
                    or Path(file).name == ".env"
                ):
                    raise ValueError(f"Unexpected artifact {file}")
            archive.extractall(root)
        card = root / "README.md"
        card.write_text(
            "---\npretty_name: Locomotion neuron interpretability\ntags:\n- reinforcement-learning\n"
            "- interpretability\n- robotics\n---\n\n"
            f"[Source snapshot](https://github.com/{REPO}/tree/{rev}) · "
            f"[Interactive results](https://burnycoder.github.io/{REPO.split('/')[1]}/)\n\n"
            "Research artifacts for simulated locomotion. Use the included Python scripts to read "
            "the per-start NumPy archives and JSON summaries when available. The "
            "[GoalReachAnt checkpoint](https://huggingface.co/BurnyCoder/GoalReachAnt) is hosted "
            "separately. No personal data are required.\n\n"
            + card.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "hf",
                "upload",
                DATA,
                str(root.resolve()),
                ".",
                "--type",
                "dataset",
                "--commit-message",
                f"Mirror GitHub study snapshot {rev}",
            ],
            check=True,
        )


if __name__ == "__main__":
    publish()
