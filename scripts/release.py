"""Publish a reproducible snapshot of a pushed commit, never the working tree."""

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path

REPO = "BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability"
DATA = "BurnyCoder/locomotion-neuron-interpretability"


def archive_paths(files):
    """Keep the Windows command short even when many nested panels were added."""
    if len(" ".join(files)) < 12000:
        return files
    paths = sorted({"/".join(f.split("/")[:3]) if f.startswith("results/") else f for f in files})
    # An empty path list requests a full Git archive. extract() still uses the exact names.
    return paths if len(" ".join(paths)) < 12000 else []


def extract(path, destination, selection):
    """Extract exactly the committed delta, even when Git bundled whole directories."""
    with zipfile.ZipFile(path) as archive:
        available = {info.filename for info in archive.infolist() if not info.is_dir()}
        members = set(selection) if selection else available
        if members - available:
            raise ValueError("Selected files missing from the committed snapshot")
        for name in members:
            file = Path(name)
            if (
                file.suffix.lower() in {".gguf", ".zip", ".pt", ".pth", ".pkl", ".pem", ".safetensors"}
                or file.name.lower() == ".env"
                or ".." in file.parts
                or file.is_absolute()
            ):
                raise ValueError(f"Unexpected artifact {name}")
        archive.extractall(destination, members=sorted(members))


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
    Path("artifacts").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="artifacts") as name:
        root = Path(name) / "upload"
        # A file-backed Git archive avoids duplicating the full replay corpus in RAM.
        # https://git-scm.com/docs/git-archive
        bundle = Path(name) / "snapshot.zip"
        subprocess.run(
            [
                "git",
                "archive",
                "--format=zip",
                "-0",
                "-o",
                str(bundle),
                rev,
                "--",
                *archive_paths(selection),
            ],
            check=True,
        )
        extract(bundle, root, selection)
        card = root / "README.md"
        card.write_text(
            "---\npretty_name: Locomotion neuron interpretability\ntags:\n- reinforcement-learning\n"
            "- interpretability\n- robotics\n---\n\n"
            f"[Source snapshot](https://github.com/{REPO}/tree/{rev}) · "
            f"[Interactive results](https://burnycoder.github.io/{REPO.split('/')[1]}/)\n\n"
            "Research artifacts for simulated locomotion. Use the included Python scripts to read "
            "the per-start NumPy archives and JSON summaries when available. The "
            "[GoalReachAnt checkpoint](https://huggingface.co/BurnyCoder/GoalReachAnt) is hosted "
            "separately. No personal data are required.\n\n" + card.read_text(encoding="utf-8"),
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
