"""Publish a reproducible snapshot of a pushed commit, never the working tree."""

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
    raw = subprocess.check_output(["git", "archive", "--format=zip", rev])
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
            "the per-start NumPy archives and JSON summaries when available. Model weights stay "
            "with their original distributors. No personal data are required.\n\n"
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
