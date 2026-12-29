"""Make one lossless concatenation of the Ant comparisons that passed replication."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from locomotion.runtime import log
from publication.highlights import build

if __name__ == "__main__":
    result = build(ROOT / "results")
    log(
        f"Verified {result['verified_frames']} frames in {len(result['chapters'])} chapters over {result['seconds']} seconds"
    )
