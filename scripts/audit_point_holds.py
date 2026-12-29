"""Check PointMass directional evidence offline and save a result-bound audit."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import canonical_json
from locomotion.runtime import log, save_json
from publication.point_audit import inspect_phase

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["pilot", "screen", "replicate"])
    phase = parser.parse_args().phase
    root = Path("results/point-hold")
    check = inspect_phase(root, phase)
    output = root / "audit" / (phase + ".json")
    save_json(output, check)
    canonical_json(output)
    log(str(check))
