"""Apply the isolated PointMass validation amendment to the original transfer CLI."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion import runtime
from publication.status_read import publish_status

if __name__ == "__main__":
    if sys.argv[1:2] != ["pointmass"]:
        raise ValueError("This runner is exclusive to PointMass")
    runtime.save_json = publish_status
    from supplement.pointmass_calibration import adapter, record

    if sys.argv[2:] == ["record-validation"]:
        record()
    else:
        with adapter():
            runpy.run_path("scripts/transfer.py", run_name="__main__")
