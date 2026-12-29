"""Audit one complete Ant posture phase offline. No policy forward passes are used."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import log, save_json
from posture.selection import ROOT
from publication.posture_review import inspect_screen, measure

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["screen", "replicate", "bearings"])
    phase = parser.parse_args().phase
    result = inspect_screen(ROOT) if phase == "screen" else measure(ROOT, phase)
    save_json(ROOT / "audit" / (phase + ".json"), result)
    log(str(result))
