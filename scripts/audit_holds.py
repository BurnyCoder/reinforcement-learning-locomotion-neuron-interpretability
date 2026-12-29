"""Check frozen candidate identities, all video arms and the full set of signed contrasts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import log, save_json
from publication.hold_review import audit
from sustained.design import ROOT

if __name__ == "__main__":
    for phase in ("replicate", "bearings"):
        if (ROOT / phase / "summary.json").exists():
            result = audit(ROOT, phase)
            save_json(ROOT / "audit" / (phase + ".json"), result)
            log(str(result))
