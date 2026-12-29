"""Verify the writer corpus without executing a controller, LLM or held-out test."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import ROOT, save_json
from publication.audit import discovery_check

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = discovery_check(ROOT, args.tokenizer, args.limit)
    print(json.dumps(result, indent=2))
    suffix = (
        "complete" if result["descriptions_frozen"] and not args.limit else result["writer_records"]
    )
    save_json(ROOT / "audit" / f"writer-{suffix}.json", result)
