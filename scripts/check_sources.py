"""Validate transfer checkpoint metadata. No simulation or policy evaluation."""

import argparse
import sys
from pathlib import Path

from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import save_json
from transfer.sources import inspect, sources, table


def main():
    """Regenerate the source table using the verified shared cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned files using hf")
    args = parser.parse_args()
    cache = Path(dotenv_values().get("MODEL_DIR", "artifacts/models"))
    results = [inspect(spec, cache, args.download) for spec in sources()]
    save_json(Path("results/sources/transfer.json"), results)
    Path("reports/controller-sources.md").write_text(table(results), encoding="utf-8", newline="\n")
    for row in results:
        print(row["key"], row["widths"], row["sb3"])


if __name__ == "__main__":
    main()
