"""Recheck the sampled discovery constants against complete archived actor traces."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import log, save_json
from publication.activity_sampling import audit, changed, root_for
from publication.transfer import NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", choices=("ant-sb3", *NAMES), nargs="+")
    base = Path("results")
    for key in parser.parse_args().keys:
        record = audit(root_for(base, key))
        save_json(base / "activity-sampling" / (key + ".json"), record)
        log(
            f"{key} discovery constants {len(record['units'])}. Departures in sampled and complete trajectories "
            + str({s: (len(changed(p, True)), len(changed(p))) for s, p in record["splits"].items()})
        )


if __name__ == "__main__":
    main()
