"""Short reads and bounded retries for a replaceable progress file."""

import json
from pathlib import Path
from time import sleep

from locomotion.runtime import save_json


def latest(path):
    """Release the reader before parsing. File sharing alone did not permit atomic replacement."""
    return json.loads(path.read_bytes())


def publish_status(path, data, *, save=save_json, pause=sleep):
    """Only retry a busy progress file, never a trajectory, score, prompt or freeze."""
    # https://docs.python.org/3/library/os.html#os.replace
    if Path(path).name != "status.json":
        return save(path, data)
    for i in range(7):
        try:
            return save(path, data)
        except PermissionError:
            if i == 6:
                raise
            pause(0.02 * (2**i))
