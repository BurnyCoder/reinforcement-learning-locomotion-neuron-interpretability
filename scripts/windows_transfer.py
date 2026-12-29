"""Run the unchanged scientific entry point with retries limited to the status indicator."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion import runtime
from publication.status_read import publish_status

if __name__ == "__main__":
    # Install before the transfer modules import their save function. All other
    # paths still use the original writer, including every immutable JSON output.
    runtime.save_json = publish_status
    runpy.run_path("scripts/transfer.py", run_name="__main__")
