"""Check the documented launch path in a fresh interpreter, without running a policy."""

import subprocess
import sys


def test_transfer_monitor_imports_package():
    """Reach key validation beside scripts/transfer.py, before starting any sample."""
    command = [sys.executable, "scripts/measure.py", "transfer", "unknown", "pilot"]
    result = subprocess.run(command, text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode != 0
    assert "ValueError: Expected a transfer controller and stage" in result.stderr, result.stderr
