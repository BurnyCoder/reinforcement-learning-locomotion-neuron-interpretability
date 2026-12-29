"""Serve the existing loopback-only monitor with transfer progress as soon as it exists."""

import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion import dashboard
from publication.monitor import live

original = dashboard.monitor


def current():
    """Augment only the in-memory local monitor endpoint. Preserve all original request gates."""
    data = original()
    try:
        data.update(live(Path("results")))
    except (OSError, ValueError, KeyError):
        data["warning"] = "Latest transfer file unavailable. Retrying."
    return data


if __name__ == "__main__":
    load_dotenv(".env")
    # Keep an explicit allowlist. The published clips are static and contain no local logs.
    for name in ("ant-sideways", "ant-rotation", "ant-delay"):
        dashboard.PUBLIC[name + ".png"] = "image/png"
        dashboard.PUBLIC[name + ".mp4"] = "video/mp4"
    dashboard.monitor = current
    dashboard.serve()
