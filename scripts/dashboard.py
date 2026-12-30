"""Serve the existing loopback-only monitor with transfer progress as soon as it exists."""

import re
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion import dashboard
from publication.monitor import live

original = dashboard.monitor
MOVIES = (
    "ant-sideways",
    "ant-rotation",
    "ant-delay",
    "car-ars",
    "ars-suppression",
    "ant-left",
    "ant-foot",
    "ant-crouch",
    "ant-lean",
    "ant-spring",
    "ant-hip",
    "ant-inversion",
    "ant-highlights",
    "point-directions",
    "hopper-speed",
)


class Player(dashboard.Dashboard):
    """Supply single byte ranges so Chrome can seek the archived videos on localhost."""

    def do_GET(self):
        name = self.path.partition("?")[0].removeprefix("/")
        if name != "ant-goal-switch.mp4" and name not in {f"{stem}.mp4" for stem in MOVIES}:
            return super().do_GET()
        host = f"{dashboard.HOST}:{self.server.server_port}"
        if self.client_address[0] != dashboard.HOST or self.headers.get("Host") != host:
            return self.send_error(403)
        path = Path("docs") / name
        if path.is_symlink() or not path.is_file():
            return self.send_error(404)
        # https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Range_requests
        body = path.read_bytes()
        size = len(body)
        a, b = 0, size - 1
        request = re.fullmatch(r"bytes=([0-9]{0,16})-([0-9]{0,16})", self.headers.get("Range", ""))
        if request and any(request.groups()):
            start, end = request.groups()
            if start:
                a = int(start)
                b = min(b, int(end)) if end else b
            else:
                a = max(0, size - int(end))
            if a > b:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else:
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body[a : b + 1])
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass  # The browser can cancel a range request on a seek or a film switch.


def current():
    """Augment only the in-memory local monitor endpoint. Preserve all original request gates."""
    data = original()
    try:
        data.update(live(Path("results")))
    except (OSError, ValueError, KeyError):
        data["warning"] = "Latest transfer file unavailable. Retrying."
    return data


if __name__ == "__main__":
    from foot_goal.design import COUNT as MATCHED_BODIES
    from publication.field_report import NAMES
    from sustained.design import COUNTS

    load_dotenv(".env")
    # Keep an explicit allowlist. The published clips are static and contain no local logs.
    for name in MOVIES:
        dashboard.PUBLIC[name + ".png"] = "image/png"
    dashboard.PUBLIC.update(
        {
            "replay.html": "text/html",
            "replay.css": "text/css",
            "replay.js": "text/javascript",
            "replay-draw.js": "text/javascript",
            "poses/index.json": "application/json",
            "goal-switch.html": "text/html",
            "goal-switch.js": "text/javascript",
            "goal-switch.css": "text/css",
            "poses/switch.json": "application/json",
            "ars-replay.html": "text/html",
            "ars-replay.css": "text/css",
            "ars-replay.js": "text/javascript",
            "ars-replay.json": "application/json",
            "ars-replay.bin": "application/octet-stream",
            "ars-circuit.svg": "image/svg+xml",
            "film-release.svg": "image/svg+xml",
            "hopper-activity.svg": "image/svg+xml",
        }
    )
    for start in range(MATCHED_BODIES):
        dashboard.PUBLIC[f"poses/switch-{start:03d}.json"] = "application/json"
    for policy in NAMES:
        dashboard.PUBLIC[f"qwen-{policy}.json"] = "application/json"
    for study in ("ant-posture", "ant-hold"):
        for phase in ("replicate", "bearings"):
            for start in range(COUNTS[phase]):
                dashboard.PUBLIC[f"poses/{study}-{phase}-{start:03d}.json"] = "application/json"
    dashboard.Dashboard = Player
    dashboard.monitor = current
    dashboard.serve()
