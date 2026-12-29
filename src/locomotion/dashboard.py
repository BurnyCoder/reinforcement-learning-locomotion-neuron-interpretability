"""Loopback-only monitor. Never serialize private logs into the public snapshot."""
import csv
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

from .runtime import COUNT, ROOT, log, read

HOST = "127.0.0.1"
PUBLIC = {"index.html": "text/html", "style.css": "text/css", "app.js": "text/javascript",
          "data.json": "application/json", "ant.gif": "image/gif", "miss.gif": "image/gif"}
STAMP = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)) ", re.MULTILINE)


def resources():
    """Whole-machine readings. A missing NVIDIA driver means unknown GPU use."""
    # https://psutil.readthedocs.io/ and https://docs.nvidia.com/deploy/nvidia-smi/
    ram = psutil.virtual_memory()
    data = {"cpu": psutil.cpu_percent(interval=.1),
            "memory": [(ram.total - ram.available) / 2**30, ram.total / 2**30], "gpu": []}
    try:
        rows = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for name, usage, used, total in csv.reader(rows.stdout.splitlines(), skipinitialspace=True):
            data["gpu"].append({"name": name, "utilization": float(usage),
                                "memory": [float(used) / 1024, float(total) / 1024]})
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return data


def tail(path, limit=256 * 1024):
    """Read recent bytes even for long experiments. The original log remains intact."""
    with path.open("rb") as stream:
        # Windows redirects may use UTF-16LE. runtime.log uses UTF-8 and CRLF.
        encoding = "utf-16-le" if stream.read(2) == b"\xff\xfe" else "utf-8"
        size = stream.seek(0, 2)
        stream.seek(max(0, size - limit))
        return stream.read(limit).decode(encoding, errors="replace").replace("\r\n", "\n").lstrip("\ufeff")


def recent_request(records):
    """Read only one request and its matching streamed answer from this process."""
    for i in reversed(range(len(records))):
        stamp, message = records[i]
        if not message.startswith("LLM request "):
            continue
        try:
            request = json.loads(message.removeprefix("LLM request "))
            prompt = "\n\n".join(m["content"] for m in request["messages"])
        except (ValueError, KeyError, TypeError):
            return None  # The writer may still be appending this record.
        output, state = "", "Waiting for output"
        for _, line in records[i + 1:]:
            if line.startswith("LLM chunk "):
                output += line.removeprefix("LLM chunk ")
                state = "Partial output"
            elif line.startswith("LLM reply ("):
                finish, _, output = line.removeprefix("LLM reply (").partition(") ")
                state = "Finished · " + finish
            elif line.startswith("LLM transport failure"):
                state = "Transport failure"
        return dict(time=stamp, prompt=prompt, output=output, state=state)
    return None


def logs():
    """Keep distinct logs for the language server and timestamped study processes."""
    folder = Path("logs")
    runs, servers = [], []
    if folder.is_dir():
        for path in folder.iterdir():
            if not path.is_file() or path.is_symlink():
                continue
            if re.fullmatch(r"\d{8}T\d{6}\.\d+Z-\d+\.log", path.name):
                runs.append(path)
            elif "llama" in path.stem.lower() and path.suffix.lower() in {".log", ".txt"}:
                servers.append(path)

    def newest(paths, count):
        return sorted(paths, key=lambda p: p.stat().st_mtime_ns, reverse=True)[:count]

    history, request = [], None
    for path in newest(runs, 5):
        # Split on timestamped records to preserve newlines inside streamed chunks.
        fields = STAMP.split(tail(path))
        records = [(stamp, body.removesuffix("\n")) for stamp, body in zip(fields[1::2], fields[2::2])]
        request = request or recent_request(records)
        history.extend(f"{stamp} {body}" for stamp, body in records
                       if not body.startswith(("LLM request ", "LLM reply ", "LLM chunk ", "LLM reasoning ")))
    server = "\n\n".join(p.name + "\n" + "\n".join(tail(p, 32768).splitlines()[-60:])
                         for p in newest(servers, 2))
    return {"log": "\n".join(sorted(history)[-40:])[-32768:], "server": server, "request": request}


def phase_counts(root):
    """Track independent workers from atomic filenames without inspecting outcome values."""
    batch = int(os.getenv("LLAMA_BATCH","8"))
    # The current active study has four layers and two language bases. The locked
    # test includes the original actor plus all three control policies per start.
    plans = (
        ("write", "Qwen descriptions", "language/write/[0-9][0-9][0-9][0-9].json", 2048),
        ("calibrate", "Gemma calibration calls", "language/calibrate/?/*/??.json", 8*3*math.ceil(16/batch)),
        ("test", "Goal-reaching trials", "test/trips/????-*.json", 4*COUNT["test"]),
        ("rotations", "Tree comparisons", "rules/errors/?-*.npz", 4*32),
        ("judge", "Gemma targets", "language/judge/????/choices.json", 2048),
        ("steering", "Steering starts", "steering/test/start_???.npz", 128),
        ("secondary", "Sensitivity fits", "secondary/basis-?-?.npz", 4*5),
    )
    return [
        {"key":key, "label":label, "done":sum(1 for _ in root.glob(glob)), "planned":n}
        for key,label,glob,n in plans
    ]


def monitor():
    """Construct an ephemeral response. The publisher never calls this function."""
    data = resources()
    try:
        data.update(logs())
        data["counts"] = phase_counts(ROOT)
        if (ROOT / "status.json").is_file():
            data["status"] = read(ROOT / "status.json")
    except (OSError, ValueError):
        data["warning"] = "Could not read the latest log or status file. Retrying."
    data["time"] = datetime.now(timezone.utc).isoformat()
    return data


class Dashboard(BaseHTTPRequestHandler):
    """Only these four files and a same-origin monitor are served, without a directory listing."""
    # https://docs.python.org/3/library/http.server.html#http.server.BaseHTTPRequestHandler.protocol_version
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        """No user-specified file paths, cross-origin requests for logs or on-disk private responses."""
        host = f"{HOST}:{self.server.server_port}"
        if self.client_address[0] != HOST or self.headers.get("Host") != host:
            return self.send_error(403)
        name = self.path.partition("?")[0].removeprefix("/") or "index.html"
        if name == "monitor.json":
            # https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Sec-Fetch-Site
            if (self.headers.get("Sec-Fetch-Site") != "same-origin"
                    or self.headers.get("X-Ant-Monitor") != "1"
                    or self.headers.get("Origin", "http://" + host) != "http://" + host):
                return self.send_error(403)
            raw, mime = json.dumps(monitor(), allow_nan=False).encode(), "application/json"
        elif name in PUBLIC:
            try:
                path = Path("docs") / name
                if path.is_symlink():
                    return self.send_error(404)
                raw, mime = path.read_bytes(), PUBLIC[name]
            except OSError:
                return self.send_error(404)
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'")
        if name == "data.json":
            self.send_header("X-Ant-Monitor", "1")
        self.end_headers()
        self.wfile.write(raw)


def serve():
    """The monitor listens only on this computer."""
    with ThreadingHTTPServer((HOST, int(os.getenv("ANT_DASHBOARD_PORT", "18436"))), Dashboard) as server:
        log(f"Monitor: http://{HOST}:{server.server_port}/")
        server.serve_forever()
