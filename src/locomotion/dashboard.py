"""Expose only public files and selected live counters on the loopback interface."""
import json
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from .runtime import ROOT,read,log


class Dashboard(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory="docs",**kwargs)

    def do_GET(self):
        if self.path.split("?")[0]!="/data.json":
            return super().do_GET()
        payload=read(Path("docs/data.json"))
        if (ROOT/"status.json").exists():
            payload["status"]=read(ROOT/"status.json")
        raw=json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def serve():
    with ThreadingHTTPServer(("127.0.0.1",8765),Dashboard) as server:
        log("Monitor: http://127.0.0.1:8765/")
        server.serve_forever()
