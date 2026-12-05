"""Dashboard HTTP server (stdlib only; flag web_ui). Every request needs ?t=<token>. POST /api/stop calls stop() and
nothing else: the STOP button never goes through the command path or an LLM. Threaded, so a slow request cannot
delay a stop."""
from __future__ import annotations

import hmac
import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

PAGE = Path(__file__).with_name("page.html")
MAX_TEXT = 300


@dataclass
class App:
    token: str
    stop: Callable[[], None]
    say: Callable[[str], None]
    state: Callable[[], dict]
    library: Callable[[], list]
    stick: Callable[[], list]


def make_server(app: App, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):           # keep the console for the robot stack
            pass

        def _ok_token(self):
            got = parse_qs(urlparse(self.path).query).get("t", [""])[0]
            return hmac.compare_digest(got.encode(), app.token.encode())

        def _send(self, code, body=b"", ctype="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._ok_token():
                return self._send(403, {"error": "token"})
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            route = {"/api/state": app.state, "/api/library": app.library, "/api/stick": app.stick}.get(path)
            if route is None:
                return self._send(404, {"error": "not found"})
            return self._send(200, route())

        def do_POST(self):
            if not self._ok_token():
                return self._send(403, {"error": "token"})
            path = urlparse(self.path).path
            if path == "/api/stop":
                app.stop()                       # FIRST, before reading anything else
                return self._send(200, {"ok": True})
            if path == "/api/say":
                n = min(int(self.headers.get("Content-Length") or 0), 4096)
                try:
                    text = str(json.loads(self.rfile.read(n) or b"{}").get("text", "")).strip()
                except ValueError:
                    return self._send(400, {"error": "bad json"})
                if not text or len(text) > MAX_TEXT:
                    return self._send(400, {"error": f"text must be 1..{MAX_TEXT} characters"})
                app.say(text)
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    return srv
