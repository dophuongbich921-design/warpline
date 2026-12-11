"""Zero-dependency live HTTP + SSE server for Warpline Studio."""

from __future__ import annotations

import http.server
import json
import socketserver
import time
import urllib.parse
from pathlib import Path
from typing import Any

from ..core.engine import WarplineEngine
from .frontend import render_studio_html
from .report import generate_postmortem_markdown


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_studio_handler(engine: WarplineEngine):
    class WarplineHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # keep terminal clean

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    html = render_studio_html(engine, mode="live").encode("utf-8")
                    self._send_bytes(html, "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send_json(engine.full_payload())
                elif path == "/api/compare":
                    a = (qs.get("a") or [""])[0]
                    b = (qs.get("b") or [""])[0]
                    self._send_json(engine.compare_iterations(a, b))
                elif path == "/api/search":
                    q = (qs.get("q") or [""])[0]
                    self._send_json({"matches": engine.store.search_iterations(q)})
                elif path == "/api/artifact":
                    rel = (qs.get("path") or [""])[0]
                    try:
                        content, truncated = engine.read_artifact(rel)
                        self._send_json({"path": rel, "content": content, "truncated": truncated})
                    except PermissionError as exc:
                        self._send_json({"error": str(exc)}, status=403)
                    except FileNotFoundError as exc:
                        self._send_json({"error": str(exc)}, status=404)
                elif path == "/api/report":
                    md = generate_postmortem_markdown(engine).encode("utf-8")
                    self._send_bytes(md, "text/markdown; charset=utf-8")
                elif path == "/api/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    last_rev = engine.store.revision_signature()
                    while True:
                        time.sleep(0.8)
                        cur_rev = engine.store.revision_signature()
                        if cur_rev != last_rev:
                            last_rev = cur_rev
                            msg = f"data: {json.dumps({'revision': cur_rev})}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                        else:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                else:
                    self._send_json({"error": "Not found"}, status=404)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if parsed.path == "/api/hints":
                    h = engine.add_hint(
                        text=body["text"],
                        action=body.get("action", "hint"),
                        target_iter_id=body.get("target_iter_id"),
                        author=body.get("author", "human"),
                    )
                    self._send_json(h.to_dict(), status=201)
                elif parsed.path == "/api/hints/toggle":
                    engine.toggle_hint(body["hint_id"], bool(body.get("active", False)))
                    self._send_json({"ok": True})
                else:
                    self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return WarplineHandler


def serve_studio(repo_root: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    engine = WarplineEngine(repo_root)
    handler = create_studio_handler(engine)
    with ThreadedHTTPServer((host, port), handler) as httpd:
        print(f"Warpline Studio running at http://{host}:{port}/  (repo: {repo_root})")
        print("Live SSE updates enabled. Press Ctrl-C to stop.", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
