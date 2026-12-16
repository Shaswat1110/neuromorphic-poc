"""Serve the webcam demo locally and let it press your media keys (Windows, no dependencies).

    python tools/gesture_remote.py             # open the printed address
    python tools/gesture_remote.py --dry-run   # print actions instead of pressing keys

Listens on 127.0.0.1 only. It accepts a fixed set of actions, and only from its own page: requests with
any other Host or Origin are refused, so other websites cannot press keys through it.
"""
import argparse
import ctypes
import functools
import http.server
import json
import os
import sys

KEYS = {  # Windows virtual-key codes
    "media-play": 0xB3, "media-next": 0xB0, "media-prev": 0xB1,
    "next": 0x27, "prev": 0x25,  # right / left arrow, for whatever presentation is focused
}
DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def press(code):
    user32 = ctypes.windll.user32
    user32.keybd_event(code, 0, 0x0001, 0)
    user32.keybd_event(code, 0, 0x0001 | 0x0002, 0)


class Handler(http.server.SimpleHTTPRequestHandler):
    port, dry = 8931, False

    def log_message(self, *args):
        pass

    def _own_host(self):
        return self.headers.get("Host") in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def _json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._own_host():
            return self._json(403, {"error": "wrong host"})
        if self.path == "/gesture-action":
            return self._json(200, {"helper": True})
        super().do_GET()

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self._own_host() or origin != "http://" + self.headers.get("Host", ""):
            return self._json(403, {"error": "request did not come from this page"})
        if self.path != "/gesture-action" or self.headers.get("Content-Type") != "application/json":
            return self._json(404, {"error": "unknown request"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            action = json.loads(self.rfile.read(min(length, 1024)))["action"]
            code = KEYS[action]
        except (ValueError, KeyError, TypeError):
            return self._json(400, {"error": "unknown action"})
        if self.dry:
            print("action:", action, flush=True)
        else:
            press(code)
        self._json(200, {"ok": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8931)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if sys.platform != "win32" and not a.dry_run:
        sys.exit("Pressing keys is implemented for Windows only. Use --dry-run elsewhere.")
    Handler.port, Handler.dry = a.port, a.dry_run
    # On Windows, address reuse would let this share a port with another server and serve its 404s.
    http.server.ThreadingHTTPServer.allow_reuse_address = False
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=DOCS))
    except OSError:
        sys.exit(f"Port {a.port} is already in use. Try: python tools/gesture_remote.py --port {a.port + 1}")
    print(f"Open  http://127.0.0.1:{a.port}/demo/live/   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
