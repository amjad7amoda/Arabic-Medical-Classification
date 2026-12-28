"""Loopback HTTP interface for the classifier."""

import argparse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Timer
import webbrowser

from . import __version__
from .classifier import Classifier, MAX_TEXT_LENGTH


WEB = Path(__file__).with_name("web")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
MAX_REQUEST_BYTES = 16_384


def create_server(classifier: Classifier, port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, content, mime):
            self.send_response(status)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def json_response(self, status, data):
            self.respond(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def accepted_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            if not self.accepted_host():
                self.json_response(403, {"error": "Local requests only."})
            elif self.path in ASSETS:
                file, mime = ASSETS[self.path]
                self.respond(200, (WEB / file).read_bytes(), mime)
            elif self.path == "/api/status":
                self.json_response(200, {
                    "version": __version__,
                    "ready": not classifier.missing_models,
                    "device": classifier.device,
                })
            else:
                self.json_response(404, {"error": "Page not found."})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.accepted_host() or origin not in {None, f"http://{self.headers.get('Host')}"}:
                self.json_response(403, {"error": "Local requests only."})
                return
            if self.path != "/api/predict":
                self.json_response(404, {"error": "Page not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                text = payload.get("text") if isinstance(payload, dict) else None
                if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_TEXT_LENGTH:
                    raise ValueError
            except (ValueError, UnicodeError):
                self.json_response(400, {"error": f"اكتب سؤالاً من 1 إلى {MAX_TEXT_LENGTH} حرف."})
                return
            if classifier.missing_models:
                self.json_response(503, {"error": "ملفات النماذج غير مكتملة. راجع تعليمات README."})
                return
            try:
                result = classifier.predict(text)
            except Exception as error:
                print(f"Inference failed: {error}", flush=True)
                self.json_response(500, {"error": "تعذّر التصنيف. راجع رسالة الخطأ في نافذة التشغيل."})
                return
            self.json_response(200, {"scores": [asdict(score) for score in result.scores]})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Run the Arabic medical question classifier.")
    parser.add_argument("--models-dir", type=Path, default=Path("trained_models"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--port", type=int, default=0, help="Local port, or 0 to select a free port")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true", help="Run an offline release smoke test and exit")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args()
    classifier = Classifier(args.models_dir, args.device)
    if args.check:
        if missing := classifier.missing_models:
            parser.error("Incomplete model files: " + ", ".join(missing))
        for text, expected in (("ليش بشوف ضباب بعيني بعد القراءة؟", 0),
                               ("ليش بتنزل دم من اللثة لما أفرشي أسناني؟", 7),
                               ("صار عندي سعال متكرر مع ضيق تنفس وقت المشي، شو ممكن يكون السبب؟", 9)):
            result = classifier.predict(text)
            if (result.top.category_id != expected or len(result.scores) != 10 or
                    not abs(sum(s.probability for s in result.scores) - 1) < 1e-5):
                parser.error("Unexpected classification result.")
        print(f"OK: v{__version__}, {args.device}, 3 examples, 10 classes.")
        return
    with create_server(classifier, args.port) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Arabic Medical Question Classifier v{__version__}\n{url}", flush=True)
        if not args.no_browser:
            Timer(0.25, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
