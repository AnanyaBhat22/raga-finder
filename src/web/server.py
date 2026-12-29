# src/web/server.py
"""
A web page for predict.py, for use on this computer: python main.py web

It listens on 127.0.0.1 only, so other computers can't reach it. Uploaded audio
goes to a temporary file that is deleted as soon as it has been analysed.
"""
import functools
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import soundfile as sf

from models import predict

PAGE = Path(__file__).with_name("index.html")
MAX_UPLOAD_BYTES = 2 * 1024**3
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg"}

# The page may only talk to this server, so audio can't be sent anywhere else.
SECURITY_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                   "connect-src 'self'; media-src blob:; img-src data:; base-uri 'none'; form-action 'none'")

_one_at_a_time = threading.Lock()  # each prediction already uses several processes


class BadRequest(Exception):
    def __init__(self, status: int, error: str, message: str):
        super().__init__(message)
        self.status, self.error = status, error


@functools.cache
def page() -> bytes:
    *most, last = predict.known_ragas()
    return PAGE.read_text(encoding="utf-8").replace("{{ragas}}", f"{', '.join(most)} and {last}").encode("utf-8")


def analyse(path: Path, tonic_hz: float | None) -> dict:
    """What the page shows for one audio file."""
    try:
        with _one_at_a_time:
            result = predict.predict_file(path, tonic_hz=tonic_hz)
    except sf.LibsndfileError:
        raise BadRequest(415, "unreadable", "This audio file can't be read.")
    if not result["ranked"]:
        raise BadRequest(422, "no_melody", "No clear melody found in this recording.")
    return {**result, "verdict": predict.verdict(result), "tonic_given": tonic_hz is not None}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self._is_local():
            return self._json(403, {"error": "forbidden", "message": "Open this page at its 127.0.0.1 address."})
        if urlsplit(self.path).path != "/":
            return self._json(404, {"error": "not_found", "message": "Not found."})
        self._send(200, "text/html; charset=utf-8", page())

    def do_POST(self):
        try:
            if not self._is_local():
                raise BadRequest(403, "forbidden", "Requests must come from this page.")
            url = urlsplit(self.path)
            if url.path != "/predict":
                raise BadRequest(404, "not_found", "Not found.")
            query = parse_qs(url.query)
            tonic_hz = self._tonic(query.get("tonic", [""])[0])
            path = self._save_upload(query.get("type", [""])[0])
            try:
                answer = analyse(path, tonic_hz)
            finally:
                path.unlink(missing_ok=True)
            self._json(200, answer)
        except BadRequest as e:
            self._json(e.status, {"error": e.error, "message": str(e)})
        except ConnectionError:
            pass  # the page was closed or the upload cancelled
        except Exception as e:
            self.log_error("prediction failed: %r", e)
            self._json(500, {"error": "failed", "message": "Something went wrong. The details are in the terminal."})

    def _is_local(self) -> bool:
        """Turn away other websites trying to use this server through the browser."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    @staticmethod
    def _tonic(text: str) -> float | None:
        if not text:
            return None
        try:
            tonic_hz = float(text)
        except ValueError:
            tonic_hz = 0.0
        if not 20 <= tonic_hz <= 2000:
            raise BadRequest(400, "bad_tonic", "Sa must be between 20 and 2000 Hz.")
        return tonic_hz

    def _save_upload(self, suffix: str) -> Path:
        try:
            remaining = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise BadRequest(411, "no_length", "The upload has no length.")
        if remaining <= 0:
            raise BadRequest(400, "empty", "The recording is empty.")
        if remaining > MAX_UPLOAD_BYTES:
            raise BadRequest(413, "too_big", "This file is too big. The limit is 2 GB.")
        fd, name = tempfile.mkstemp(prefix="raga_finder_", suffix=suffix if suffix in AUDIO_SUFFIXES else ".wav")
        path = Path(name)
        try:
            with os.fdopen(fd, "wb") as f:
                while remaining:
                    chunk = self.rfile.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise ConnectionError("upload stopped early")
                    f.write(chunk)
                    remaining -= len(chunk)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path

    def _json(self, status: int, body: dict):
        self._send(status, "application/json", json.dumps(body).encode("utf-8"))

    def _send(self, status: int, content_type: str, body: bytes):
        self.close_connection = True  # a refused upload may still have unread data
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", SECURITY_POLICY)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass

    def log_request(self, code="-", size="-"):
        pass  # keep the terminal quiet; errors are still shown


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, reuse would let two servers share a port


def make_server(port: int) -> Server:
    return Server(("127.0.0.1", port), Handler)
