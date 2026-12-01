"""Вбудований HTTP-сервер для режиму без екрана (камера чи Raspberry Pi):

  /              проста веб-сторінка з відео і статусом
  /stream        MJPEG-потік (multipart/x-mixed-replace)
  /snapshot.jpg  поточний кадр
  /status        JSON зі станом водія, швидкістю й лічильниками
  /events        останні події (JSON)
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

PAGE = """<!doctype html><html lang="uk"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriverGuard</title><style>
body{margin:0;background:#0b0f14;color:#e6edf3;font:15px system-ui,Segoe UI,Arial}
header{padding:12px 18px;background:#121923;border-bottom:1px solid #1f2a37;font-weight:600}
main{display:flex;flex-wrap:wrap;gap:16px;padding:16px}
img{max-width:100%;border-radius:10px;border:1px solid #1f2a37;background:#000}
.card{background:#121923;border:1px solid #1f2a37;border-radius:10px;padding:14px 18px;min-width:260px}
.big{font-size:42px;font-weight:700}.k{color:#8b98a8}
</style></head><body><header>DriverGuard · моніторинг водія</header><main>
<img src="/stream" width="800"><div class="card"><div class="k">Стадія</div><div class="big" id="st">-</div>
<div class="k">Індекс втоми</div><div class="big" id="sc">-</div><div class="k">Швидкість</div><div class="big" id="sp">-</div>
<pre id="raw" class="k"></pre></div></main><script>
async function tick(){try{const r=await fetch('/status');const d=await r.json();
document.getElementById('st').textContent=d.stage_name;document.getElementById('sc').textContent=d.score.toFixed(0)+' / 100';
document.getElementById('sp').textContent=d.speed_kmh==null?'—':d.speed_kmh.toFixed(0)+' км/год';
document.getElementById('raw').textContent=JSON.stringify(d,null,1);}catch(e){}setTimeout(tick,500)}tick();</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "DriverGuard/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # не засмічуємо консоль логами запитів
        return

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        hub: StreamHub = self.server.hub  # type: ignore[attr-defined]
        path = self.path.split("?")[0]
        try:
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
            elif path == "/status":
                self._send(200, "application/json; charset=utf-8", json.dumps(hub.status, ensure_ascii=False).encode())
            elif path == "/events":
                self._send(200, "application/json; charset=utf-8", json.dumps(list(hub.events), ensure_ascii=False).encode())
            elif path == "/snapshot.jpg":
                jpg = hub.get_jpeg()
                if jpg is None:
                    self._send(503, "text/plain", b"no frame")
                else:
                    self._send(200, "image/jpeg", jpg)
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                hub.clients += 1
                last = -1
                try:
                    while not hub.closed:
                        seq, jpg = hub.wait_frame(last, 2.0)
                        if jpg is None:
                            continue
                        last = seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                         str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                finally:
                    hub.clients -= 1
            else:
                self._send(404, "text/plain", b"not found")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class StreamHub:
    def __init__(self, host: str, port: int, quality: int = 70) -> None:
        self.status: Dict[str, Any] = {"stage_name": "-", "score": 0.0, "speed_kmh": None}
        self.events: Deque[Dict[str, Any]] = deque(maxlen=50)
        self.clients = 0
        self.closed = False
        self.quality = quality
        self._jpg: Optional[bytes] = None
        self._seq = 0
        self._cv = threading.Condition()
        self._last_encode = 0.0
        self.httpd = ThreadingHTTPServer((host, port), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.hub = self  # type: ignore[attr-defined]
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="http", daemon=True)
        self._thread.start()
        log.info("HTTP-сервер: http://%s:%d/", host if host != "0.0.0.0" else "localhost", self.port)

    def publish(self, frame: np.ndarray, force: bool = False) -> None:
        """JPEG кодуємо, тільки коли хтось дивиться, так на слабкому пристрої економиться процесор."""
        now = time.monotonic()
        if not force and self.clients <= 0 and now - self._last_encode < 1.0:
            return
        if now - self._last_encode < 0.04:
            return
        self._last_encode = now
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._cv:
            self._jpg = buf.tobytes()
            self._seq += 1
            self._cv.notify_all()

    def get_jpeg(self) -> Optional[bytes]:
        return self._jpg

    def wait_frame(self, last_seq: int, timeout: float):
        with self._cv:
            if self._seq == last_seq:
                self._cv.wait(timeout)
            return self._seq, (self._jpg if self._seq != last_seq else None)

    def close(self) -> None:
        self.closed = True
        try:
            with self._cv:
                self._cv.notify_all()
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass
