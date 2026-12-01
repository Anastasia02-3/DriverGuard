"""Підключення до камер: MJPEG по HTTP (телефон/IP-камера), розбір специфікацій, відмовостійкість."""
import base64
import http.server
import socketserver
import threading
import time

import cv2
import numpy as np
import pytest

from driverguard import sources
from driverguard.capture import FrameSource
from driverguard.config import CameraCfg


def _jpeg(n: int) -> bytes:
    img = np.full((240, 320, 3), 40, np.uint8)
    cv2.putText(img, str(n), (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 4)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    auth = None  # (user, password) або None
    hits = []
    kill = False  # розірвати всі відеопотоки (імітація зникнення телефона)

    def log_message(self, *a):  # тиша
        pass

    def _authorized(self) -> bool:
        if not self.auth:
            return True
        want = "Basic " + base64.b64encode(f"{self.auth[0]}:{self.auth[1]}".encode()).decode()
        return self.headers.get("Authorization") == want

    def do_GET(self):  # noqa: N802
        type(self).hits.append(self.path)
        if not self._authorized():
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path in ("/video", "/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            n = 0
            try:
                while not type(self).kill:
                    jpg = _jpeg(n)
                    n += 1
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        elif self.path in ("/shot.jpg", "/snapshot.jpg"):
            jpg = _jpeg(7)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
        else:
            body = b"<html>not a camera</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


@pytest.fixture()
def cam_server():
    _Handler.auth = None
    _Handler.hits = []
    _Handler.kill = False
    srv = _Server(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_resolve_variants():
    assert sources.resolve("auto")[0].kind == "index"
    assert [c.target for c in sources.resolve("2")] == [2]
    assert [c.target for c in sources.resolve("usb:3")] == [3]
    c = sources.resolve("ip:192.168.0.5:8080")
    assert c[0].target.startswith("http://192.168.0.5:8080/")
    c = sources.resolve("ip:192.168.0.5:9999/video")
    assert c[0].target == "http://192.168.0.5:9999/video"
    assert any(x.kind == "rtsp" for x in sources.resolve("phone:10.0.0.7"))
    adb = sources.resolve("adb:4747")
    assert adb[0].target.startswith("http://127.0.0.1:4747") and adb[0].prepare is not None
    assert sources.resolve("rtsp://h/x")[0].kind == "rtsp"
    assert sources.resolve("video.mp4")[0].kind == "other"
    with pytest.raises(ValueError):
        sources.resolve("usb:abc")
    with pytest.raises(ValueError):
        sources.resolve("adb:xyz")


def test_phone_without_host_tries_adb_then_tethering():
    cands = sources.resolve("phone")
    hosts = [c.target.split("//")[1].split(":")[0] for c in cands]
    assert hosts[0] == "127.0.0.1"
    assert "192.168.42.129" in hosts and "172.20.10.1" in hosts


def test_adb_forward_is_run_once(monkeypatch):
    calls = []
    monkeypatch.setattr(sources, "adb_forward", lambda p: (calls.append(p) or (True, "ok")))
    cands = sources.resolve("adb:8080")
    for c in cands[:5]:
        c.prepare()
    assert calls == [8080]


def test_mjpeg_reader_stream(cam_server):
    rd = sources.MjpegReader(f"http://127.0.0.1:{cam_server}/video")
    assert rd.open() and rd.isOpened()
    for _ in range(10):
        ok, fr = rd.read()
        assert ok and fr.shape == (240, 320, 3)
    assert rd.get(cv2.CAP_PROP_FRAME_WIDTH) == 320
    rd.release()
    assert not rd.isOpened()


def test_mjpeg_reader_snapshot(cam_server):
    rd = sources.MjpegReader(f"http://127.0.0.1:{cam_server}/shot.jpg")
    assert rd.open()
    ok, fr = rd.read()
    assert ok and fr.shape[1] == 320
    rd.release()


def test_mjpeg_reader_rejects_html_and_basic_auth(cam_server):
    assert not sources.MjpegReader(f"http://127.0.0.1:{cam_server}/").open()
    _Handler.auth = ("admin", "pa ss")
    assert not sources.MjpegReader(f"http://127.0.0.1:{cam_server}/video").open()
    assert sources.MjpegReader(f"http://admin:pa%20ss@127.0.0.1:{cam_server}/video").open()


def _cfg(src):
    c = CameraCfg()
    c.source = src
    return c


def test_framesource_ip_autodiscovers_path(cam_server):
    fs = FrameSource(_cfg(f"ip:127.0.0.1:{cam_server}"))
    try:
        assert fs.open()
        got = 0
        t0 = time.time()
        while got < 15 and time.time() - t0 < 10:
            if fs.read(timeout=1.0):
                got += 1
        assert got == 15
    finally:
        fs.release()


def test_framesource_reconnects_after_server_restart():
    _Handler.auth = None
    _Handler.kill = False
    srv = _Server(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fs = FrameSource(_cfg(f"http://127.0.0.1:{port}/video"))
    try:
        assert fs.open()
        assert fs.read(timeout=2.0)
        _Handler.kill = True
        srv.shutdown()
        srv.server_close()
        time.sleep(1.0)
        _Handler.kill = False
        srv2 = _Server(("127.0.0.1", port), _Handler)
        threading.Thread(target=srv2.serve_forever, daemon=True).start()
        try:
            ok = False
            t0 = time.time()
            while time.time() - t0 < 25:
                if fs.read(timeout=0.5) and fs.reconnects >= 1:
                    ok = True
                    break
            assert ok, "потік не відновився"
        finally:
            srv2.shutdown()
            srv2.server_close()
    finally:
        fs.release()


def test_framesource_unreachable_returns_false_fast():
    t0 = time.time()
    fs = FrameSource(_cfg("ip:127.0.0.1:9"))
    assert fs.open() is False
    assert time.time() - t0 < 20


def test_adb_missing_gives_clear_message(monkeypatch):
    monkeypatch.setattr(sources, "find_adb", lambda: None)
    ok, msg = sources.adb_forward(8080)
    assert not ok and "adb" in msg


def test_scan_report_runs(monkeypatch, capsys):
    monkeypatch.setattr(sources, "scan_usb", lambda n=8: [{"index": 0, "width": 640, "height": 480, "gray": False, "mean": 90.0}])
    monkeypatch.setattr(sources, "find_adb", lambda: None)
    assert sources.scan_report() == 0
    out = capsys.readouterr().out
    assert "--source 0" in out
