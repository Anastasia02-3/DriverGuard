"""Підключення камер: вибір бекенду й камери, підказки, майстер підключення, автознижування 4K.

Справжніх камер у середовищі тестів нема, тому використовується імітація cv2.VideoCapture:
перевіряється ЛОГІКА вибору та підказок, а не робота з конкретною камерою."""
import cv2
import numpy as np
import pytest

from driverguard import camera_setup, sources
from driverguard.capture import FrameSource
from driverguard.config import CameraCfg, load_config


class FakeCap:
    """Імітація камери: віддає кадр запитаної ширини, але не більше max_w; gray і dark задають, яким буде кадр."""
    opened = []
    released = []

    def __init__(self, max_w=1920, gray=False, dark=False, tag=""):
        self.max_w, self.gray, self.dark, self.tag = max_w, gray, dark, tag
        self.w, self.h = 640, 480
        FakeCap.opened.append(tag)

    def isOpened(self):  # noqa: N802
        return True

    def set(self, prop, val):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.w = int(val)
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.h = int(val)
        return True

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        w = min(self.w, self.max_w)
        h = int(w * 9 / 16)
        if self.dark:
            fr = np.zeros((h, w, 3), np.uint8)
        elif self.gray:
            fr = np.full((h, w, 3), 120, np.uint8)
        else:
            fr = np.zeros((h, w, 3), np.uint8)
            fr[..., 0], fr[..., 1], fr[..., 2] = 60, 120, 200
        return True, fr

    def release(self):
        FakeCap.released.append(self.tag)


@pytest.fixture(autouse=True)
def _reset():
    FakeCap.opened, FakeCap.released = [], []


def _patch_cams(monkeypatch, per_backend=None, per_index=None, backends=(("A", 1), ("B", 2))):
    """per_backend: {be: kwargs} для open_usb; per_index: {idx: kwargs} для open_best_usb."""
    monkeypatch.setattr(sources, "usb_backends", lambda: list(backends))

    def vc(idx, be=0):
        kw = {}
        if per_index is not None:
            if idx not in per_index:
                return _Closed()
            kw = dict(per_index[idx])
        if per_backend is not None:
            kw.update(per_backend[be])
        kw.setdefault("tag", f"{idx}/{be}")
        return FakeCap(**kw)
    monkeypatch.setattr(cv2, "VideoCapture", vc)


class _Closed:
    def isOpened(self):  # noqa: N802
        return False

    def release(self):
        pass


# ----------------------------------------------------------------------------- бекенди
def test_open_usb_tries_other_backend_for_4k(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {"max_w": 1280}, 2: {"max_w": 3840}})
    info = {}
    cap = sources.open_usb(0, 3840, 2160, 30, info=info)
    assert cap is not None
    assert info["backend"] == "B" and info["width"] == 3840
    ok, fr = cap.read()
    assert fr.shape[1] == 3840
    assert "0/1" in FakeCap.released            # невдалий бекенд закрито


def test_open_usb_keeps_best_when_none_gives_4k(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {"max_w": 1280}, 2: {"max_w": 1920}})
    info = {}
    sources.open_usb(0, 3840, 2160, 30, info=info)
    assert info["backend"] == "B" and info["width"] == 1920


def test_open_usb_normal_resolution_uses_first_backend(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {"max_w": 1280}, 2: {"max_w": 3840}})
    info = {}
    sources.open_usb(0, 1280, 720, 30, info=info)
    assert info["backend"] == "A"
    assert FakeCap.opened == ["0/1"]              # другий бекенд не чіпали


def test_open_usb_none_when_closed(monkeypatch):
    monkeypatch.setattr(sources, "usb_backends", lambda: [("A", 1)])
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: _Closed())
    assert sources.open_usb(0, 1280, 720, 30) is None


def test_set_mode_order_toggle():
    calls = []

    class C:
        def set(self, p, v):
            calls.append(p)
            return True
    sources._set_mode(C(), 1920, 1080, 30, fourcc_first=True)
    assert calls[0] == cv2.CAP_PROP_FOURCC
    calls.clear()
    sources._set_mode(C(), 1920, 1080, 30, fourcc_first=False)
    assert calls[0] == cv2.CAP_PROP_FRAME_WIDTH and calls[2] == cv2.CAP_PROP_FOURCC


# ----------------------------------------------------------------------------- автовибір камери
def test_auto_prefers_colour_over_infrared(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {}, 2: {}},
                per_index={0: {"max_w": 1280, "gray": True}, 1: {"max_w": 1280}})
    cap, idx, info = sources.open_best_usb(1280, 720, 30, max_index=3)
    assert idx == 1 and not info["gray"]


def test_auto_skips_black_virtual_camera(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {}, 2: {}},
                per_index={0: {"max_w": 1920, "dark": True}, 1: {"max_w": 1280}})
    cap, idx, info = sources.open_best_usb(1280, 720, 30, max_index=3)
    assert idx == 1


def test_auto_picks_highest_resolution_for_4k(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {}, 2: {}},
                per_index={0: {"max_w": 1280}, 1: {"max_w": 3840}})
    cap, idx, info = sources.open_best_usb(3840, 2160, 30, max_index=3)
    assert idx == 1 and info["width"] == 3840


def test_auto_stops_at_first_good_camera(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {}, 2: {}},
                per_index={0: {"max_w": 1920}, 1: {"max_w": 1920}})
    cap, idx, info = sources.open_best_usb(1280, 720, 30, max_index=3)
    assert idx == 0
    assert not any(t.startswith("1/") for t in FakeCap.opened)


def test_auto_no_cameras(monkeypatch):
    _patch_cams(monkeypatch, per_backend={1: {}, 2: {}}, per_index={})
    assert sources.open_best_usb(1280, 720, 30, max_index=4) is None


def test_framesource_auto_uses_best_and_reconnects_same_camera(monkeypatch):
    cap = FakeCap(max_w=1920, tag="x")
    info = {"width": 1920, "height": 1080, "backend": "B"}
    monkeypatch.setattr(sources, "open_best_usb", lambda w, h, f: (cap, 2, info))
    fs = FrameSource(CameraCfg(source="auto"))
    try:
        assert fs.open() is True
        assert fs.name == "USB-камера 2"
        assert fs._cands and fs._cands[0].kind == "index" and fs._cands[0].target == 2
        assert fs.read(timeout=2.0) is not None
    finally:
        fs.release()


def test_framesource_auto_fails_without_camera(monkeypatch):
    monkeypatch.setattr(sources, "open_best_usb", lambda w, h, f: None)
    assert FrameSource(CameraCfg(source="auto")).open() is False


# ----------------------------------------------------------------------------- підказки
def test_diagnose_no_cameras_has_clear_steps():
    tips = "\n".join(sources.diagnose([], 3840, None))
    assert "USB 3.0" in tips and "Диспетчер пристроїв" in tips and "run_demo.bat" in tips


def test_diagnose_privacy_first():
    tips = sources.diagnose([], 1280, (False, "Класичним застосункам заборонено доступ до камери"))
    assert "Конфіденційність" in tips[0]


def test_diagnose_infrared_only():
    tips = sources.diagnose([{"gray": True, "width": 640}], 1280, None)
    assert len(tips) == 1 and "інфрачервона" in tips[0]


def test_diagnose_4k_shortfall_and_ok():
    short = "\n".join(sources.diagnose([{"gray": False, "width": 1920}], 3840, None))
    assert "USB 2.0" in short and "3840" in short
    assert sources.diagnose([{"gray": False, "width": 3840}], 3840, None) == []
    assert sources.diagnose([{"gray": False, "width": 1280}], 1280, None) == []


def test_windows_privacy_deny_detected(monkeypatch):
    monkeypatch.setattr(sources.platform, "system", lambda: "Windows")
    vals = {("HKLM", sources._PRIVACY_BASE): "Allow", ("HKCU", sources._PRIVACY_BASE): "Allow",
            ("HKCU", sources._PRIVACY_BASE + r"\NonPackaged"): "Deny"}
    monkeypatch.setattr(sources, "_reg_value", lambda h, p: vals.get((h, p)))
    ok, why = sources.windows_camera_privacy()
    assert ok is False and "Класичним" in why


def test_windows_privacy_allowed_unknown_and_other_os(monkeypatch):
    monkeypatch.setattr(sources.platform, "system", lambda: "Windows")
    monkeypatch.setattr(sources, "_reg_value", lambda h, p: "Allow")
    assert sources.windows_camera_privacy()[0] is True
    monkeypatch.setattr(sources, "_reg_value", lambda h, p: None)
    assert sources.windows_camera_privacy()[0] is None
    monkeypatch.setattr(sources.platform, "system", lambda: "Linux")
    assert sources.windows_camera_privacy() == (None, "")


def test_windows_camera_names_parsed(monkeypatch):
    monkeypatch.setattr(sources.platform, "system", lambda: "Windows")
    monkeypatch.setattr(sources, "_run", lambda cmd, timeout=8.0: (0, "Logitech BRIO\r\nIntegrated Camera\r\nLogitech BRIO\r\n"))
    assert sources.windows_camera_names() == ["Logitech BRIO", "Integrated Camera"]
    monkeypatch.setattr(sources, "_run", lambda cmd, timeout=8.0: (1, "помилка"))
    assert sources.windows_camera_names() == []
    monkeypatch.setattr(sources.platform, "system", lambda: "Linux")
    assert sources.windows_camera_names() == []


# ----------------------------------------------------------------------------- автознижування 4K
def _feed(fs, cap, seconds, per_second, width=3840):
    n = int(seconds * per_second)
    for i in range(n + 1):
        fs._watch_rate(cap, width, 100.0 + i / per_second)


def test_slow_4k_steps_down():
    fs = FrameSource(CameraCfg())
    cap = FakeCap(max_w=1920)
    _feed(fs, cap, 9, 5)
    assert fs._rate_done and fs.downshifted == (1920, 1080)


def test_fast_4k_stays():
    fs = FrameSource(CameraCfg())
    _feed(fs, FakeCap(max_w=3840), 9, 30)
    assert fs._rate_done and fs.downshifted is None


def test_slow_but_not_4k_unchanged():
    fs = FrameSource(CameraCfg())
    _feed(fs, FakeCap(max_w=1920), 9, 5, width=1920)
    assert fs.downshifted is None


# ----------------------------------------------------------------------------- майстер
def _wizard_env(monkeypatch, width=3840, rate_ok=True, cams=None):
    cams = cams if cams is not None else [
        {"index": 0, "width": 1280, "height": 720, "gray": True, "mean": 90.0},
        {"index": 1, "width": 1280, "height": 720, "gray": False, "mean": 100.0}]
    monkeypatch.setattr(sources, "windows_camera_names", lambda: ["Logitech BRIO"])
    monkeypatch.setattr(sources, "windows_camera_privacy", lambda: (True, ""))
    monkeypatch.setattr(sources, "scan_usb", lambda n=8: [dict(c) for c in cams])
    monkeypatch.setattr(sources, "probe_resolutions",
                        lambda idx: [(width, int(width * 9 / 16)), (1920, 1080)] if idx == 1 else [(1280, 720)])

    def open_usb(idx, w, h, fps, tries=15, info=None):
        if info is not None:
            info.update(backend="MSMF", width=width, height=int(width * 9 / 16), gray=False, mean=100.0)
        return FakeCap(max_w=width)
    monkeypatch.setattr(sources, "open_usb", open_usb)
    monkeypatch.setattr(camera_setup, "_measure", lambda cap, s: (30.0 if rate_ok else 7.0, np.zeros((90, 160, 3), np.uint8)))


def test_wizard_success_4k_saves_camera(monkeypatch, tmp_path):
    _wizard_env(monkeypatch)
    cfgp = tmp_path / "config.json"
    lines = []
    code = camera_setup.run(str(cfgp), preview=False, test_seconds=0.1, out=lines.append)
    text = "\n".join(lines)
    assert code == 0
    assert "Обрано камеру 1" in text and "run_4k.bat" in text
    assert load_config(str(cfgp)).camera.source == "1"


def test_wizard_slow_4k_gives_advice(monkeypatch, tmp_path):
    _wizard_env(monkeypatch, rate_ok=False)
    lines = []
    code = camera_setup.run(str(tmp_path / "c.json"), preview=False, out=lines.append)
    text = "\n".join(lines)
    assert code == 0 and "USB 3.0" in text and "run_gui.bat" in text


def test_wizard_hd_camera_points_to_run_gui(monkeypatch, tmp_path):
    _wizard_env(monkeypatch, width=1280)
    lines = []
    code = camera_setup.run(str(tmp_path / "c.json"), preview=False, out=lines.append)
    text = "\n".join(lines)
    assert code == 0 and "run_gui.bat" in text and "USB 2.0" in text


def test_wizard_no_camera(monkeypatch, tmp_path):
    _wizard_env(monkeypatch, cams=[])
    monkeypatch.setattr(sources, "scan_usb", lambda n=8: [])
    lines = []
    code = camera_setup.run(str(tmp_path / "c.json"), preview=False, out=lines.append)
    text = "\n".join(lines)
    assert code == 1 and "Жодної камери" in text and "Диспетчер пристроїв" in text
    assert not (tmp_path / "c.json").exists()


def test_wizard_camera_cannot_open(monkeypatch, tmp_path):
    _wizard_env(monkeypatch)
    monkeypatch.setattr(sources, "open_usb", lambda *a, **k: None)
    lines = []
    assert camera_setup.run(str(tmp_path / "c.json"), preview=False, out=lines.append) == 1
    assert any("Zoom" in x for x in lines)


def test_main_has_connect_flag():
    import main
    ns = main.build_parser().parse_args(["--connect-camera", "--no-preview"])
    assert ns.connect_camera and ns.no_preview


# ----------------------------------------------------------------------------- розмір обличчя в пікселях
def test_hud_shows_face_size_px():
    from driverguard.config import Config
    from driverguard.fatigue import FatigueEngine
    from driverguard.hud import Hud
    from driverguard.simulate import PROFILES, SyntheticDriver, draw_avatar, plan_alert
    cfg = Config()
    hud, eng = Hud(cfg), FatigueEngine(cfg)
    st = o = None
    for o in SyntheticDriver(PROFILES["european"], plan_alert(2), fps=30, seed=1).stream():
        st = eng.update(o, 50.0)
    a = hud.render(draw_avatar(640, 360, o, 0), o, st, __import__("driverguard.speed", fromlist=["x"]).SimulatedSpeed().read(),
                   {"fps": 30.0, "res": "4K", "face_px": 0})
    b = hud.render(draw_avatar(640, 360, o, 0), o, st, __import__("driverguard.speed", fromlist=["x"]).SimulatedSpeed().read(),
                   {"fps": 30.0, "res": "4K", "face_px": 312})
    assert a.shape == b.shape and (a != b).any()          # підпис "обличчя 312 px" з'явився у верхньому рядку
    from driverguard.i18n import tr
    assert tr("uk", "face_px") == "обличчя" and tr("en", "face_px") == "face"
