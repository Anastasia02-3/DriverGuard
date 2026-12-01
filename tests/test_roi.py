"""4K / 1080p: розпізнавання роздільності, вирізка обличчя, перерахунок координат, пошук малого обличчя."""
import json

import cv2
import numpy as np
import pytest

from driverguard import sources
from driverguard.config import Config
from driverguard.dsp import ImageEnhancer
from driverguard.hud import Hud
from driverguard.models import load_model_bytes
from driverguard.roi import FaceRoi
from driverguard.simulate import PROFILES, SyntheticDriver, draw_avatar, plan_demo
from driverguard.tracker import FaceTracker


# ----------------------------------------------------------------- назви роздільностей
def test_parse_resolution_names_and_sizes():
    assert sources.parse_resolution("4k") == (3840, 2160)
    assert sources.parse_resolution("4K") == (3840, 2160)
    assert sources.parse_resolution("UHD") == (3840, 2160)
    assert sources.parse_resolution("1440p") == (2560, 1440)
    assert sources.parse_resolution("1080p") == (1920, 1080)
    assert sources.parse_resolution("2560x1440") == (2560, 1440)
    assert sources.parse_resolution("1920 × 1080") == (1920, 1080)
    for bad in ("", "8k", "abc", "10x10", "1920x"):
        with pytest.raises(ValueError):
            sources.parse_resolution(bad)


def test_res_label():
    assert sources.res_label(3840, 2160) == "4K"
    assert sources.res_label(2560, 1440) == "2K"
    assert sources.res_label(1920, 1080) == "Full HD"
    assert sources.res_label(1280, 720) == "HD"
    assert sources.res_label(640, 480) == "640×480"


def test_cli_res_and_4k_flags(tmp_path):
    import main as m
    src = tmp_path / "in.json"
    src.write_text("{}", encoding="utf-8")
    for flags in (["--4k"], ["--res", "4k"], ["--width", "3840", "--height", "2160"]):
        out = tmp_path / "out.json"
        assert m.main(flags + ["--config", str(src), "--save-config", str(out)]) == 0
        cam = json.loads(out.read_text(encoding="utf-8"))["camera"]
        assert (cam["width"], cam["height"]) == (3840, 2160)
    assert m.main(["--res", "9k", "--config", str(src), "--save-config", str(tmp_path / "x.json")]) == 2


# ----------------------------------------------------------------- геометрія вирізки
def test_crop_rect_always_inside_frame():
    roi = FaceRoi(Config().processing, b"")
    for cx, cy, side in ((50, 50, 700), (3800, 2100, 900), (1920, 1080, 5000), (10, 2150, 300)):
        roi.box = (cx, cy, side)
        x0, y0, s = roi.crop_rect((3840, 2160))
        assert 0 <= x0 and 0 <= y0 and x0 + s <= 3840 and y0 + s <= 2160 and s > 0


def test_roi_wanted_only_for_big_frames():
    roi = FaceRoi(Config().processing, b"")
    assert roi.wanted(np.zeros((2160, 3840, 3), np.uint8))
    assert roi.wanted(np.zeros((1080, 1920, 3), np.uint8))
    assert not roi.wanted(np.zeros((720, 1280, 3), np.uint8))
    roi.cfg.roi_enable = False
    assert not roi.wanted(np.zeros((2160, 3840, 3), np.uint8))


# ----------------------------------------------------------------- з реальною нейромережею
@pytest.fixture(scope="module")
def model():
    return load_model_bytes()[0]


@pytest.fixture(scope="module")
def sample_obs():
    drv = SyntheticDriver(PROFILES["european"], plan_demo(), fps=30, seed=5)
    return [o for i, o in enumerate(drv.stream(60.0)) if i % 20 == 0 and o.face][:6]


def _frame_4k(o, scale):
    W, H = 3840, 2160
    frame = np.full((H, W, 3), (46, 50, 56), np.uint8)
    aw, ah = int(W * scale), int(H * scale)
    av = cv2.resize(draw_avatar(aw // 2, ah // 2, o, o.t), (aw, ah), interpolation=cv2.INTER_CUBIC)
    frame[(H - ah) // 2:(H - ah) // 2 + ah, (W - aw) // 2:(W - aw) // 2 + aw] = av
    return frame


def test_tracker_remap_equals_shifted_points(model):
    """Вирізка, що збігається з частиною кадру, дає ті самі орієнтири, зсунуті у координати кадру."""
    cfg = Config()
    o = SyntheticDriver(PROFILES["european"], plan_demo(), fps=30, seed=5).step()
    av = draw_avatar(640, 360, o, 0.0)
    a = FaceTracker(cfg.processing, model).process(av, 1.0)
    big = np.zeros((720, 1280, 3), np.uint8)
    big[100:460, 200:840] = av
    b = FaceTracker(cfg.processing, model).process(av, 1.0, remap=(200.0, 100.0, 1.0, 1280, 720))
    assert a.face and b.face and b.roi and b.frame_wh == (1280, 720)
    assert np.allclose(b.pts[:, 0], a.pts[:, 0] + 200, atol=0.01)
    assert np.allclose(b.pts[:, 1], a.pts[:, 1] + 100, atol=0.01)
    assert b.ear == pytest.approx(a.ear, abs=1e-6)          # EAR не залежить від зсуву


def test_small_face_in_4k_found_only_with_roi(model, sample_obs):
    """Обличчя займає 1/4 кадру 4K: у стисненому кадрі його не видно, а з вирізкою знаходиться."""
    cfg = Config()
    enh = ImageEnhancer("off")
    tr_plain = FaceTracker(cfg.processing, model)
    tr_roi = FaceTracker(cfg.processing, model)
    roi = FaceRoi(cfg.processing, model)
    plain_hits = roi_hits = used_roi = 0
    for k, o in enumerate(sample_obs):
        full = _frame_4k(o, 0.25)
        proc = cv2.resize(full, (640, 360), interpolation=cv2.INTER_AREA)
        plain_hits += tr_plain.process(proc, k * 0.5).face
        ob = roi.analyze(full, proc, k * 0.5, None, enh, tr_roi)
        if ob.face:
            roi_hits += 1
            used_roi += int(ob.roi)
            assert ob.frame_wh == (640, 360) and ob.src_wh == (3840, 2160)
            # орієнтири лежать усередині кадру обробки
            assert ob.pts[:, 0].min() >= -5 and ob.pts[:, 0].max() <= 645
            assert ob.pts[:, 1].min() >= -5 and ob.pts[:, 1].max() <= 365
    assert plain_hits == 0
    assert roi_hits >= len(sample_obs) - 1
    assert used_roi >= len(sample_obs) - 1
    roi.close()


def test_big_face_skips_roi(model, sample_obs):
    cfg = Config()
    enh = ImageEnhancer("off")
    tr = FaceTracker(cfg.processing, model)
    roi = FaceRoi(cfg.processing, model)
    for k, o in enumerate(sample_obs[:3]):
        full = _frame_4k(o, 1.0)
        proc = cv2.resize(full, (640, 360), interpolation=cv2.INTER_AREA)
        ob = roi.analyze(full, proc, k * 0.5, None, enh, tr)
        assert ob.face and not ob.roi            # велике обличчя: звичайний шлях, без зайвих витрат
    roi.close()


def test_app_analyze_uses_roi_for_4k_only(model, sample_obs):
    from driverguard.app import App
    app = App(Config(), demo=False)
    app.tracker = FaceTracker(app.cfg.processing, model)
    app.roi = FaceRoi(app.cfg.processing, model)
    hits = 0
    for k, o in enumerate(sample_obs[:4]):
        full = _frame_4k(o, 0.25)
        proc = app._prepare(full)
        ob = app._analyze(full, proc, k * 0.5)
        hits += int(ob.face and ob.roi)
        assert ob.quality is not None
    assert hits >= 3
    # 720p: вирізка не вмикається
    f720 = draw_avatar(1280, 720, sample_obs[0], 0.0)
    ob = app._analyze(f720, app._prepare(f720), 99.0)
    assert ob.face and not ob.roi
    app.roi.close()


# ----------------------------------------------------------------- інтерфейс: чітке відео
def test_hud_video_is_drawn_at_final_size():
    """Відео малюється у розмірі вікна: смуги у кадрі лишаються різкими, а не розтягнутими з 800x450."""
    from driverguard.core_types import EngineState
    from driverguard.speed import SpeedReading
    cfg = Config()
    hud = Hud(cfg, "uk")
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, ::2] = 255                                    # вертикальні смуги в 1 px
    st = EngineState()
    direct = hud.render(frame, None, st, SpeedReading(), {}, size=(1920, 1080))
    small = hud.render(frame, None, st, SpeedReading(), {}, size=(1280, 720))
    stretched = cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    roi = (slice(200, 700), slice(60, 1000))
    lap = lambda im: float(cv2.Laplacian(cv2.cvtColor(im[roi], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert lap(direct) > 1.5 * lap(stretched)


def test_hud_shows_resolution_and_roi_tag():
    from driverguard.core_types import EngineState
    from driverguard.speed import SpeedReading
    from driverguard.tracker import Observation
    hud = Hud(Config(), "uk")
    ob = Observation(t=0.0, face=False, roi=True)
    hud.render(np.zeros((360, 640, 3), np.uint8), ob, EngineState(), SpeedReading(), {"res": "4K", "fps": 20})
    texts = [c[2] for c in hud.text.cmds]
    assert any("4K" in t for t in texts)
    assert any("вирізка" in t for t in texts)
