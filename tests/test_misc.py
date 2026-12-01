import json
import time
import urllib.request

import cv2
import numpy as np
import pytest

from driverguard import alerts as al
from driverguard.config import Config, load_config, save_config
from driverguard.core_types import EngineState, Event, Stage, UserProfile
from driverguard.fatigue import FatigueEngine
from driverguard.hud import Hud, describe_event
from driverguard.recorder import SessionRecorder
from driverguard.simulate import PROFILES, SyntheticDriver, draw_avatar, plan_demo
from driverguard.speed import SpeedReading
from driverguard.calibration import load_profile, save_profile


def test_config_roundtrip_and_unknown_keys(tmp_path):
    cfg = Config()
    cfg.thresholds.microsleep_s = 1.3
    cfg.fusion.stage_up = (20.0, 40.0, 60.0)
    p = tmp_path / "c.json"
    save_config(cfg, str(p))
    cfg2 = load_config(str(p))
    assert cfg2.thresholds.microsleep_s == 1.3 and cfg2.fusion.stage_up == (20.0, 40.0, 60.0)
    d = json.loads(p.read_text())
    d["bogus"] = 1
    d["camera"]["width"] = "not-a-number"
    d["camera"]["fps"] = "45"
    p.write_text(json.dumps(d))
    cfg3 = load_config(str(p))
    assert cfg3.camera.width == 1280 and cfg3.camera.fps == 45


def test_config_missing_or_corrupt_file_uses_defaults(tmp_path):
    assert load_config(str(tmp_path / "nope.json")).camera.fps == 30
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    assert load_config(str(bad)).camera.fps == 30


def test_profile_persistence(tmp_path):
    p = UserProfile(name="Іван Test", ear_open=0.22, ear_floor=0.05, calibrated=True)
    path = save_profile(p, tmp_path)
    assert path and path.exists()
    q = load_profile("Іван Test", tmp_path)
    assert q and q.ear_open == pytest.approx(0.22)
    assert load_profile("unknown", tmp_path) is None
    (tmp_path / "bad.json").write_text('{"ear_open": 9, "ear_floor": 5}')
    assert load_profile("bad", tmp_path) is None


def test_user_profile_openness_clamped():
    p = UserProfile(ear_open=0.3, ear_floor=0.06)
    assert p.openness(0.0) == 0.0 and p.openness(1.0) == 1.0
    assert p.openness(0.18) == pytest.approx(0.5)


def test_alert_manager_cooldown_and_priority():
    a = al.AlertManager(enabled=True, dry_run=True)
    assert a.trigger(2, "drowsy", now=100.0)
    assert not a.trigger(2, "drowsy", now=101.0)          # cooldown
    assert a.trigger(3, "critical", now=101.2)
    assert not a.trigger(2, "drowsy", now=102.0)          # нижчий рівень придушено після вищого
    assert a.trigger(2, "drowsy", now=110.0)
    assert not a.trigger(0, "none", now=200.0)
    time.sleep(0.5)
    assert a.play_count >= 2
    a.toggle_mute()
    assert not a.trigger(3, "critical", now=500.0)
    a.close()


def test_alert_hooks_called_even_when_muted():
    called = []
    a = al.AlertManager(enabled=True, dry_run=True)
    a.add_hook(lambda lvl, r: called.append((lvl, r)))
    a.muted = True
    a.trigger(3, "x", now=10.0)
    assert called == [(3, "x")]
    a.close()


@pytest.mark.parametrize("lang", ["uk", "en"])
def test_hud_renders_all_states_without_error(lang):
    cfg = Config()
    hud = Hud(cfg, lang)
    eng = FatigueEngine(cfg)
    drv = SyntheticDriver(PROFILES["european"], plan_demo(), fps=30, seed=11)
    frame = None
    n = 0
    stages = set()
    for obs in drv.stream(200.0):
        st = eng.update(obs, 70.0)
        n += 1
        if n % 45 == 0:
            frame = draw_avatar(640, 360, obs, obs.t)
            img = hud.render(frame, obs, st, SpeedReading(kmh=70.0, ok=True, source="sim", accel=0.5, trip_km=1.2, avg_kmh=60, max_kmh=90), {"fps": 30, "demo": True})
            assert img.shape == (720, 1280, 3) and img.dtype == np.uint8
            stages.add(int(st.stage))
    assert len(stages) >= 2
    # без кадру та без швидкості
    img = hud.render(None, None, EngineState(), SpeedReading(), {})
    assert img.shape == (720, 1280, 3)
    comp = hud.render_compact(np.zeros((360, 640, 3), np.uint8), EngineState(), SpeedReading())
    assert comp.shape == (360, 640, 3)


def test_hud_window_scaling_and_lang_toggle():
    cfg = Config()
    cfg.ui.window_w, cfg.ui.window_h = 960, 540
    hud = Hud(cfg, "uk")
    img = hud.render(None, None, EngineState(), SpeedReading(), {})
    assert img.shape == (540, 960, 3)
    assert hud.toggle_lang() in ("en", "uk")


def test_describe_event_known_and_unknown():
    for lang in ("uk", "en"):
        for k in ("yawn", "nod", "microsleep", "stage", "look_away", "face_lost", "calibrated"):
            assert describe_event(lang, Event(0, k, 1, {"dur": 1.2, "to": 2})) is not None
    assert describe_event("uk", Event(0, "blink", 0, {})) is None


def test_recorder_writes_files(tmp_path):
    rec = SessionRecorder(str(tmp_path), True, False, True)
    st = EngineState(t=1.0, stage=Stage.TIRED, score=40)
    rec.log_state(st, 55.0)
    rec.log_event(Event(1.0, "yawn", 1, {}))
    rec.log_event(Event(1.1, "blink", 0, {"long": False}))     # звичайні кліпання не пишемо
    rec.snapshot(np.zeros((10, 10, 3), np.uint8), "test")
    rec.close({"x": 1})
    assert (rec.dir / "metrics.csv").read_text().count("\n") == 2
    assert (rec.dir / "events.jsonl").read_text().count("\n") == 1
    assert json.loads((rec.dir / "summary.json").read_text())["x"] == 1
    assert list((rec.dir / "snapshots").glob("*.jpg"))


def test_recorder_survives_unwritable_dir():
    rec = SessionRecorder("/proc/definitely/not/writable", True, False, True)
    rec.log_state(EngineState(t=1.0), None)
    rec.close({})


def test_stream_hub_http_endpoints():
    from driverguard.server import StreamHub
    hub = StreamHub("127.0.0.1", 0)
    try:
        hub.status = {"stage_name": "ALERT", "score": 3.0, "speed_kmh": 50.0}
        hub.publish(np.zeros((90, 160, 3), np.uint8), force=True)
        base = f"http://127.0.0.1:{hub.port}"
        assert json.loads(urllib.request.urlopen(base + "/status", timeout=3).read())["score"] == 3.0
        assert urllib.request.urlopen(base + "/snapshot.jpg", timeout=3).read()[:2] == b"\xff\xd8"
        assert b"DriverGuard" in urllib.request.urlopen(base + "/", timeout=3).read()
        with pytest.raises(Exception):
            urllib.request.urlopen(base + "/nope", timeout=3)
    finally:
        hub.close()


def test_app_demo_runs_headless_end_to_end(tmp_path):
    from driverguard.app import App
    cfg = Config()
    cfg.output.headless = True
    cfg.output.record_dir = str(tmp_path)
    cfg.alerts.sound = False
    app = App(cfg, demo=True, selftest_frames=45)
    assert app.run() == 0
    assert app.frames >= 45
    runs = list(tmp_path.glob("*/summary.json"))
    assert runs and "totals" in json.loads(runs[0].read_text())


def test_app_returns_error_code_when_source_missing(tmp_path):
    from driverguard.app import App
    cfg = Config()
    cfg.output.headless = True
    cfg.output.record_dir = str(tmp_path)
    cfg.camera.source = str(tmp_path / "no_such_video.mp4")
    app = App(cfg)
    assert app.run() == 2


# ---------------------------------------------------------------- сигнал після відкриття очей, швидкість, тема
def test_alert_cancel_drops_pending_loud_alarms():
    a = al.AlertManager(enabled=True, dry_run=False)
    a._sys = "Other"          # без реального звуку
    a._player = None
    a._q.put_nowait((3, "critical"))
    a.cancel(3)
    assert a._q.empty()
    a._q.put_nowait((1, "critical_rest"))
    a.cancel(3)                # тихі нагадування лишаються
    assert not a._q.empty()
    a.close()


def test_alarm_stops_after_eyes_open_and_score_decays():
    from driverguard.config import Config
    from driverguard.fatigue import FatigueEngine
    from driverguard.simulate import PROFILES, SyntheticDriver, plan_alert
    cfg = Config()
    eng = FatigueEngine(cfg)
    drv = SyntheticDriver(PROFILES["european"], plan_alert(40), fps=30, seed=3)
    obs = None
    for o in drv.stream():
        eng.update(o, None)
        obs = o
        if eng.stats["max_score"] > 0 and eng.profile.calibrated and o.t > 15:
            break
    # імітуємо довге закриття очей, потім відкриття
    import copy
    t = obs.t
    closed = copy.copy(obs)
    closed.ear = 0.02
    st = None
    for _ in range(int(2.0 * 30)):
        t += 1 / 30
        closed = copy.copy(closed)
        closed.t = t
        st = eng.update(closed, None)
    assert st.alert_level == 3, "під час закриття очей тривога гучна"
    opened = copy.copy(obs)
    last3 = None
    levels = []
    for _ in range(int(8.0 * 30)):
        t += 1 / 30
        opened = copy.copy(opened)
        opened.t = t
        opened.ear = eng.profile.ear_open
        st = eng.update(opened, None)
        levels.append((t, st.alert_level))
        if st.alert_level >= 3:
            last3 = t
    t_open = levels[0][0]
    assert last3 is None or last3 - t_open < 3.6, "гучна тривога має зникнути за ≈3 с після відкриття очей"
    assert st.alert_level < 3


def test_default_speed_is_not_simulated_and_hud_shows_hint():
    from driverguard.config import Config
    from driverguard.speed import NoSpeed
    cfg = Config()
    assert cfg.speed.source == "none"
    hud = Hud(cfg)
    from driverguard.core_types import EngineState
    img = hud.render(None, None, EngineState(), NoSpeed().read(), {})
    assert img.shape[:2] == (cfg.ui.window_h, cfg.ui.window_w)


def test_hud_theme_toggle_changes_pixels_and_restores():
    from driverguard.config import Config
    from driverguard.core_types import EngineState
    from driverguard.speed import NoSpeed
    cfg = Config()
    cfg.ui.theme = "rose"
    hud = Hud(cfg)
    a = hud.render(None, None, EngineState(), NoSpeed().read(), {}).copy()
    assert hud.toggle_theme() == "dark"
    b = hud.render(None, None, EngineState(), NoSpeed().read(), {}).copy()
    assert hud.toggle_theme() == "rose"
    c = hud.render(None, None, EngineState(), NoSpeed().read(), {}).copy()
    assert not (a == b).all()
    assert np.abs(a.astype(int) - c.astype(int)).mean() < 1.0    # відрізняється лише годинник
    hud.set_theme("dark")      # не лишати глобальну палітру зміненою для інших тестів


# ---------------------------------------------------------------- чіткість тексту та українська мова
def _lap_var(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def test_hud_renders_to_any_window_size_and_keeps_aspect():
    hud = Hud(Config(), "uk")
    for size in ((1920, 1080), (1700, 900), (960, 540), (2560, 1440)):
        img = hud.render(None, None, EngineState(), SpeedReading(), {}, size=size)
        assert img.shape == (size[1], size[0], 3)


def test_hud_text_is_drawn_at_final_size_not_stretched():
    """Текст малюється вже в розмірі вікна: на 1920x1080 він різкіший за розтягнуту картинку 1280x720."""
    cfg = Config()
    hud = Hud(cfg, "uk")
    st = EngineState()
    sharp = hud.render(None, None, st, SpeedReading(), {}, size=(1920, 1080))
    small = hud.render(None, None, st, SpeedReading(), {}, size=(1280, 720))
    stretched = cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    # права колонка з текстом: метрики, швидкість, індекс
    roi = (slice(150, 1080), slice(1250, 1920))
    assert _lap_var(sharp[roi]) > 1.15 * _lap_var(stretched[roi])


def test_uk_interface_has_no_english_words():
    import re
    from driverguard.i18n import STRINGS
    allowed = {"speed_hint"}        # приклад команди запуску
    for key, val in STRINGS["uk"].items():
        if key in allowed:
            continue
        words = re.findall(r"[A-Za-z]{3,}", val)
        assert not words, f"{key}: {words}"


def test_source_and_quality_names_are_translated():
    hud = Hud(Config(), "uk")
    assert hud._source_name("gps") == "Навігатор"
    assert hud._source_name("nmea-net") == "Телефон"
    assert hud._source_name("obd2") == "Діагностика авто"
    assert hud._source_name("unknown-src") == "UNKNOWN-SRC"
    assert hud._quality_text("OK") == "добра"
    assert hud._quality_text("IR,LOW-LIGHT") == "інфрачервона, темно"
    hud.set_lang("en")
    assert hud._quality_text("OK") == "OK"


def test_hud_text_fits_inside_panels_uk():
    """Підписи зі зміною розміру не виходять за межі панелі (немає тексту поза x=1264)."""
    hud = Hud(Config(), "uk")
    t = hud.text
    for s in ("Швидкість не підключена", "Запуск з навігатором:", "--speed gps:COM5"):
        size = t.fit(s, 14, 190, True)
        assert size >= 12
        assert t.width(s, size, True) <= 190 + 1 or size == 12


def test_app_view_size_falls_back_to_config():
    from driverguard.app import App
    app = App(Config(), demo=True)
    app.window_ok = False
    assert app._view_size() == (app.cfg.ui.window_w, app.cfg.ui.window_h)


def test_synth_sound_all_levels_valid_and_louder_with_level():
    import io
    import wave
    import numpy as np
    rms = []
    for lvl in (1, 2, 3):
        raw = al.synth_sound(lvl)
        w = wave.open(io.BytesIO(raw))
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == al.RATE
        d = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float)
        assert 0.5 < len(d) / al.RATE < 3.0 and np.abs(d).max() < 32767
        rms.append(np.sqrt((d ** 2).mean()))
    assert rms[0] < rms[1] < rms[2]


def test_higher_alert_preempts_lower_sound():
    a = al.AlertManager(enabled=True, dry_run=True)
    a._playing = 2
    assert a.trigger(3, "microsleep", now=100.0)
    assert a._aborted(2) and not a._aborted(3)
    a.close()


def test_hud_panels_refresh_rate_and_video_text_every_frame():
    from driverguard.config import Config
    from driverguard.core_types import EngineState
    from driverguard.hud import Hud
    from driverguard.speed import SpeedReading
    hud = Hud(Config(), "uk")
    hud.panel_refresh_s = 5.0                                  # панелі майже не оновлюються
    a = hud.render(None, None, EngineState(t=1.0, score=5.0, calibrated=True, face=True), SpeedReading(), {})
    b = hud.render(None, None, EngineState(t=1.1, score=95.0, calibrated=True, face=True), SpeedReading(), {})
    gauge = (slice(150, 330), slice(880, 1220))               # ділянка індексу втоми
    assert np.array_equal(a[gauge], b[gauge])                 # індекс ще не перемальовано (кеш)
    # тривога (у ділянці відео) малюється щокадру, навіть із кешованими панелями
    c = hud.render(None, None, EngineState(t=1.2, score=95.0, calibrated=True, face=True, alert_level=3,
                                           alert_reason="microsleep"), SpeedReading(), {})
    video = (slice(110, 170), slice(30, 800))
    assert not np.array_equal(b[video], c[video])
    hud.panel_refresh_s = 0.0                                  # щокадру, тому індекс одразу змінюється
    d = hud.render(None, None, EngineState(t=1.3, score=95.0, calibrated=True, face=True), SpeedReading(), {})
    assert not np.array_equal(a[gauge], d[gauge])
