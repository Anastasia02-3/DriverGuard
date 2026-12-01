import numpy as np
import pytest

from driverguard.config import ThresholdCfg
from driverguard.detectors import BlinkDetector, HeadMonitor, PerclosCalculator, YawnDetector

TH = ThresholdCfg()


def feed(det, series, fps=30.0, t0=0.0):
    """series: список відкритостей. Повертає всі події."""
    out = []
    for i, o in enumerate(series):
        out += det.update(t0 + i / fps, o, True)
    return out


def blink_wave(dur, fps=30.0, depth=0.0, phase=0.37):
    """Неперервна форма кліпання (півперіод синуса), дискретизована з частотою fps."""
    n = int(np.ceil(dur * fps)) + 1
    ts = (np.arange(n) + phase) / fps
    ts = ts[ts < dur]
    return list(1.0 - (1.0 - depth) * np.sin(np.pi * ts / dur))


def test_normal_blink_detected_with_duration():
    d = BlinkDetector(TH)
    ev = feed(d, [1.0] * 10 + blink_wave(0.18) + [1.0] * 10)
    blinks = [e for e in ev if e.kind == "blink"]
    assert len(blinks) == 1
    assert 0.06 < blinks[0].data["dur"] < 0.25
    assert not blinks[0].data["long"]


@pytest.mark.parametrize("fps", [10, 15, 20, 30, 60])
def test_blink_detected_across_frame_rates(fps):
    d = BlinkDetector(TH)
    series = [1.0] * 5 + blink_wave(max(0.15, 2.5 / fps), fps) + [1.0] * 5   # при 10 к/с кліпання 150 мс недодискретизоване
    ev = feed(d, series, fps)
    assert sum(1 for e in ev if e.kind == "blink") == 1


def test_slow_blink_flagged_long():
    d = BlinkDetector(TH)
    ev = feed(d, [1.0] * 5 + [0.0] * 15 + [1.0] * 5)    # 0.5 с
    b = [e for e in ev if e.kind == "blink"]
    assert len(b) == 1 and b[0].data["long"] and not b[0].data["micro"]


def test_microsleep_fires_in_real_time_before_eyes_open():
    d = BlinkDetector(TH)
    ev = feed(d, [1.0] * 5 + [0.02] * 45 + [1.0] * 10)  # 1.5 с закриття
    kinds = [e.kind for e in ev]
    assert "microsleep" in kinds
    assert kinds.index("microsleep") < kinds.index("blink")
    t_ms = [e.t for e in ev if e.kind == "microsleep"][0]
    assert 5 / 30 + 0.6 < t_ms < 5 / 30 + 1.0


def test_sleep_event_after_two_seconds():
    d = BlinkDetector(TH)
    ev = feed(d, [1.0] * 5 + [0.0] * 90)
    assert any(e.kind == "sleep" for e in ev) and any(e.kind == "microsleep" for e in ev)


def test_noise_around_threshold_does_not_make_microsleep():
    rng = np.random.default_rng(3)
    d = BlinkDetector(TH)
    series = list(np.clip(0.55 + rng.normal(0, 0.15, 150), 0, 1))      # 5 с косоокості з шумом
    ev = feed(d, [1.0] * 5 + series + [1.0] * 5)
    assert not [e for e in ev if e.kind in ("microsleep", "sleep")]


def test_squint_not_counted_as_long_blink():
    d = BlinkDetector(TH)
    ev = feed(d, [1.0] * 5 + [0.45] * 60 + [1.0] * 5)   # тривала косоокість без глибокого закриття
    assert not [e for e in ev if e.kind in ("microsleep", "blink")]


def test_single_frame_noise_dip_not_a_blink():
    d = BlinkDetector(TH)
    ev = feed(d, [1.0] * 10 + [0.45] + [1.0] * 10)      # провал лише до 0.45 (не глибокий)
    assert not [e for e in ev if e.kind == "blink"]


def test_invalid_frames_reset_closure():
    d = BlinkDetector(TH)
    d.update(0.0, 1.0, True)
    d.update(0.1, 0.0, True)
    assert d.closed
    for i in range(1, 30):
        d.update(0.1 + i * 0.05, 1.0, False)
    assert not d.closed


def test_isolated_glare_spike_does_not_split_microsleep():
    d = BlinkDetector(TH)
    series = [1.0] * 5 + [0.0] * 15 + [0.9] + [0.0] * 25 + [1.0] * 5   # 1 кадр відблиску посеред закриття
    ev = feed(d, series)
    assert any(e.kind == "microsleep" for e in ev)


def test_perclos_matches_closed_fraction():
    p = PerclosCalculator(TH)
    t = 0.0
    for i in range(30 * 60):
        t = i / 30.0
        o = 0.0 if (i % 100) < 20 else 1.0        # 20 % часу закрито
        p.update(t, o, True)
    assert p.p80() == pytest.approx(0.20, abs=0.02)
    assert p.coverage_s == pytest.approx(60.0, abs=1.0)


def test_perclos_ignores_invalid_frames():
    p = PerclosCalculator(TH)
    for i in range(300):
        p.update(i / 30.0, 0.0, i % 2 == 0)       # половина кадрів недійсні
    assert p.p80() == pytest.approx(1.0)
    assert 4.0 < p.coverage_s < 6.0


def test_perclos_window_forgets_old_data():
    p = PerclosCalculator(TH)
    for i in range(30 * 30):
        p.update(i / 30.0, 0.0, True)
    for i in range(30 * 90):
        p.update(30 + i / 30.0, 1.0, True)
    assert p.p80() < 0.01


def test_yawn_requires_duration():
    y = YawnDetector(TH)
    short = [e for i in range(20) for e in y.update(i / 30.0, 0.9, True)]    # 0.67 с
    short += [e for i in range(20, 40) for e in y.update(i / 30.0, 0.05, True)]
    assert not short
    y = YawnDetector(TH)
    ev = [e for i in range(90) for e in y.update(i / 30.0, 0.9, True)]      # 3 с
    assert [e.kind for e in ev] == ["yawn"]


def test_yawn_not_double_counted_and_cooldown():
    y = YawnDetector(TH)
    ev = []
    for i in range(300):
        t = i / 30.0
        mar = 0.9 if i < 90 else (0.05 if i < 120 else (0.9 if i < 150 else 0.05))   # повторне відкриття на 1 с ще не позіхання
        ev += y.update(t, mar, True)
    assert len(ev) == 1


def test_yawn_threshold_adapts_to_baseline():
    y = YawnDetector(TH)
    y.set_baseline(0.25)
    assert y.open_thr == pytest.approx(0.63)


def test_talking_is_not_yawn():
    y = YawnDetector(TH)
    ev = [e for i in range(600) for e in y.update(i / 30.0, 0.12 + 0.1 * abs(np.sin(i / 3.0)), True)]
    assert not ev


def test_nod_with_closed_eyes_detected_live():
    h = HeadMonitor(TH)
    ev = []
    for i in range(60):
        ev += h.update(i / 30.0, 20.0, 0.0, 0.1, True)
    assert any(e.kind == "nod" for e in ev)


def test_glance_down_with_open_eyes_is_not_nod():
    h = HeadMonitor(TH)
    ev = []
    for i in range(120):
        t = i / 30.0
        dp = 18.0 if 10 <= i < 30 else 0.0       # 0.67 с, симетричний, очі відкриті
        ev += h.update(t, dp, 0.0, 0.9, True)
    assert not [e for e in ev if e.kind == "nod"]


def test_slow_drop_with_snap_up_is_nod():
    h = HeadMonitor(TH)
    ev = []
    series = list(np.linspace(0, 22, 40)) + [22] * 5 + list(np.linspace(22, 0, 4)) + [0] * 10
    for i, dp in enumerate(series):
        ev += h.update(i / 30.0, float(dp), 0.0, 0.7, True)
    assert any(e.kind == "nod" for e in ev)


def test_long_head_down_with_open_eyes_is_distraction():
    h = HeadMonitor(TH)
    ev = []
    for i in range(120):
        ev += h.update(i / 30.0, 25.0, 0.0, 0.95, True)
    assert any(e.kind == "head_down" for e in ev)
    assert h.state == "head_down"


def test_look_away_needs_duration():
    h = HeadMonitor(TH)
    ev = [e for i in range(30) for e in h.update(i / 30.0, 0.0, 45.0, 1.0, True)]     # 1 с: глянув у дзеркало
    assert not ev
    h = HeadMonitor(TH)
    ev = [e for i in range(120) for e in h.update(i / 30.0, 0.0, 45.0, 1.0, True)]    # 4 с (поріг 3 с)
    assert any(e.kind == "look_away" for e in ev)


def test_yawn_detector_recovers_after_face_lost_mid_yawn():
    from driverguard.detectors import YawnDetector
    from driverguard.config import Config
    y = YawnDetector(Config().thresholds)
    y.set_baseline(0.05)
    thr = y.open_thr
    t = 0.0
    for _ in range(10):                      # рот відкрився
        t += 0.1
        y.update(t, thr + 0.2, True)
    assert y.active
    for _ in range(20):                      # обличчя зникло на 2 с
        t += 0.1
        y.update(t, 0.0, False)
    assert not y.active                      # стан скинуто, нічого не зависло
    t += 5.0                                 # наступне повноцінне позіхання має зарахуватися
    evs = []
    for _ in range(25):
        t += 0.1
        evs += y.update(t, thr + 0.2, True)
    assert any(e.kind == "yawn" for e in evs)
