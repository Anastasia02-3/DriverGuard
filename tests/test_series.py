"""Ряди кліпання: інтервал, тривалість відкритих очей, тренд, патерн (норма / сухість / втома / рідке)."""
import copy
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from driverguard.config import Config
from driverguard.core_types import EngineState, Event
from driverguard.fatigue import FatigueEngine
from driverguard.recorder import SessionRecorder
from driverguard.series import (DRY, FATIGUE, NONE, NORMAL, RARE, BlinkRec, BlinkSeries, reconstruct_openness)
from driverguard.simulate import PROFILES, SyntheticDriver, plan_alert, plan_progressive

ROOT = Path(__file__).resolve().parent.parent
R0, D0 = 17.0, 0.12


def feed(period: float, dur: float, total: float = 150.0, grow: float = 0.0):
    """Серія кліпань із постійним періодом; grow це приріст тривалості на кожне кліпання."""
    s = BlinkSeries()
    t, d, last = 5.0, dur, None
    while t < total:
        s.add(t, d, 0.05)
        last = s.classify(t + d, R0, D0, 0.02)
        t += period
        d += grow
    # додаткові секунди без кліпань не потрібні: оцінюємо на момент останнього кліпання
    return s, last


def test_series_intervals_and_open_durations():
    recs = [BlinkRec(1.0, 0.2), BlinkRec(4.0, 0.1), BlinkRec(9.0, 0.3)]
    ti, ibi = BlinkSeries.intervals_of(recs)
    assert list(ibi) == pytest.approx([3.0, 5.0]) and list(ti) == [4.0, 9.0]
    to, opn = BlinkSeries.open_of(recs)
    assert list(opn) == pytest.approx([2.8, 4.9])      # 4.0-(1.0+0.2), 9.0-(4.0+0.1)
    tc, cl = BlinkSeries.closures_of(recs)
    assert list(cl) == pytest.approx([0.2, 0.1, 0.3])
    assert BlinkSeries.intervals_of(recs[:1])[0].size == 0


def test_series_ignores_duplicates_and_keeps_window():
    s = BlinkSeries(keep_s=100.0)
    s.add(1.0, 0.1)
    s.add(1.0, 0.1)           # дубль
    s.add(0.5, 0.1)           # порушений порядок
    assert len(s) == 1
    s.add(200.0, 0.1)         # старе вилучається
    assert len(s) == 1


def test_pattern_needs_data():
    s = BlinkSeries()
    s.add(1.0, 0.1)
    assert s.classify(10.0, R0, D0).pattern == NONE


def test_pattern_normal():
    s, info = feed(period=3.5, dur=0.12)
    assert info.pattern == NORMAL
    assert info.rate == pytest.approx(17.0, abs=3.0)
    assert info.ibi_med == pytest.approx(3.5, abs=0.2)
    assert info.open_med == pytest.approx(3.38, abs=0.2)


def test_pattern_dry_is_frequent_but_short():
    s, info = feed(period=1.5, dur=0.09)
    assert info.pattern == DRY
    assert info.rate > 1.5 * R0


def test_pattern_fatigue_long_blinks():
    s, info = feed(period=3.5, dur=0.55)
    assert info.pattern == FATIGUE


def test_pattern_frequent_and_long_is_fatigue_not_dry():
    s, info = feed(period=1.8, dur=0.45)
    assert info.pattern == FATIGUE


def test_pattern_rare():
    s, info = feed(period=9.0, dur=0.12)
    assert info.pattern == RARE


def test_pattern_high_perclos_is_fatigue():
    s = BlinkSeries()
    t = 5.0
    while t < 120.0:
        s.add(t, 0.09)
        info = s.classify(t + 0.1, R0, D0, 0.2)
        t += 1.5
    assert info.pattern == FATIGUE


def test_trends_show_growing_blinks():
    s, info = feed(period=3.5, dur=0.10, total=300.0, grow=0.004)
    assert info.trend_ready
    assert info.dur_trend > 20.0            # мс за хвилину: кліпання довшає
    assert info.pattern == FATIGUE


def test_trend_not_ready_early():
    s, info = feed(period=3.5, dur=0.12, total=45.0)
    assert not info.trend_ready


def test_dry_hysteresis_needs_hold_time():
    s = BlinkSeries(hold_s=8.0)
    t = 5.0
    while t < 70.0:                        # спочатку норма
        s.add(t, 0.12)
        s.classify(t + 0.12, R0, D0, 0.02)
        t += 3.5
    assert s.pattern == NORMAL
    # різкий стрибок частоти: у вікні 60 с ще мало "сухих" кліпань, патерн не мусить блимати
    for k in range(4):
        s.add(t, 0.09)
        s.classify(t + 0.1, R0, D0, 0.02)
        t += 1.2
    assert s.pattern == NORMAL


def test_rate_series_and_reconstruct_wave():
    recs = [BlinkRec(10.0 + 2.0 * i, 0.2, 0.1) for i in range(20)]
    t, r = BlinkSeries.rate_series_of(recs, 50.0, 20.0, 5.0, 0.0)
    assert r.max() == pytest.approx(30.0, abs=3.1)      # 1 кліпання на 2 с = 30/хв
    tw, yw = reconstruct_openness(recs, 0.0, 50.0, 30.0)
    assert yw.max() == pytest.approx(1.0) and yw.min() < 0.2
    dips = int(np.count_nonzero((yw[1:] < 0.9) & (yw[:-1] >= 0.9)))
    assert dips == 20


# ---------------------------------------------------------------- рушій (синтетичний водій)
def _run(plan, switch=None, dur=420.0, seed=5):
    model = copy.deepcopy(PROFILES["european"])
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(model, plan, fps=30.0, seed=seed)
    pats, mx, feats_rate = [], 0.0, []
    for obs in drv.stream(dur):
        if switch and obs.t >= switch[0]:
            drv.m.blink_rate, drv.m.blink_dur = switch[1], switch[2]
        st = eng.update(obs, 80.0)
        if st.calibrated:
            pats.append(st.blink_pattern)
            mx = max(mx, st.score)
            feats_rate.append((st.blink_pattern, st.features.get("rate", 0.0)))
    return eng, pats, mx, feats_rate


def test_engine_dry_air_is_not_fatigue():
    eng, pats, mx, fr = _run(plan_alert(420.0), switch=(150.0, 38.0, 0.10))
    assert pats[-1] == DRY
    assert mx < 25.0                                    # через сухість не має бути "ознак втоми"
    assert all(v == 0.0 for (p, v) in fr if p == DRY)   # вага частоти гаситься
    assert eng.summary()["max_score"] < 25.0


def test_engine_normal_driver_is_normal():
    eng, pats, mx, _ = _run(plan_alert(420.0))
    known = [p for p in pats if p not in ("", NONE)]
    assert pats[-1] in (NORMAL, DRY)                    # випадкові сплески допустимі, але...
    assert known.count(NORMAL) > 0.7 * len(known)       # ...здебільшого норма
    assert mx < 25.0


def test_engine_progressive_fatigue_detected():
    eng, pats, mx, _ = _run(plan_progressive(600.0, start=100.0, ramp=350.0), dur=600.0)
    assert FATIGUE in pats and pats[-1] == FATIGUE
    assert mx > 43.0


# ---------------------------------------------------------------- журнал та інтерфейс
def test_recorder_writes_every_blink_to_blinks_csv(tmp_path):
    rec = SessionRecorder(str(tmp_path), True, False, False)
    rec.log_event(Event(2.0, "blink", 0, {"dur": 0.12, "min_open": 0.1, "long": False, "t_start": 1.88, "pattern": "normal"}))
    rec.log_event(Event(5.0, "long_blink", 1, {"dur": 0.55, "min_open": 0.0, "long": True, "t_start": 4.45}))
    rec.close({})
    rows = list(csv.DictReader(open(rec.dir / "blinks.csv", encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["pattern"] == "normal" and rows[1]["long"] == "1"
    assert float(rows[0]["t_end"]) == pytest.approx(2.0)
    # у events.jsonl звичайні кліпання, як і раніше, не пишуться
    assert (rec.dir / "events.jsonl").read_text().count("\n") == 1


def test_hud_shows_blink_series_panel():
    from driverguard.hud import Hud
    from driverguard.speed import SpeedReading
    cfg = Config()
    hud = Hud(cfg, "uk")
    evs = [Event(10.0 + 2 * i, "blink", 0, {"dur": 0.1, "min_open": 0.1, "t_start": 9.9 + 2 * i}) for i in range(30)]
    st = EngineState(t=70.0, calibrated=True, face=True, blink_pattern=DRY, ibi_s=2.0, open_s=1.9,
                     ibi_trend=-0.3, trend_ready=True, events=evs)
    img = hud.render(None, None, st, SpeedReading(), {"fps": 30})
    assert img.shape == (cfg.ui.window_h, cfg.ui.window_w, 3)
    assert len(hud.blinks) == 30
    other = hud.render(None, None, EngineState(t=71.0, calibrated=True, face=True, blink_pattern=FATIGUE), SpeedReading(), {"fps": 30})
    assert not np.array_equal(img, other)               # патерн змінює картинку


def test_blink_analysis_tool_on_session(tmp_path):
    pytest.importorskip("matplotlib")
    d = tmp_path / "sess"
    d.mkdir()
    with open(d / "blinks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t_start", "t_end", "dur", "min_open", "long", "pattern"])
        t = 5.0
        for i in range(60):
            w.writerow([round(t, 3), round(t + 0.12, 3), 0.12, 0.1, 0, "normal"])
            t += 3.0 + 0.02 * i
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "blink_analysis.py"), str(d)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert (d / "blink_series.png").stat().st_size > 5000
    assert (d / "blink_series_data.csv").exists() and (d / "blink_series_summary.json").exists()


def test_reference_wave_is_sinusoid_with_norm_frequency():
    from driverguard.series import reference_wave
    t = np.linspace(0.0, 12.0, 1201)
    y = reference_wave(t, 15.0)                           # 15/хв = період 4 с
    assert y.max() == pytest.approx(1.0, abs=1e-3) and y.min() == pytest.approx(0.5, abs=1e-3)
    troughs = t[[i for i in range(1, len(y) - 1) if y[i] < y[i - 1] and y[i] <= y[i + 1]]]   # мінімуми хвилі
    assert np.allclose(np.diff(troughs), 4.0, atol=0.02)


def test_wave_from_blinks_depth_grows_with_blink_length():
    from driverguard.series import wave_from_blinks
    t = np.linspace(0.0, 10.0, 2001)
    normal = wave_from_blinks([BlinkRec(5.0, 0.14)], t, 0.14)
    slow = wave_from_blinks([BlinkRec(5.0, 0.45)], t, 0.14)
    assert normal.min() == pytest.approx(0.5, abs=0.05)   # нормальне кліпання = провал 0,5, як в еталона
    assert slow.min() < 0.1                               # повільне глибше й ширше
    assert (slow < 0.9).sum() > (normal < 0.9).sum()
    assert wave_from_blinks([], t, 0.14).min() == 1.0


def test_hud_wave_graph_changes_with_blinks():
    from driverguard.hud import Hud
    from driverguard.speed import SpeedReading
    cfg = Config()
    hud = Hud(cfg, "uk")
    for i in range(300):
        hud.openness.append((i / 30.0, 1.0))
    st = EngineState(t=10.0, calibrated=True, face=True, norm_rate=17.0, norm_dur=0.14)
    base = hud.render(None, None, st, SpeedReading(), {"fps": 30})
    st2 = EngineState(t=10.0, calibrated=True, face=True, norm_rate=17.0, norm_dur=0.14,
                      events=[Event(8.0, "blink", 0, {"dur": 0.4, "min_open": 0.0, "t_start": 7.8})])
    withblink = hud.render(None, None, st2, SpeedReading(), {"fps": 30})
    assert not np.array_equal(base, withblink)


def test_wave_depth_is_relative_to_personal_norm():
    from driverguard.series import blink_dip_depth, wave_from_blinks
    # звичайне кліпання людини з повільним кліпанням (d0 = 0,28 с) має таку ж глибину, як еталон
    assert blink_dip_depth(0.20, 0.28) == pytest.approx(0.5)
    assert blink_dip_depth(0.33, 0.28) == pytest.approx(0.5)
    assert blink_dip_depth(1.1, 0.28) == pytest.approx(1.0)
    # два кліпання поспіль дають два окремі провали
    t = np.linspace(0.0, 4.0, 801)
    y = wave_from_blinks([BlinkRec(1.0, 0.2), BlinkRec(1.6, 0.2)], t, 0.2)
    mid = y[(t > 1.25) & (t < 1.55)].max()
    assert y.min() == pytest.approx(0.5, abs=0.02) and mid > y.min() + 0.05


def test_hud_shows_ongoing_closure_and_locks_norm_phase():
    from driverguard.hud import Hud
    from driverguard.speed import SpeedReading
    hud = Hud(Config(), "uk")
    for i in range(600):
        hud.openness.append((i / 30.0, 1.0))
    st = EngineState(t=20.0, calibrated=True, face=True, norm_rate=15.0, norm_dur=0.2)
    a = hud.render(None, None, st, SpeedReading(), {"fps": 30})
    st2 = EngineState(t=20.0, calibrated=True, face=True, norm_rate=15.0, norm_dur=0.2, eyes_closed=True, closure_s=0.9)
    hud.openness.append((20.0, 0.0))
    b = hud.render(None, None, st2, SpeedReading(), {"fps": 30})
    wave = (slice(505, 700), slice(200, 270))             # права частина графіка "хвиля" (останні секунди)
    assert not np.array_equal(a[wave], b[wave])            # закриття видно ще до того, як очі відкрились
    hud2 = Hud(Config(), "uk")
    recs = [BlinkRec(10.0, 0.2)]
    assert hud2._ref_phase_update(recs, 10.0, 15.0) == pytest.approx(10.1)
    p = hud2._ref_phase_update([BlinkRec(11.5, 0.2)], 11.0, 15.0)   # нове кліпання: фаза зсувається плавно
    assert 10.1 < p <= 10.1 + 0.6 + 1e-9


def test_dry_reference_wave_is_faster_by_the_same_factor_as_dry_threshold():
    """Синусоїда "сухе повітря, пил" і поріг класифікації DRY беруть одну й ту саму константу: що малюємо, те й розпізнаємо."""
    from driverguard.series import DRY_RATE_FACTOR, dry_rate, dry_reference_wave
    assert DRY_RATE_FACTOR == pytest.approx(1.5)
    assert dry_rate(17.0) == pytest.approx(25.5)                 # норма 17/хв дає ≈ 26/хв
    t = np.linspace(0.0, 12.0, 4801)
    y = dry_reference_wave(t, 15.0)                              # 15/хв · 1,5 = 22,5/хв, період 2,67 с
    assert y.max() == pytest.approx(1.0, abs=1e-3) and y.min() == pytest.approx(0.5, abs=1e-3)   # кліпання короткі
    troughs = t[[i for i in range(1, len(y) - 1) if y[i] < y[i - 1] and y[i] <= y[i + 1]]]
    assert np.allclose(np.diff(troughs), 60.0 / 22.5, atol=0.01)
    # спільна фаза з еталоном норми: в опорній точці обидві синусоїди мають провал одночасно
    from driverguard.series import reference_wave
    assert reference_wave(np.array([7.3]), 15.0, phase_t=7.3)[0] == pytest.approx(0.5)
    assert dry_reference_wave(np.array([7.3]), 15.0, phase_t=7.3)[0] == pytest.approx(0.5)


def test_blinking_like_the_dry_curve_is_classified_as_dry_not_fatigue():
    from driverguard.series import dry_rate
    period = 60.0 / (dry_rate(R0) * 1.05)                        # кліпає трохи частіше за криву "сухе повітря"
    s, info = feed(period=period, dur=D0)
    assert info.pattern == DRY
    s, info = feed(period=60.0 / (dry_rate(R0) * 0.85), dur=D0)  # помірно частіше за норму, це ще не "сухість"
    assert info.pattern == NORMAL


def test_hud_highlights_dry_curve_when_pattern_is_dry():
    """У стані "сухість" синя пунктирна крива товща і яскравіша, ніж у звичайному стані."""
    from driverguard.hud import Hud
    from driverguard.speed import SpeedReading
    cfg = Config()
    imgs = {}
    for pat in (NORMAL, DRY):
        hud = Hud(cfg, "uk")
        for i in range(600):
            hud.openness.append((i / 30.0, 1.0))
        st = EngineState(t=20.0, calibrated=True, face=True, norm_rate=17.0, norm_dur=0.14, blink_pattern=pat,
                         blink_rate=26.0)
        imgs[pat] = hud.render(None, None, st, SpeedReading(), {"fps": 30}, size=(1280, 720))
    chart = (slice(530, 690), slice(28, 266))                      # лише область "хвилі"
    from driverguard import hud as H
    def px(img, col):
        c = np.array(H.bgr(col), np.int32)
        return int((np.abs(img[chart].astype(np.int32) - c).sum(axis=2) < 40).sum())

    bright, faded = H.BLUE, H.mix(H.BLUE, H.PANEL, 0.35)
    assert px(imgs[DRY], bright) > 150                            # "сухість": яскрава товста пунктирна крива
    assert px(imgs[NORMAL], bright) < px(imgs[DRY], bright) / 3   # у нормі її майже не видно яскравою...
    assert px(imgs[NORMAL], faded) > 50                           # ...але бліда крива є: її можна порівняти
