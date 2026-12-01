import math

import numpy as np
import pytest

from driverguard import dsp


def test_one_euro_smooths_noise_but_follows_step():
    f = dsp.OneEuroFilter(min_cutoff=1.0, beta=0.05)
    rng = np.random.default_rng(0)
    out = []
    for i in range(300):
        t = i / 30.0
        x = 0.0 if i < 150 else 20.0
        out.append(f.update(x + rng.normal(0, 0.5), t))
    out = np.array(out)
    assert np.std(out[100:150]) < 0.4          # шум придушено
    assert out[-1] == pytest.approx(20.0, abs=0.7)  # крок відстежено


def test_kalman_converges_and_estimates_accel():
    kf = dsp.Kalman1D(q=6.0, r=1.0)
    rng = np.random.default_rng(1)
    for i in range(200):
        t = i * 0.2
        v = 10 + 2.0 * t
        est, acc = kf.update(v + rng.normal(0, 1.0), t)
    assert est == pytest.approx(v, abs=2.0)
    assert acc == pytest.approx(2.0, abs=1.0)


def test_event_counter_window():
    c = dsp.EventCounter(10.0)
    c.add(0.0)
    c.add(5.0, 2.0)
    assert c.count(6.0) == 2
    assert c.count(6.0, weighted=True) == 3.0
    assert c.count(12.0) == 1       # перша подія випала з вікна
    assert c.count(20.0) == 0


def test_time_window_percentile_and_prune():
    w = dsp.TimeWindow(5.0)
    for i in range(10):
        w.add(float(i), float(i))
    assert len(w) == 6
    assert w.percentile(50) == pytest.approx(6.5)


def test_linear_slope():
    ts = np.arange(10, dtype=float)
    assert dsp.linear_slope(ts, 3 * ts + 1) == pytest.approx(3.0)
    assert dsp.linear_slope(ts[:2], ts[:2]) == 0.0


def test_ema_time_aware():
    e = dsp.EMA(tau_s=1.0)
    e.update(0.0, 0.0)
    v = e.update(1.0, 1.0)
    assert v == pytest.approx(1 - math.exp(-1), abs=1e-6)


def test_enhancer_detects_low_light_and_brightens():
    enh = dsp.ImageEnhancer("auto")
    dark = (np.random.default_rng(0).random((360, 640, 3)) * 30 + 10).astype(np.uint8)
    q = enh.analyze(dark)
    assert q.low_light
    out = enh.enhance(dark, q)
    assert out.mean() > dark.mean() * 1.5
    assert out.shape == dark.shape and out.dtype == np.uint8


def test_enhancer_leaves_normal_frame_mostly_unchanged():
    enh = dsp.ImageEnhancer("auto")
    rng = np.random.default_rng(1)
    img = (rng.random((360, 640, 3)) * 160 + 40).astype(np.uint8)
    q = enh.analyze(img)
    assert not q.low_light
    out = enh.enhance(img, q)
    assert abs(float(out.mean()) - float(img.mean())) < 5.0


def test_enhancer_ir_detection_and_off_mode():
    gray = np.full((360, 640), 120, np.uint8)
    bgr = np.dstack([gray] * 3)
    enh = dsp.ImageEnhancer("auto")
    assert enh.analyze(bgr).is_ir
    off = dsp.ImageEnhancer("off")
    assert off.enhance(bgr) is bgr


def test_ensure_bgr_handles_gray_and_bgra():
    g = np.zeros((10, 10), np.uint8)
    assert dsp.ensure_bgr(g).shape == (10, 10, 3)
    assert dsp.ensure_bgr(np.zeros((10, 10, 4), np.uint8)).shape == (10, 10, 3)
