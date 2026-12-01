import numpy as np
import pytest

from driverguard.config import Config
from driverguard.core_types import Stage
from driverguard.fatigue import FatigueEngine
from driverguard.simulate import PROFILES, SyntheticDriver, plan_alert, plan_progressive
from driverguard.tracker import Observation


def run(profile, plan, seed=0, fps=30.0, cfg=None, speed=80.0):
    eng = FatigueEngine(cfg or Config())
    drv = SyntheticDriver(PROFILES[profile], plan, fps=fps, seed=seed)
    states = []
    for obs in drv.stream():
        states.append((obs, eng.update(obs, speed)))
    return eng, states


@pytest.mark.parametrize("name", list(PROFILES))
def test_calibration_adapts_to_each_appearance(name):
    eng, _ = run(name, plan_alert(30), seed=1)
    m = PROFILES[name]
    assert eng.profile.calibrated
    assert eng.profile.ear_open == pytest.approx(m.ear_open, rel=0.10)
    assert m.ear_closed * 0.7 <= eng.profile.ear_floor <= m.ear_open * 0.40


@pytest.mark.parametrize("name", list(PROFILES))
def test_alert_driver_never_reaches_tired(name):
    for seed in (0, 1):
        _, states = run(name, plan_alert(480), seed=seed)
        mx = max(st.score for _, st in states if not st.calibrating)
        assert mx < Config().fusion.stage_up[0], f"{name}: max score {mx}"
        # погляди в дзеркала й на перехрестях (до ~2 с) це звичайне водіння: ні тривог втоми, ні "Дивіться на дорогу"
        assert all(st.alert_level < 2 for _, st in states)


@pytest.mark.parametrize("fps", [15, 30])
def test_alert_driver_blink_rate_is_plausible(fps):
    _, states = run("european", plan_alert(240), fps=fps, seed=4)
    rate = states[-1][1].blink_rate
    assert 9 < rate < 26


def test_progressive_drowsiness_reaches_critical_with_ordered_stages():
    eng, states = run("european", plan_progressive(700, start=40, ramp=450), seed=2)
    seq = []
    for _, st in states:
        if not seq or st.stage != seq[-1]:
            seq.append(st.stage)
    assert Stage.TIRED in seq and seq[-1] >= Stage.DROWSY or Stage.CRITICAL in seq
    assert Stage.CRITICAL in seq
    assert eng.stats["max_score"] >= 70


def test_microsleep_raises_level3_alert_before_eyes_open():
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(PROFILES["european"], plan_alert(40), fps=30, seed=0)
    last = None
    for obs in drv.stream():
        last = eng.update(obs, 90.0)
    t = last.t
    triggered = None
    for i in range(1, 80):     # 2.6 с із закритими очима
        o = Observation(t=t + i / 30.0, face=True, ear=PROFILES["european"].ear_closed, mar=0.04,
                        pitch=6.0, yaw=-3.0, pose_ok=True, iod=110.0, frame_wh=(640, 360))
        st = eng.update(o, 90.0)
        if st.alert_level == 3 and triggered is None:
            triggered = (i / 30.0, st)
    assert triggered is not None
    assert 0.6 < triggered[0] < 1.0
    assert triggered[1].alert_reason == "microsleep"
    assert st.stage == Stage.CRITICAL and st.score >= 88
    assert st.closure_dist_m == pytest.approx(90.0 / 3.6 * st.closure_s, rel=1e-6)


def test_incident_event_has_chronology():
    eng, states = run("european", plan_progressive(600, start=30, ramp=350), seed=3)
    incs = [e for _, st in states for e in st.events if e.kind == "incident"]
    assert incs
    assert "chronology" in incs[0].data and "features" in incs[0].data
    assert eng.summary()["incidents"] >= 1


def test_face_lost_events_and_alert():
    eng, states = run("european", plan_alert(25), seed=0)
    t = states[-1][1].t
    kinds, alert = set(), 0
    for i in range(1, 300):
        st = eng.update(Observation(t=t + i / 30.0, face=False), 80.0)
        kinds |= {e.kind for e in st.events}
        alert = max(alert, st.alert_level)
    assert "face_lost" in kinds and "face_lost_alarm" in kinds and alert == 3


def test_face_lost_not_alarmed_when_stopped():
    eng, states = run("european", plan_alert(25), seed=0, speed=0.0)
    t = states[-1][1].t
    alert = 0
    for i in range(1, 300):
        st = eng.update(Observation(t=t + i / 30.0, face=False), 0.0)
        alert = max(alert, st.alert_level)
    assert alert < 3


def test_occluded_eyes_do_not_trigger_fatigue():
    eng, states = run("european", plan_alert(25), seed=0)
    t = states[-1][1].t
    for i in range(1, 600):
        o = Observation(t=t + i / 30.0, face=True, ear=0.02, mar=0.04, pitch=6, yaw=-3, pose_ok=True,
                        iod=110.0, eyes_occluded=True, frame_wh=(640, 360))
        st = eng.update(o, 80.0)
    assert st.eyes_occluded and st.score < 25 and st.microsleeps == 0


def test_recalibration_resets_profile_and_progress():
    eng, states = run("narrow_eyes", plan_alert(20), seed=0)
    eng.start_calibration(states[-1][1].t)
    st = eng.update(states[-1][0], 80.0)
    assert st.calibrating


def test_failed_calibration_without_face_retries_and_reports():
    eng = FatigueEngine(Config())
    kinds = []
    t = 0.0
    # 6 с без обличчя, потім обличчя без кадрів достатньої якості
    for i in range(1200):
        t = i / 30.0
        obs = Observation(t=t, face=(i > 20 and i % 5 == 0), ear=0.3, mar=0.05, pitch=0, yaw=0, pose_ok=True, iod=100.0)
        st = eng.update(obs, None)
        kinds += [e.kind for e in st.events]
    assert "calib_failed" in kinds


def test_eta_forecast_appears_on_rising_trend():
    _, states = run("european", plan_progressive(600, start=30, ramp=600), seed=5)
    assert any(st.eta_critical_s is not None for _, st in states)


def test_engine_handles_nan_free_state_fields():
    _, states = run("glasses", plan_progressive(300, start=20, ramp=250), seed=1)
    for _, st in states[::30]:
        for v in (st.score, st.openness, st.perclos, st.blink_rate, st.pitch_d, st.yaw_d):
            assert np.isfinite(v)
        assert 0 <= st.score <= 100 and 0 <= st.openness <= 1


def test_early_warning_before_microsleep():
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(PROFILES["european"], plan_alert(40), fps=30, seed=0)
    last = None
    for obs in drv.stream():
        last = eng.update(obs, 90.0)
    t = last.t
    first = None
    for i in range(1, 60):
        o = Observation(t=t + i / 30.0, face=True, ear=PROFILES["european"].ear_closed, mar=0.04,
                        pitch=6.0, yaw=-3.0, pose_ok=True, iod=110.0, frame_wh=(640, 360))
        st = eng.update(o, 90.0)
        if st.alert_level >= 2 and first is None:
            first = (i / 30.0, st.alert_reason)
    assert first is not None and 0.4 < first[0] < 0.7 and first[1] == "eyes_closing"


def _alert_then(eng, t, frames):
    """Подає кадри (ear, або None, коли обличчя немає) і повертає список станів."""
    out = []
    for i, ear in enumerate(frames, start=1):
        if ear is None:
            o = Observation(t=t + i / 30.0, face=False)
        else:
            o = Observation(t=t + i / 30.0, face=True, ear=ear, mar=0.04, pitch=6.0, yaw=-3.0, pose_ok=True,
                            iod=110.0, frame_wh=(640, 360))
        out.append(eng.update(o, 90.0))
    return out


def _warm_engine():
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(PROFILES["european"], plan_alert(40), fps=30, seed=0)
    last = None
    for obs in drv.stream():
        last = eng.update(obs, 90.0)
    return eng, last.t


def test_head_drop_after_long_closure_keeps_loud_alarm():
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _alert_then(eng, t, [m.ear_closed] * 20 + [None] * 90)     # 0.67 с закриті очі, потім голова зникла з кадру
    lost = sts[20:]
    first3 = next(i for i, s in enumerate(lost) if s.alert_level == 3)
    assert first3 / 30.0 < 0.5                                       # тривога не чекає 6 с
    assert all(s.alert_level == 3 for s in lost[first3:])             # і не замовкає, поки обличчя не видно
    assert lost[-1].alert_reason == "head_drop" and lost[-1].score >= 88


def test_turning_away_after_normal_blink_is_not_head_drop():
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _alert_then(eng, t, [m.ear_open] * 30 + [m.ear_closed] * 4 + [m.ear_open] * 6 + [None] * 60)
    assert all(s.alert_reason != "head_drop" for s in sts)
    assert all(s.alert_level < 3 for s in sts)


def test_eyes_squeezed_during_yawn_is_not_microsleep():
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = []
    for i in range(1, 91):                                   # 3 с позіхання: рот широко, очі мружаться 1,2 с
        ear = m.ear_closed if 30 <= i < 66 else m.ear_open
        o = Observation(t=t + i / 30.0, face=True, ear=ear, mar=0.9, pitch=6.0, yaw=-3.0, pose_ok=True,
                        iod=110.0, frame_wh=(640, 360))
        sts.append(eng.update(o, 90.0))
    assert all(s.alert_level < 2 for s in sts)
    assert not any(e.kind == "microsleep" for s in sts for e in s.events)


def test_slow_blinker_gets_personal_thresholds():
    eng, t = _warm_engine()
    eng.profile.blink_dur0 = 0.30                            # повільне кліпання (як у реального користувача)
    warn, micro = eng._personal_thresholds()
    assert abs(warn - 0.60) < 1e-6 and abs(micro - 0.80) < 1e-6
    m = PROFILES["european"]
    sts = _alert_then(eng, t, [m.ear_closed] * 16 + [m.ear_open] * 30)     # закриття 0,53 с ще не попередження
    assert all(s.alert_level < 2 for s in sts)
    eng.profile.blink_dur0 = 0.60                            # навіть дуже повільне кліпання не відсуває тривогу далі 1 с
    assert eng._personal_thresholds() == (0.8, 1.0)


def test_break_reminder_fires_once_per_10_min():
    eng = FatigueEngine(Config())
    eng.fu.break_after_min = 0.5                             # для тесту: перерва після 30 с
    m = PROFILES["european"]
    fires = []
    for i in range(1, 30 * 700):                             # 700 с при 30 к/с
        o = Observation(t=i / 30.0, face=True, ear=m.ear_open, mar=0.04, pitch=6.0, yaw=-3.0, pose_ok=True,
                        iod=110.0, frame_wh=(640, 360))
        st = eng.update(o, 90.0)
        if st.alert_reason == "break":
            fires.append(round(st.t))
    assert len(fires) == 2 and fires[1] - fires[0] >= 600      # 30 с і 630 с, по одному кадру кожне


# ---------------------------------------------------------------------------------------------------------------
# Повороти голови: дзеркала, світлофор, машини на перехресті
# ---------------------------------------------------------------------------------------------------------------
def _frames(eng, t, specs, speed=90.0):
    """specs: список (секунди, yaw, ear). Подає кадри 30 к/с, повертає стани."""
    out, k = [], 0
    for dur, yaw, ear in specs:
        for _ in range(int(round(dur * 30))):
            k += 1
            o = Observation(t=t + k / 30.0, face=True, ear=ear, mar=0.04, pitch=6.0, yaw=yaw, pose_ok=True,
                            iod=110.0, frame_wh=(640, 360))
            out.append(eng.update(o, speed))
    return out


def test_head_turned_far_from_camera_is_not_microsleep():
    """Випадок із запису 23.11: голова повернута на ~60°, MediaPipe "бачить" майже закриті очі 3 с."""
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _frames(eng, t, [(0.3, 30.0, m.ear_open), (3.0, 60.0, m.ear_closed + 0.01), (2.0, -3.0, m.ear_open)])
    assert not any(e.kind in ("microsleep", "sleep", "long_blink") for s in sts for e in s.events)
    assert all(s.stage == Stage.ALERT for s in sts)
    assert all(s.alert_level < 3 for s in sts)
    assert any(s.eyes_turned for s in sts) and not sts[-1].eyes_turned


def test_closure_started_frontal_is_cancelled_when_head_turns_away():
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _frames(eng, t, [(0.3, -3.0, m.ear_closed), (2.5, 62.0, m.ear_closed), (1.0, -3.0, m.ear_open)])
    assert not any(e.kind in ("microsleep", "sleep") for s in sts for e in s.events)
    assert not any(s.eyes_closed for s in sts[15:])


def test_microsleep_with_moderately_turned_head_is_still_detected():
    """Поворот 25° (дивиться трохи вбік): очі ще добре видно, тож справжній мікросон не пропускаємо."""
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _frames(eng, t, [(1.5, 25.0, m.ear_closed)])
    assert any(e.kind == "microsleep" for s in sts for e in s.events)
    assert not any(s.eyes_turned for s in sts)


def test_short_glances_at_traffic_do_not_nag():
    """Перехрестя: погляд ліворуч 1,8 с, праворуч 1,8 с, знову ліворуч, і жодних "Дивіться на дорогу"."""
    eng, t = _warm_engine()
    m = PROFILES["european"]
    road = (2.5, -3.0, m.ear_open)
    sts = _frames(eng, t, [(1.8, -55.0, m.ear_open), (0.7, -3.0, m.ear_open), (1.8, 58.0, m.ear_open), road,
                           (1.5, -40.0, m.ear_open), road, (2.0, 50.0, m.ear_open), road])
    assert all(s.alert_reason != "distraction" for s in sts)
    assert all(s.distraction == "" for s in sts)


def test_single_long_glance_away_is_distraction_after_3_s():
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _frames(eng, t, [(4.0, 50.0, m.ear_open)])
    first = next(i for i, s in enumerate(sts) if s.alert_reason == "distraction") / 30.0
    assert 3.0 <= first <= 3.3


def test_repeated_short_glances_add_up_to_distraction_vats():
    """Телефон на колінах: погляд униз-убік 1,8 с, на дорогу 0,8 с, і так раз у раз, разом 10 с за 30 с."""
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _frames(eng, t, [(1.8, 48.0, m.ear_open), (0.8, -3.0, m.ear_open)] * 9)
    hit = [i for i, s in enumerate(sts) if s.alert_reason == "distraction"]
    assert hit and any(s.distraction == "vats" for s in sts)
    assert hit[0] / 30.0 > 10.0                                   # не раніше, ніж набереться 10 с поглядів


def test_no_distraction_alarm_below_20_kmh():
    """Паркування чи поворот на перехресті на малій швидкості: роздивлятися можна."""
    eng, t = _warm_engine()
    m = PROFILES["european"]
    sts = _frames(eng, t, [(5.0, 55.0, m.ear_open)], speed=12.0)
    assert all(s.alert_reason != "distraction" for s in sts)
    sts = _frames(eng, sts[-1].t, [(1.0, -3.0, m.ear_open), (5.0, 55.0, m.ear_open)], speed=25.0)
    assert any(s.alert_reason == "distraction" for s in sts)
