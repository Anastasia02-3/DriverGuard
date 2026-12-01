"""Оцінка втоми. Сюди сходяться всі ознаки (PERCLOS, кліпання, мікросни, позіхання, кивки, частота
кліпання), і з них рахується індекс втоми 0-100, стадія та прогноз, коли водій дійде до критичного рівня.
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from .calibration import Calibrator, save_profile
from .config import Config
from .core_types import EngineState, Event, Stage, UserProfile
from .detectors import BlinkDetector, HeadMonitor, PerclosCalculator, YawnDetector
from .series import DRY, BlinkSeries
from .dsp import EventCounter, OneEuroFilter, TimeWindow, clip01, linear_slope
from .tracker import Observation

log = logging.getLogger(__name__)


class FatigueEngine:
    def __init__(self, cfg: Config, profile: Optional[UserProfile] = None,
                 profiles_dir: Optional[Path] = None, wall_fn: Callable[[], float] = time.time) -> None:
        self.cfg = cfg
        self.th = cfg.thresholds
        self.fu = cfg.fusion
        self.profiles_dir = profiles_dir
        self.wall_fn = wall_fn
        self.profile = profile or UserProfile(ear_open=cfg.calibration.default_ear_open,
                                              ear_floor=cfg.calibration.default_ear_floor)
        self.profile_cal = UserProfile.from_dict(self.profile.to_dict())  # копія профілю після калібрування, від неї рахуємо адаптацію
        self.calibrator = Calibrator(cfg.calibration, cfg.thresholds)
        self.blink = BlinkDetector(self.th)
        self.perclos = PerclosCalculator(self.th)
        self.yawn = YawnDetector(self.th)
        self.head = HeadMonitor(self.th)
        self._f_pitch = OneEuroFilter(min_cutoff=1.2, beta=0.04)
        self._f_yaw = OneEuroFilter(min_cutoff=1.2, beta=0.04)
        self._ear_win = TimeWindow(60.0)
        self._cmin = float('inf')
        self._blink_min_ears: Deque[float] = deque(maxlen=40)
        self.reset_session()
        self._need_calib = cfg.calibration.auto_start or not self.profile.calibrated
        self.yawn.set_baseline(self.profile.mar_closed)
        self._calib_retries = 0
        self._calib_retry_at: Optional[float] = None

    # --- сесія ---
    def reset_session(self) -> None:
        self._t_prev: Optional[float] = None
        self._t_start: Optional[float] = None
        self._last_face_t: Optional[float] = None
        self._lost_sent = 0
        self._last_pitch_d = 0.0
        self._turned = False            # голова сильно повернута від камери, повіки не оцінюємо
        self._yaw_cam = 0.0
        self._vats: Deque[Tuple[float, float]] = deque()   # (t, dt) кадрів із поглядом поза дорогою
        self._vats_sum = 0.0
        self._on_road_s = 0.0
        self._last_closure_s = 0.0      # скільки очі були закриті на останньому кадрі з обличчям
        self._warn_s = self.th.warn_closure_s   # особистий поріг попередження (оновлюється щокадру)
        self._blinks: Deque[tuple] = deque()                   # (час, тривалість, чи довге)
        self.series = BlinkSeries()                            # ряди кліпання і їх патерн (норма, сухість, втома)
        self._micro = EventCounter(300.0)
        self._yawns = EventCounter(600.0)
        self._nods = EventCounter(300.0)
        self._trend: Deque[tuple] = deque()
        self._last_trend_t = -1e9
        self._recent: Deque[Event] = deque()                   # події, які потім покажемо в хронології інциденту
        self._pending_incident: Optional[Event] = None
        self._score = 0.0
        self._stage = Stage.ALERT
        self._last_incident_t = -1e9
        self._last_adapt_t = 0.0
        self._warm_t0: Optional[float] = None
        self._norm_refined = False      # частоту-норму уточнено за першу хвилину їзди після калібрування
        self._last_closed_t = -1e9
        self._tired_prev_alert = Stage.ALERT
        self._last_break_t = -1e9
        self._totals = dict(blinks=0, long_blinks=0, microsleeps=0, sleeps=0, yawns=0, nods=0,
                            look_away=0, face_lost=0)
        self.stats: Dict[str, object] = dict(first_tired=None, first_drowsy=None, first_critical=None,
                                             first_microsleep=None, max_score=0.0, incidents=0,
                                             stage_time=[0.0, 0.0, 0.0, 0.0])
        self.perclos.reset()
        self.blink.reset()
        self.yawn.reset()
        self.head.reset()
        self._ear_win = TimeWindow(60.0)

    # --- калібрування ---
    def start_calibration(self, t: float) -> None:
        self.calibrator.start(t)
        self._need_calib = False
        self.blink.reset()
        self.perclos.reset()

    # --- обробка одного кадру ---
    def update(self, obs: Observation, speed_kmh: Optional[float] = None) -> EngineState:
        t = obs.t
        if self._t_start is None:
            self._t_start = t
            self._warm_t0 = t
        dt = 0.0 if self._t_prev is None else max(0.0, min(0.5, t - self._t_prev))
        self._t_prev = t
        st = EngineState(t=t, face=obs.face)
        events: List[Event] = []
        valid = obs.face and not obs.eyes_occluded and not obs.small_face
        st.eyes_occluded = bool(obs.face and obs.eyes_occluded)
        st.small_face = bool(obs.face and obs.small_face)
        st.drive_s = t - self._t_start

        # ---------- запуск калібрування ----------
        if self._need_calib and obs.face:
            self.start_calibration(t)
        if self._calib_retry_at is not None and t >= self._calib_retry_at and obs.face:
            self._calib_retry_at = None
            self.start_calibration(t)

        # ---------- вимірювання ----------
        if obs.face:
            self._last_face_t = t
            self._lost_sent = 0
            ear = obs.ear
            st.ear, st.mar, st.roll = ear, obs.mar, obs.roll
            fp = self._f_pitch.update(obs.pitch, t) if obs.pose_ok else self._f_pitch._x or 0.0
            fy = self._f_yaw.update(obs.yaw, t) if obs.pose_ok else self._f_yaw._x or 0.0
            st.pitch_d = fp - self.profile.pitch0
            st.yaw_d = fy - self.profile.yaw0
            self._yaw_cam = fy                  # поворот саме відносно камери, від нього залежить, чи видно очі
            self._last_pitch_d = st.pitch_d
            o = self.profile.openness(ear)
            st.openness = o
        else:
            o = 1.0
            st.openness = 1.0
        st.face_lost_s = 0.0 if (obs.face or self._last_face_t is None) else (t - self._last_face_t)

        # ---------- поворот голови: чи можна зараз оцінювати повіки ----------
        # Водій часто дивиться вбік (дзеркала, світлофор). Якщо голова повернута від камери більше ніж
        # на eye_yaw_max_deg, дальнього ока майже не видно, і MediaPipe домальовує повіки навмання, тому EAR падає,
        # ніби очі закриті. На записі 23.11 поворот на 58-63° дав хибний "мікросон" і індекс 100.
        # Тому на такому повороті повіки не оцінюємо, а закриття, яке вже почалось, скасовуємо.
        # Сам погляд убік рахує HeadMonitor (3 с).
        turned = self._update_turned(obs)
        st.eyes_turned = turned
        if turned:
            if self.blink.closed:
                self.blink.cancel()
            o = 1.0                         # повік не видно, тож вважаємо їх відкритими
            st.openness = 1.0
        eyes_ok = valid and not turned      # кадр придатний для оцінки повік і рота

        # ---------- калібрування ----------
        if self.calibrator.active:
            done = self.calibrator.feed(t, eyes_ok and obs.pose_ok, obs.ear, obs.mar, obs.pitch, obs.yaw)
            st.calibrating = True
            st.calib_progress = self.calibrator.progress
            st.advice = "advice_calib"
            if done:
                ok, prof = self.calibrator.finish()
                if ok:
                    self.profile = prof
                    self.profile_cal = UserProfile.from_dict(prof.to_dict())
                    self.yawn.set_baseline(prof.mar_closed)
                    self._calib_retries = 0
                    if self.profiles_dir is not None:
                        save_profile(prof, self.profiles_dir)
                    events.append(Event(t, "calibrated", 0, {
                        "ear_open": round(prof.ear_open, 3), "ear_floor": round(prof.ear_floor, 3),
                        "blink_dur0": round(prof.blink_dur0, 3)}))
                    self.perclos.reset()
                    self.series.reset()
                    self._ear_win = TimeWindow(60.0)
                    self._warm_t0 = t
                    self._norm_refined = False
                else:
                    self._calib_retries += 1
                    events.append(Event(t, "calib_failed", 1, {"reason": self.calibrator.fail_reason}))
                    if self._calib_retries < 5:
                        self._calib_retry_at = t + 2.0
                st.calibrating = False
            st.calibrated = self.profile.calibrated
            st.events = events
            self._fill_session_fields(st, t, speed_kmh)
            return st
        st.calibrated = self.profile.calibrated

        # ---------- детектори ----------
        if eyes_ok:
            self._ear_win.add(t, obs.ear)
        if eyes_ok and o < self.th.blink_exit:
            self._cmin = min(self._cmin, obs.ear)
        # Особисті пороги. Хто кліпає повільно (d0 з калібрування), у того звичайне кліпання довше,
        # тому пороги попередження й мікросну трохи піднімаємо (максимум до 0,8 і 1,0 с).
        self._warn_s, self.blink.micro_s = self._personal_thresholds()
        # Коли людина позіхає, вона мружиться. Щоб це не пішло як мікросон, поки рот широко відкритий
        # (і ще 1 с після), детектор кліпань піднімає поріг мікросну до sleep_s.
        self.blink.mouth_open = bool(self.yawn.active or (eyes_ok and obs.mar > 0.8 * self.yawn.open_thr)
                                     or (t - self.yawn._last_end) < 1.0)
        bev = self.blink.update(t, o, eyes_ok)
        if not self.blink.closed and not bev:
            self._cmin = float('inf')
        events += bev
        self.perclos.update(t, o, eyes_ok)
        events += self.yawn.update(t, obs.mar, eyes_ok)     # рот на сильному повороті теж міряється неточно
        events += self.head.update(t, st.pitch_d, st.yaw_d, o, bool(obs.face and obs.pose_ok))
        # коли обличчя пропало, стан голови лишається як був: якщо дивився через плече, далі рахуємо як погляд поза дорогою
        st.offroad_s = self._update_vats(t, dt, self.head.off_road(o))
        st.yawning_now = self.yawn.active and (t - self.yawn.t_start) >= self.th.yawn_min_s * 0.5

        # ---------- обробка подій ----------
        for ev in events:
            self._on_event(ev, speed_kmh)
        inc = self.pop_pending_incident()
        if inc is not None:
            events.append(inc)

        # ---------- втрата обличчя ----------
        if not obs.face and self._last_face_t is not None:
            lost = t - self._last_face_t
            if lost >= self.th.face_lost_warn_s and self._lost_sent < 1:
                self._lost_sent = 1
                head_dropped = self._last_pitch_d > self.th.nod_down_deg * 0.7
                events.append(Event(t, "face_lost", 2, {"lost_s": round(lost, 1), "head_dropped": head_dropped}))
                self._totals["face_lost"] += 1
                if head_dropped:
                    self._nods.add(t)
                    self._totals["nods"] += 1
            if lost >= self.th.face_lost_alarm_s and self._lost_sent < 2:
                self._lost_sent = 2
                events.append(Event(t, "face_lost_alarm", 3, {"lost_s": round(lost, 1)}))

        # ---------- ознаки ----------
        eyes_closed = self.blink.closed and eyes_ok
        st.eyes_closed = eyes_closed
        st.closure_s = self.blink.closure_elapsed(t) if eyes_closed else 0.0
        if obs.face:
            self._last_closure_s = st.closure_s
        if speed_kmh is not None:
            st.closure_dist_m = max(0.0, speed_kmh) / 3.6 * st.closure_s
        self._refine_norm(t)
        self._update_pattern(st, t)
        feats = self._features(t)
        st.features = feats
        st.perclos = self.perclos.p80()
        st.perclos70 = self.perclos.p70()
        st.perclos_ready = self.perclos.coverage_s >= 15.0
        st.blink_rate = self._blink_rate(t)
        durs = [d for (tt, d, lg) in self._blinks if tt >= t - 120.0]
        st.blink_dur = float(np.median(durs)) if len(durs) >= 3 else 0.0
        st.blinks_total = self._totals["blinks"]
        st.long_blinks = self._totals["long_blinks"]
        st.microsleeps = self._totals["microsleeps"] + self._totals["sleeps"]
        st.yawns = self._totals["yawns"]
        st.nods = self._totals["nods"]
        st.distraction = self.head.state
        if not st.distraction and st.offroad_s >= self.th.vats_total_s:
            st.distraction = "vats"           # серія коротких поглядів: сумарно ≥ 10 с за 30 с

        # ---------- індекс втоми ----------
        fu = self.fu
        # зважена сума ознак, ваги в config.py (FusionCfg)
        raw = 100.0 * (fu.w_perclos * feats["perclos"] + fu.w_blink * feats["blink"] + fu.w_micro * feats["micro"]
                       + fu.w_yawn * feats["yawn"] + fu.w_nod * feats["nod"] + fu.w_rate * feats["rate"])
        if eyes_closed or (obs.face and st.openness < 0.45):
            self._last_closed_t = t
        # індекс підтягується до raw плавно (тіпа експоненційне згладжування): вгору за ~4 с, вниз за ~25 с
        if dt > 0:
            tau = fu.tau_up_s if raw > self._score else fu.tau_down_s
            if raw < self._score and (t - self._last_closed_t) >= 3.0:
                # очі вже кілька секунд відкриті, тож після різкого стрибка індекс хай спадає швидше
                tau = min(tau, 6.0)
            self._score += (raw - self._score) * (1.0 - math.exp(-dt / tau))
        # якщо очі закриті прямо зараз або голова впала з кадру, індекс піднімаємо одразу, без згладжування
        if self._asleep_out_of_frame(st):
            self._score = max(self._score, 88.0)
        if eyes_closed:
            if self.blink._sleep_sent:
                self._score = 100.0
            elif self.blink._micro_sent:
                # Сирена вмикається вже з 0,7 с (microsleep_s), а індекс стрибає до "Критично" тільки з 1 с,
                # як у прикладі мікросну з Euro NCAP. Коротше закриття піднімає індекс лише до "Сонливості".
                # Тобто тривога спрацьовує швидко, а стадії ростуть поступово.
                floor = 88.0 if st.closure_s >= max(1.0, self.th.microsleep_s) else 60.0
                self._score = max(self._score, floor)
            elif st.closure_s >= self.th.long_blink_s * 1.5 and self.blink.recent_deep(t, 0.5):
                self._score = max(self._score, min(60.0, self._score + 25.0 * dt))
        self._score = max(0.0, min(100.0, self._score))
        st.score = self._score
        self.stats["max_score"] = max(float(self.stats["max_score"]), self._score)

        # ---------- стадія (з гістерезисом) ----------
        old_stage = self._stage
        self._stage = self._stage_from(self._score, self._stage)
        st.stage = self._stage
        stage_t = self.stats["stage_time"]
        stage_t[int(self._stage)] += dt  # type: ignore[index]
        if self._stage != old_stage:
            ev = Event(t, "stage", int(self._stage), {"from": int(old_stage), "to": int(self._stage), "score": round(self._score, 1)})
            events.append(ev)
            self._recent.append(ev)
            key = {Stage.TIRED: "first_tired", Stage.DROWSY: "first_drowsy", Stage.CRITICAL: "first_critical"}.get(self._stage)
            if key and self.stats[key] is None and self._stage > old_stage:
                self.stats[key] = round(t - (self._t_start or 0.0), 1)
            if self._stage == Stage.CRITICAL and old_stage < Stage.CRITICAL:
                inc = self._make_incident(t, "critical_stage", speed_kmh)
                if inc:
                    events.append(inc)

        # ---------- прогноз ----------
        st.eta_critical_s = self._update_eta(t)

        # ---------- адаптація базового рівня ----------
        if self.cfg.calibration.adapt and self.profile.calibrated and (t - self._last_adapt_t) >= 5.0:
            self._last_adapt_t = t
            self._adapt_baseline()

        # ---------- тривоги ----------
        self._alerts(st, t, speed_kmh)
        st.events = events
        self._fill_session_fields(st, t, speed_kmh)
        return st

    # --- допоміжні ---
    def _update_vats(self, t: float, dt: float, off_road: bool) -> float:
        """Скільки секунд погляд був поза дорогою за останні 30 с (в Euro NCAP це VATS).

        Погляди в дзеркала короткі, і між ними водій дивиться на дорогу. Якщо ж водій раз у раз дивиться
        в телефон, сума росте, і 10 с за 30 с вже рахуємо як відволікання. Якщо 2 с поспіль дивився на дорогу,
        серія обнуляється.
        """
        if off_road:
            self._on_road_s = 0.0
            self._vats.append((t, dt))
            self._vats_sum += dt
        else:
            self._on_road_s += dt
            if self._on_road_s >= self.th.vats_reset_s and self._vats:
                self._vats.clear()
                self._vats_sum = 0.0
        lim = t - self.th.vats_window_s
        while self._vats and self._vats[0][0] < lim:
            self._vats_sum -= self._vats.popleft()[1]
        return max(0.0, self._vats_sum)

    def _update_turned(self, obs: Observation) -> bool:
        """Чи голова так повернута від камери, що повіки вже не виміряти (з гістерезисом).

        Беремо поворот відносно камери, бо коли камера стоїть збоку, око ховається від неї раніше.
        Без обличчя скидаємо в False, а якщо поза на кадрі не визначилась, лишаємо попередній стан.
        """
        if not obs.face:
            self._turned = False
            return False
        if obs.pose_ok:
            a = abs(self._yaw_cam)
            if self._turned:
                self._turned = a > self.th.eye_yaw_back_deg
            else:
                self._turned = a >= self.th.eye_yaw_max_deg
        return self._turned

    # вночі (0-6) і після обіду (13-16) люди частіше засинають за кермом, це показуємо як ризик
    def _fill_session_fields(self, st: EngineState, t: float, speed_kmh: Optional[float]) -> None:
        hour = time.localtime(self.wall_fn()).tm_hour
        if 0 <= hour < 6:
            st.risk_context = "risk_night"
        elif 13 <= hour < 16:
            st.risk_context = "risk_afternoon"
        else:
            st.risk_context = ""
        if not st.advice:
            if st.face_lost_s >= self.th.face_lost_warn_s:
                st.advice = "advice_face_lost"
            elif st.stage == Stage.CRITICAL:
                st.advice = "advice_critical"
            elif st.stage == Stage.DROWSY:
                st.advice = "advice_drowsy"
            elif st.distraction:
                st.advice = "advice_distraction"
            elif st.stage == Stage.TIRED:
                st.advice = "advice_tired"
            elif st.drive_s / 60.0 >= self.fu.break_after_min:
                st.advice = "advice_break"
            else:
                st.advice = "advice_ok"

    # Стадія з гістерезисом: вгору переходимо на 25/43/70 балах, а вниз лише нижче 19/36/60,
    # щоб на межі стадія не перемикалась туди-сюди.
    def _stage_from(self, score: float, cur: Stage) -> Stage:
        up, down = self.fu.stage_up, self.fu.stage_down
        s = int(cur)
        while s < 3 and score >= up[s]:
            s += 1
        while s > 0 and score < down[s - 1]:
            s -= 1
        return Stage(s)

    def _on_event(self, ev: Event, speed_kmh: Optional[float]) -> None:
        t = ev.t
        if ev.kind == "blink":
            d = ev.data["dur"]
            if d <= 1.5 and self._cmin < float('inf'):
                self._blink_min_ears.append(self._cmin)
                self._adapt_floor()
            self._cmin = float('inf')
            self._totals["blinks"] += 1
            self._blinks.append((t, d, bool(ev.data.get("long"))))
            self.series.add(float(ev.data.get("t_start", t - d)), d, float(ev.data.get("min_open", 0.0)))
            ev.data["pattern"] = self.series.pattern
            while self._blinks and self._blinks[0][0] < t - 180.0:
                self._blinks.popleft()
            if ev.data.get("long"):
                self._totals["long_blinks"] += 1
                ev.kind = "long_blink"
                ev.severity = 1
                self._recent.append(ev)
        elif ev.kind == "microsleep":
            self._totals["microsleeps"] += 1
            self._micro.add(t, 1.0)
            self._recent.append(ev)
            if self.stats["first_microsleep"] is None:
                self.stats["first_microsleep"] = round(t - (self._t_start or 0.0), 1)
            if speed_kmh is not None:
                ev.data["speed_kmh"] = round(speed_kmh, 1)
            inc = self._make_incident(t, "microsleep", speed_kmh)
            if inc:
                self._pending_incident = inc
        elif ev.kind == "sleep":
            self._totals["sleeps"] += 1
            self._micro.add(t, 1.0)  # сон додається поверх мікросну, тобто важить удвічі більше
            self._recent.append(ev)
        elif ev.kind == "yawn":
            self._totals["yawns"] += 1
            self._yawns.add(t)
            self._recent.append(ev)
        elif ev.kind == "nod":
            self._totals["nods"] += 1
            self._nods.add(t)
            self._recent.append(ev)
        elif ev.kind == "look_away":
            self._totals["look_away"] += 1
        while self._recent and self._recent[0].t < t - 900.0:
            self._recent.popleft()

    def _make_incident(self, t: float, reason: str, speed_kmh: Optional[float]) -> Optional[Event]:
        """Інцидент: які ознаки були за 15 хв до тривоги. Створюється не частіше ніж раз на 45 с."""
        if t - self._last_incident_t < 45.0:
            return None
        self._last_incident_t = t
        chron = []
        for e in self._recent:
            if e.kind in ("yawn", "nod", "long_blink", "microsleep", "sleep", "stage"):
                chron.append({"rel_s": round(e.t - t, 1), "kind": e.kind,
                              **{k: v for k, v in e.data.items() if k in ("dur", "to", "score", "peak")}})
        first_sign = min((c["rel_s"] for c in chron), default=0.0)
        self.stats["incidents"] = int(self.stats["incidents"]) + 1  # type: ignore[arg-type]
        return Event(t, "incident", 3, {
            "reason": reason, "chronology": chron[-40:], "first_sign_before_s": abs(first_sign),
            "features": {k: round(v, 3) for k, v in self._features(t).items()},
            "score": round(self._score, 1), "speed_kmh": None if speed_kmh is None else round(speed_kmh, 1)})

    def _refine_norm(self, t: float) -> None:
        """За 10 с калібрування людина кліпає 2-3 рази, тому норма частоти виходить приблизна.
        Через 90 с, якщо водій весь цей час бадьорий, один раз уточнюємо її за останні 60 с.
        """
        if self._norm_refined or self._warm_t0 is None or not self.profile.calibrated:
            return
        if self._stage > Stage.ALERT:
            self._norm_refined = True                      # вже є ознаки втоми, тоді норму не чіпаємо
            return
        if t - self._warm_t0 < 90.0:
            return
        recent = [(tt, d) for (tt, d, _lg) in self._blinks if tt >= t - 60.0]
        self._norm_refined = True
        if len(recent) >= 5:
            n = len(recent)
            self.profile.blink_rate0 = float(np.clip(0.75 * n + 0.25 * self.profile.blink_rate0, 10.0, 26.0))
            # за 10 с калібрування людина могла й не кліпнути, тоді тут лишилось значення за замовчуванням
            durs = [d for _tt, d in recent if 0.05 <= d <= 0.6]
            if len(durs) >= 5:
                med = float(np.median(durs))
                self.profile.blink_dur0 = float(np.clip(0.5 * self.profile.blink_dur0 + 0.5 * med, 0.08, 0.30))

    def _blink_rate(self, t: float) -> float:
        cov = min(60.0, max(0.0, t - (self._warm_t0 or t)))
        if cov < 20.0:
            return 0.0
        n = sum(1 for (tt, _, _) in self._blinks if tt >= t - cov)
        return n * 60.0 / cov

    def _update_pattern(self, st: EngineState, t: float) -> None:
        """Патерн кліпання (норма, сухість, втома, рідке) і тренди для інтерфейсу та журналу."""
        p = self.perclos.p80() if self.perclos.coverage_s >= 15.0 else 0.0
        info = self.series.classify(t, self.profile.blink_rate0, self.profile.blink_dur0, p, self.th.long_blink_s)
        st.blink_pattern = info.pattern
        st.ibi_s = info.ibi_med
        st.open_s = info.open_med
        st.ibi_trend = info.ibi_trend
        st.dur_trend = info.dur_trend
        st.trend_ready = info.trend_ready
        st.norm_rate = self.profile.blink_rate0
        st.norm_dur = self.profile.blink_dur0

    def _features(self, now: float) -> Dict[str, float]:
        th = self.th
        d0 = max(0.08, self.profile.blink_dur0)
        # PERCLOS переводимо в 0..1: 3 % і менше дає 0, 15 % і більше дає 1
        if self.perclos.coverage_s >= 15.0:
            p = self.perclos.p80()
            f_perclos = clip01((p - th.perclos_floor) / max(1e-6, th.perclos_drowsy - th.perclos_floor))
        else:
            f_perclos = 0.0
        # тривалість кліпань
        recent = [(d, lg) for (tt, d, lg) in self._blinks if tt >= now - 120.0]
        if len(recent) >= 4:
            med_d = float(np.median([d for d, _ in recent]))
            f_dur = clip01((med_d - 1.3 * d0) / max(0.05, th.long_blink_s - 1.3 * d0))
            long_ratio = sum(1 for _, lg in recent if lg) / len(recent)
            f_long = clip01(long_ratio / 0.30)
            f_blink = max(f_dur, f_long)
        else:
            n_long = sum(1 for _, lg in recent if lg)
            f_blink = clip01(n_long / 3.0)
        # події за вікно: 2 мікросни за 5 хв, 3 позіхання за 10 хв або 3 кивки за 5 хв дають 1
        f_micro = clip01(self._micro.count(now, weighted=True) / 2.0)
        f_yawn = clip01(self._yawns.count(now) / 3.0)
        f_nod = clip01(self._nods.count(now) / 3.0)
        rate = self._blink_rate(now)
        if rate > 0:
            r0 = max(8.0, self.profile.blink_rate0)
            f_rate = clip01((abs(rate - r0) / r0 - 0.35) / 0.8)
        else:
            f_rate = 0.0
        if self.series.pattern == DRY:
            f_rate = 0.0        # часте коротке кліпання буває від сухих очей, тому на втому його не списуємо
        return {"perclos": f_perclos, "blink": f_blink, "micro": f_micro,
                "yawn": f_yawn, "nod": f_nod, "rate": f_rate}

    # Прогноз: за нахилом індексу за останні 4 хв рахуємо, через скільки секунд він дійде до 70 ("Критично").
    def _update_eta(self, t: float) -> Optional[float]:
        if t - self._last_trend_t >= 1.0:
            self._last_trend_t = t
            self._trend.append((t, self._score))
            while self._trend and self._trend[0][0] < t - 240.0:
                self._trend.popleft()
        if len(self._trend) < 60 or self._stage >= Stage.CRITICAL:
            return None
        arr = np.array(self._trend)
        if arr[-1, 0] - arr[0, 0] < 90.0:
            return None
        slope = linear_slope(arr[:, 0], arr[:, 1])  # як швидко росте індекс, балів за секунду
        if slope * 60.0 < 0.8:
            return None
        eta = (self.fu.stage_up[2] - self._score) / slope
        return float(min(3600.0, max(0.0, eta))) if eta < 3600.0 else None

    def _adapt_floor(self) -> None:
        """Підправляє "підлогу" EAR (закрите око) за найменшими EAR у справжніх кліпаннях, якщо калібрування було неточне."""
        if len(self._blink_min_ears) < 8:
            return
        cand = float(np.median(self._blink_min_ears))
        op = self.profile.ear_open
        new = 0.9 * self.profile.ear_floor + 0.1 * cand
        self.profile.ear_floor = float(min(max(new, 0.12 * op, 0.03), 0.33 * op))

    # Повільно підлаштовуємо EAR відкритого ока під поточні умови, але в межах 0,9-1,15 від калібрування.
    def _adapt_baseline(self) -> None:
        if self._stage > Stage.TIRED or self.blink.closed or len(self._ear_win) < 100:
            return
        if self._ear_win.items[-1][0] - self._ear_win.items[0][0] < 30.0:
            return
        p85 = self._ear_win.percentile(85.0, self.profile.ear_open)
        base = self.profile_cal.ear_open
        cur = self.profile.ear_open
        rate = 0.05 if p85 > cur else 0.01
        new = cur + rate * (p85 - cur)
        self.profile.ear_open = float(min(max(new, 0.9 * base), 1.15 * base))

    def _personal_thresholds(self) -> Tuple[float, float]:
        """Повертає (поріг попередження, поріг мікросну) у секундах з урахуванням особистої тривалості кліпання d0."""
        th = self.th
        d0 = float(self.profile.blink_dur0) if self.profile.calibrated else 0.0
        warn = max(th.warn_closure_s, min(0.8, 2.0 * d0))
        micro = max(th.microsleep_s, min(1.0, warn + 0.2))
        return warn, micro

    def _asleep_out_of_frame(self, st: EngineState) -> bool:
        """Чи обличчя зникло саме тоді, коли водій засинав (голова впала).

        Так вважаємо, якщо перед зникненням очі вже були закриті довше за кліпання, або на стадії
        "Сонливість" голова йшла вниз чи очі щойно закривались. Раніше в такій ситуації тривога замовкала на 6 с.
        """
        if st.face or self._last_face_t is None or st.face_lost_s < 0.3:
            return False
        closed_long = self._last_closure_s >= self._warn_s
        dropped = self._last_pitch_d > self.th.nod_down_deg * 0.7
        recently_closed = (self._last_face_t - self._last_closed_t) < 1.0
        sleepy = self._stage >= Stage.DROWSY
        return closed_long or (sleepy and (dropped or recently_closed))

    def _alerts(self, st: EngineState, t: float, speed_kmh: Optional[float]) -> None:
        # перевіряємо від найнебезпечнішого: 3 сирена, 2 попередження, 1 нагадування
        level, reason = 0, ""
        moving = speed_kmh is None or speed_kmh > 5.0
        # Гучна тривога звучить, поки очі закриті або щойно відкрились, потім тільки рідкі нагадування.
        recently_closed = (t - self._last_closed_t) < 3.0
        if st.eyes_closed and self.blink._micro_sent:
            level, reason = 3, "microsleep"
        elif self._asleep_out_of_frame(st) and moving:
            level, reason = 3, "head_drop"            # заснув і голова впала з кадру, тривога не вимикається
        elif st.stage == Stage.CRITICAL and recently_closed:
            level, reason = 3, "critical"
        elif (st.eyes_closed and st.closure_s >= self._warn_s and self.blink.recent_deep(t, 0.3)
              and st.openness < self.th.blink_enter and not self.blink.mouth_open):
            level, reason = 2, "eyes_closing"        # раннє попередження ще до мікросну
        elif st.stage == Stage.CRITICAL:
            level, reason = 1, "critical_rest"
        elif st.face_lost_s >= self.th.face_lost_alarm_s and moving:
            level, reason = 3, "face_lost"
        elif st.stage == Stage.DROWSY and recently_closed:
            level, reason = 2, "drowsy"
        elif st.stage == Stage.DROWSY:
            level, reason = 1, "drowsy_rest"
        elif st.distraction and (speed_kmh is None or speed_kmh >= self.th.distraction_min_kmh):
            level, reason = 2, "distraction"        # погляд поза дорогою ≥ 3 с або серія поглядів 10 с за 30 с
        elif st.stage == Stage.TIRED and self._tired_prev_alert < Stage.TIRED:
            level, reason = 1, "tired"
        elif st.drive_s / 60.0 >= self.fu.break_after_min and (t - self._last_break_t) >= 600.0:
            self._last_break_t = t                  # нагадування про перерву раз на 10 хв
            level, reason = 1, "break"
        self._tired_prev_alert = st.stage
        st.alert_level, st.alert_reason = level, reason

    # --- підсумок сесії ---
    def summary(self) -> Dict[str, object]:
        out = dict(self.stats)
        out["totals"] = dict(self._totals)
        out["profile"] = self.profile_cal.to_dict()
        fs, fc = self.stats["first_tired"], self.stats["first_critical"]
        ms = self.stats["first_microsleep"]
        end = fc if fc is not None else ms
        if fs is not None and end is not None:
            out["tired_to_critical_s"] = round(float(end) - float(fs), 1)
        return out

    def pop_pending_incident(self) -> Optional[Event]:
        inc, self._pending_incident = self._pending_incident, None
        return inc
