"""Детектори окремих ознак: кліпання й мікросон, PERCLOS, позіхання, рухи голови."""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np

from .config import ThresholdCfg
from .core_types import Event


# ============================================================================
# Кліпання / тривале закриття очей
# ============================================================================
class BlinkDetector:
    """Кліпання як автомат з двома станами (відкрите й закрите око) з гістерезисом.

    Кліпання починається, коли відкритість o падає нижче blink_enter (0,50), і закінчується, коли o
    піднімається вище blink_exit (0,65). Момент початку й кінця уточнюємо лінійною інтерполяцією між
    кадрами, бо при 10-15 к/с один кадр триває вже 70-100 мс.

    Щоб не було хибних спрацювань (косоокість, погляд униз, шум, відблиски окулярів):
      * кліпання рахуємо, тільки якщо хоч в одному кадрі око закрилось глибоко (o < closed_p70),
        а в довгому закритті таких кадрів має бути від 50 %;
      * якщо закриття триває понад 0,45 с, а глибоких кадрів менше 30 %, це косоокість, закриття скасовуємо;
      * мікросон і сон ставимо, тільки коли у вікні microsleep_s (або sleep_s) від 70 % кадрів глибоко
        закриті і середня відкритість менша за 0,3, тоді окремі викиди шуму не зливаються в довге закриття;
      * довге закриття закінчуємо, коли око відкрите вже 0,1 с поспіль.
    """

    SQUINT_AFTER_S = 0.45
    EXIT_DEBOUNCE_S = 0.10
    SUSTAIN_FRAC = 0.70
    SUSTAIN_MEAN = 0.30

    def __init__(self, th: ThresholdCfg) -> None:
        self.th = th
        self.reset()

    def reset(self) -> None:
        self.closed = False
        self.t_start = 0.0
        self.min_open = 1.0
        self._n = 0
        self._n_deep = 0
        self._prev_t: Optional[float] = None
        self._prev_o = 1.0
        self._micro_sent = False
        self._sleep_sent = False
        self.micro_s: Optional[float] = None   # особистий поріг мікросну з калібрування, None означає брати з налаштувань
        self.mouth_open = False                # людина позіхає: очі мружаться, і це не мікросон
        self._invalid_since: Optional[float] = None
        self._suppressed = False
        self._exit_t0: Optional[float] = None
        self._win: Deque[Tuple[float, float]] = deque()

    def cancel(self) -> None:
        """Скасовує закриття без жодної події, коли повік уже не видно (голова сильно повернута).
        Що було з очима, поки камера їх не бачила, ми не знаємо, тому не рахуємо ні кліпання, ні мікросну.
        """
        self.closed = False
        self._exit_t0 = None
        self._micro_sent = self._sleep_sent = False
        self._suppressed = False
        self._win.clear()
        self._prev_t = None

    def closure_elapsed(self, now: float) -> float:
        return max(0.0, now - self.t_start) if self.closed else 0.0

    @staticmethod
    def _cross_time(t0: float, o0: float, t1: float, o1: float, thr: float) -> float:
        if abs(o1 - o0) < 1e-6:
            return t1
        a = (thr - o0) / (o1 - o0)
        a = min(max(a, 0.0), 1.0)
        return t0 + a * (t1 - t0)

    def _sustained(self, now: float, span: float) -> bool:
        """Чи тримались очі глибоко закритими протягом останніх span секунд."""
        lim = now - span
        vals = [o for (tt, o) in self._win if tt >= lim]
        if len(vals) < 3 or self._win[0][0] > lim + 0.2:
            return False
        arr = np.asarray(vals)
        return bool(np.mean(arr < self.th.closed_p70) >= self.SUSTAIN_FRAC and float(arr.mean()) < self.SUSTAIN_MEAN)

    def recent_deep(self, now: float, span: float = 0.5) -> bool:
        return self.closed and self._sustained(now, span)

    def _exit_ready(self, t: float, prev_t: Optional[float], prev_o: float, o: float, el: float) -> bool:
        if el < 0.4:
            return True
        if self._exit_t0 is None:
            self._exit_t0 = (self._cross_time(prev_t, prev_o, t, o, self.th.blink_exit) if prev_t is not None else t)
        return (t - self._exit_t0) >= self.EXIT_DEBOUNCE_S

    def update(self, t: float, o: float, valid: bool) -> List[Event]:
        out: List[Event] = []
        th = self.th
        if not valid:
            if self._invalid_since is None:
                self._invalid_since = t
            if self.closed and (t - self._invalid_since) > 0.6:
                self.reset()  # обличчя пропало посеред закриття, скидаємо без події
            self._prev_t = None
            return out
        self._invalid_since = None
        prev_t, prev_o = self._prev_t, self._prev_o
        self._win.append((t, o))
        lim = t - (th.sleep_s + 0.3)
        while self._win and self._win[0][0] < lim:
            self._win.popleft()
        if self._suppressed and o > th.blink_exit:
            self._suppressed = False

        if not self.closed:
            if o < th.blink_enter and (not self._suppressed or o < th.closed_p70):
                self.closed = True
                self._suppressed = False
                self.t_start = self._cross_time(prev_t, prev_o, t, o, th.blink_enter) if prev_t is not None else t
                self.min_open = o
                self._n = 1
                self._n_deep = 1 if o < th.closed_p70 else 0
                self._micro_sent = self._sleep_sent = False
                self._exit_t0 = None
        else:
            self.min_open = min(self.min_open, o)
            self._n += 1
            if o < th.closed_p70:
                self._n_deep += 1
            if o <= th.blink_exit:
                self._exit_t0 = None
            el = t - self.t_start
            if o > th.blink_exit and self._exit_ready(t, prev_t, prev_o, o, el):
                t_end = self._exit_t0 if self._exit_t0 is not None else (
                    self._cross_time(prev_t, prev_o, t, o, th.blink_exit) if prev_t is not None else t)
                dur = max(0.0, t_end - self.t_start)
                frac = self._n_deep / max(1, self._n)
                # справжнє кліпання: хоч один глибокий кадр, а в довгому закритті глибоких має бути від половини
                genuine = self._n_deep >= 1 and (dur < th.long_blink_s or frac >= 0.5)
                if dur >= th.min_blink_s and genuine:
                    out.append(Event(t_end, "blink", 0, {
                        "dur": round(dur, 3), "min_open": round(self.min_open, 3),
                        "long": bool(dur >= th.long_blink_s),
                        "micro": bool(self._micro_sent),
                        "t_start": round(self.t_start, 3)}))
                self.closed = False
                self._exit_t0 = None
            elif el > self.SQUINT_AFTER_S and self._n >= 4 and (self._n_deep / self._n) < 0.3:
                # це косоокість або погляд униз, повіки насправді не закриті
                self.closed = False
                self._suppressed = True
            else:
                ms = self.micro_s or th.microsleep_s
                if self.mouth_open:
                    ms = max(ms, th.sleep_s)        # коли позіхає, тривога тільки на справді довге закриття (2 с)
                if not self._micro_sent and el >= ms and self._sustained(t, ms):
                    self._micro_sent = True
                    out.append(Event(t, "microsleep", 3, {"dur": round(el, 3)}))
                if not self._sleep_sent and el >= th.sleep_s and self._sustained(t, th.sleep_s):
                    self._sleep_sent = True
                    out.append(Event(t, "sleep", 3, {"dur": round(el, 3)}))
        self._prev_t, self._prev_o = t, o
        return out


# ============================================================================
# PERCLOS
# ============================================================================
class PerclosCalculator:
    """PERCLOS: частка часу за останні 60 с, коли око закрите хоча б на 80 % (P80), і так само для 70 % (P70).

    Кожен кадр важить стільки, скільки часу пройшло від попереднього (але не більше 0,25 с), тому нерівна
    частота кадрів не псує результат. Кадри без обличчя або з перекритими очима (темні окуляри) не рахуємо.
    """

    def __init__(self, th: ThresholdCfg) -> None:
        self.th = th
        self.items: Deque[Tuple[float, float, int, int]] = deque()  # (час, dt, закрите на 80 %, закрите на 70 %)
        self._prev_t: Optional[float] = None
        self.sum_dt = 0.0
        self.sum80 = 0.0
        self.sum70 = 0.0

    def reset(self) -> None:
        self.items.clear()
        self._prev_t = None
        self.sum_dt = self.sum80 = self.sum70 = 0.0

    def update(self, t: float, o: float, valid: bool) -> None:
        dt = 0.0
        if self._prev_t is not None:
            dt = min(max(0.0, t - self._prev_t), 0.25)
        self._prev_t = t
        if valid and dt > 0:
            c80 = 1 if o < self.th.closed_p80 else 0
            c70 = 1 if o < self.th.closed_p70 else 0
            self.items.append((t, dt, c80, c70))
            self.sum_dt += dt
            self.sum80 += dt * c80
            self.sum70 += dt * c70
        lim = t - self.th.perclos_window_s
        while self.items and self.items[0][0] < lim:
            _, d, a, b = self.items.popleft()
            self.sum_dt -= d
            self.sum80 -= d * a
            self.sum70 -= d * b
        if self.sum_dt < 1e-6:
            self.sum_dt = self.sum80 = self.sum70 = 0.0

    @property
    def coverage_s(self) -> float:
        return self.sum_dt

    def p80(self) -> float:
        return max(0.0, self.sum80) / self.sum_dt if self.sum_dt > 1e-6 else 0.0

    def p70(self) -> float:
        return max(0.0, self.sum70) / self.sum_dt if self.sum_dt > 1e-6 else 0.0


# ============================================================================
# Позіхання
# ============================================================================
class YawnDetector:
    """Позіхання: рот широко відкритий (MAR вище порогу) довше 1,5 с. Коли людина говорить чи всміхається,
    рот відкривається менше й ненадовго, тому це сюди не потрапляє.
    """

    def __init__(self, th: ThresholdCfg) -> None:
        self.th = th
        self.mar_closed = 0.05
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.t_start = 0.0
        self._emitted = False
        self._last_end = -1e9
        self._last_valid_t = -1e9

    def set_baseline(self, mar_closed: float) -> None:
        self.mar_closed = max(0.0, min(0.3, mar_closed))

    @property
    def open_thr(self) -> float:
        return max(self.th.yawn_mar_abs, self.mar_closed + self.th.yawn_mar_delta)

    def update(self, t: float, mar: float, valid: bool) -> List[Event]:
        out: List[Event] = []
        if not valid:
            if self.active and (t - self._last_valid_t) > 1.0:
                last_end = self._last_end                    # обличчя зникло посеред позіхання, скидаємо, щоб не зависнути в цьому стані
                self.reset()
                self._last_end = last_end
            return out
        self._last_valid_t = t
        thr = self.open_thr
        if not self.active:
            if mar > thr and (t - self._last_end) > self.th.yawn_cooldown_s:
                self.active = True
                self.t_start = t
                self._emitted = False
        else:
            if mar < thr * self.th.yawn_exit_ratio:
                self.active = False
                self._last_end = t
            elif not self._emitted and (t - self.t_start) >= self.th.yawn_min_s:
                self._emitted = True
                out.append(Event(t, "yawn", 1, {"mar": round(mar, 3)}))
        return out


# ============================================================================
# Голова
# ============================================================================
class HeadMonitor:
    """Рухи голови відносно нейтрального положення з калібрування.

    nod: кивок сонної людини, голова опускається й різко підкидається або опущена з закритими очима;
    head_down: голова опущена 3 с і більше з відкритими очима (дивиться в телефон), це відволікання;
    look_away: голова повернута вбік 3 с і більше, теж відволікання.
    """

    def __init__(self, th: ThresholdCfg) -> None:
        self.th = th
        self.reset()

    def reset(self) -> None:
        self.down = False
        self.t_down = 0.0
        self.peak = 0.0
        self.t_peak = 0.0
        self._open_sum = 0.0
        self._open_n = 0
        self._nod_live = False
        self._hd_sent = False
        self.away = False
        self.t_away = 0.0
        self._away_sent = False
        self.state = ""   # "", "look_away", "head_down"

    def update(self, t: float, dpitch: float, dyaw: float, openness: float, valid: bool) -> List[Event]:
        out: List[Event] = []
        th = self.th
        if not valid:
            return out
        # --------- нахил вниз ---------
        if not self.down:
            if dpitch > th.nod_down_deg:
                self.down = True
                self.t_down = t
                self.peak = dpitch
                self.t_peak = t
                self._open_sum = openness
                self._open_n = 1
                self._nod_live = False
                self._hd_sent = False
        else:
            if dpitch > self.peak:
                self.peak, self.t_peak = dpitch, t
            self._open_sum += openness
            self._open_n += 1
            dur = t - self.t_down
            mean_open = self._open_sum / max(1, self._open_n)
            if dpitch < th.nod_down_deg * 0.5:  # голова повернулась
                self.down = False
                recover = max(1e-3, t - self.t_peak)
                down_t = max(1e-3, self.t_peak - self.t_down)
                rec_speed = self.peak / recover
                asym = rec_speed / max(1e-3, self.peak / down_t)
                # кивок сонної людини: або очі закриті, або голова повільно впала й різко підскочила назад
                eyes_shut = mean_open < 0.45
                slow_drop = (self.peak >= 14.0 and down_t >= 0.4 and asym >= 1.5 and mean_open < 0.75)
                if th.nod_min_s <= dur <= 8.0 and not self._nod_live and (eyes_shut or slow_drop):
                    out.append(Event(t, "nod", 2, {"dur": round(dur, 2), "peak": round(self.peak, 1),
                                                   "eyes": round(mean_open, 2), "snap": round(rec_speed, 1)}))
            else:
                if dur >= th.nod_min_s and mean_open < 0.4 and not self._nod_live:
                    self._nod_live = True
                    out.append(Event(t, "nod", 2, {"dur": round(dur, 2), "peak": round(self.peak, 1),
                                                   "eyes": round(mean_open, 2), "live": True}))
                if dur >= th.head_down_s and mean_open >= 0.5 and not self._hd_sent:
                    self._hd_sent = True
                    out.append(Event(t, "head_down", 1, {"dur": round(dur, 2)}))
        # --------- поворот убік ---------
        if not self.away:
            if abs(dyaw) > th.look_away_deg:
                self.away = True
                self.t_away = t
                self._away_sent = False
        else:
            if abs(dyaw) < th.look_away_deg * 0.6:
                self.away = False
            elif not self._away_sent and (t - self.t_away) >= th.look_away_s:
                self._away_sent = True
                out.append(Event(t, "look_away", 1, {"yaw": round(dyaw, 1)}))
        # Стан відволікання вмикаємо тільки після 3 с (як у Euro NCAP). Коротші погляди в дзеркала
        # й на світлофор це звичайне водіння. Раніше поріг був 1,5 с, і програма сварила за кожен погляд у дзеркало.
        if self.away and (t - self.t_away) >= th.look_away_s:
            self.state = "look_away"
        elif self.down and (t - self.t_down) >= th.head_down_s and (self._open_sum / max(1, self._open_n)) >= 0.5:
            self.state = "head_down"
        else:
            self.state = ""
        return out

    def off_road(self, openness: float) -> bool:
        """Чи погляд зараз поза дорогою (голова вбік або вниз з відкритими очима), це для VATS."""
        return bool(self.away or (self.down and openness >= 0.5))
