"""Ряди кліпання: як міняються інтервали, і як відрізнити втому від сухих очей.

Кожне кліпання це подія (початок, тривалість, глибина). З послідовності кліпань будуємо ряди:

  * інтервал між кліпаннями (ІМК): від початку одного кліпання до початку наступного, с;
  * тривалість відкритих очей: від кінця одного кліпання до початку наступного, с;
  * тривалість закриття (саме кліпання), с;
  * частота кліпань за ковзне вікно, 1/хв.

Ідея від викладача: сама частота кліпання мало що каже, бо вона росте й від сухого повітря, диму,
яскравого світла чи екрана. Тому дивимось на форму ряду:

  норма: частота біля особистої норми, кліпання короткі;
  сухість: кліпає частіше за норму, але коротко, PERCLOS малий; це не втома, і вагу частоти гасимо;
  втома: кліпання довші за норму (повіки закриваються повільно), багато довгих, великий PERCLOS,
         інтервал ширшає, а відкритий стан коротшає;
  рідке: кліпає рідше за норму (пильно дивиться, зосереджений), це просто інформація.

Модуль працює зі звичайними списками чисел і не залежить від камери, тому його легко перевіряти тестами.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from .dsp import linear_slope

NONE = "none"          # даних ще замало
NORMAL = "normal"
DRY = "dry"
FATIGUE = "fatigue"
RARE = "rare"
PATTERNS = (NONE, NORMAL, DRY, FATIGUE, RARE)

# Від сухого повітря, пилу, вітру чи диму рогівка подразнюється, і людина кліпає частіше, але так само коротко.
# У втомленої людини якраз кліпання довшає. Наскільки частіше, за дослідженнями:
#   * вологість 10 % замість 45 %: 46 замість 32 кліпань/хв, тобто +44 % (Ito, Takada, 2023);
#   * подразники в повітрі (продукти окиснення, ppb): +21...42 % (Klenø, Wolkoff, 2004);
#   * хвороба "сухе око": інтервал між кліпаннями 1,5 с замість 4,0 с, тобто в 2,7 раза частіше (Tsubota, 1996).
# Програма бере +50 % до особистої норми. З такої частоти коротке кліпання вважаємо сухістю (поріг DRY),
# і з цією ж частотою інтерфейс малює другу еталонну синусоїду "сухе повітря, пил".
DRY_RATE_FACTOR = 1.5


@dataclass
class BlinkRec:
    t0: float          # початок кліпання, с
    dur: float         # тривалість закриття, с
    depth: float = 0.0  # мінімальна відкритість під час кліпання (0 означає повністю закрите)

    @property
    def t1(self) -> float:
        return self.t0 + self.dur


@dataclass
class PatternInfo:
    pattern: str = NONE
    n: int = 0                     # кліпань у вікні
    rate: float = 0.0              # 1/хв
    dur_med: float = 0.0           # медіана тривалості закриття, с
    ibi_med: float = 0.0           # медіана інтервалу між кліпаннями, с
    open_med: float = 0.0          # медіана тривалості відкритих очей, с
    ibi_trend: float = 0.0         # зміна інтервалу, с за хвилину (більше 0, коли кліпає рідше)
    dur_trend: float = 0.0         # зміна тривалості кліпання, мс за хвилину (більше 0, коли кліпання довшає)
    open_trend: float = 0.0        # зміна тривалості відкритих очей, с за хвилину
    trend_ready: bool = False


class BlinkSeries:
    """Накопичує кліпання та відповідає, який зараз патерн кліпання."""

    def __init__(self, keep_s: float = 1800.0, window_s: float = 60.0, trend_s: float = 300.0,
                 hold_s: float = 8.0) -> None:
        self.keep_s = keep_s
        self.window_s = window_s
        self.trend_s = trend_s
        self.hold_s = hold_s
        self.reset()

    def reset(self) -> None:
        self._b: Deque[BlinkRec] = deque()
        self._t_ref: Optional[float] = None
        self.pattern = NONE
        self._cand = NONE
        self._cand_t = 0.0
        self.info = PatternInfo()

    # --- вхід ---
    def add(self, t0: float, dur: float, depth: float = 0.0) -> None:
        if self._t_ref is None:
            self._t_ref = t0
        if self._b and t0 <= self._b[-1].t0:
            return                              # дубль або порушений порядок
        self._b.append(BlinkRec(float(t0), float(dur), float(depth)))
        lim = t0 - self.keep_s
        while self._b and self._b[0].t0 < lim:
            self._b.popleft()

    def __len__(self) -> int:
        return len(self._b)

    # --- ряди ---
    def records(self) -> List[BlinkRec]:
        return list(self._b)

    @staticmethod
    def intervals_of(recs: Sequence[BlinkRec]) -> Tuple[np.ndarray, np.ndarray]:
        """(час, інтервал між кліпаннями), час береться за початком пізнішого кліпання."""
        if len(recs) < 2:
            return np.zeros(0), np.zeros(0)
        t0 = np.array([r.t0 for r in recs])
        return t0[1:], np.diff(t0)

    @staticmethod
    def open_of(recs: Sequence[BlinkRec]) -> Tuple[np.ndarray, np.ndarray]:
        """(час, тривалість відкритих очей): від кінця кліпання до початку наступного."""
        if len(recs) < 2:
            return np.zeros(0), np.zeros(0)
        t0 = np.array([r.t0 for r in recs])
        t1 = np.array([r.t1 for r in recs])
        y = t0[1:] - t1[:-1]
        return t0[1:], np.maximum(y, 0.0)

    @staticmethod
    def closures_of(recs: Sequence[BlinkRec]) -> Tuple[np.ndarray, np.ndarray]:
        if not recs:
            return np.zeros(0), np.zeros(0)
        return np.array([r.t0 for r in recs]), np.array([r.dur for r in recs])

    @staticmethod
    def rate_series_of(recs: Sequence[BlinkRec], t_end: float, window_s: float = 60.0,
                       step_s: float = 5.0, t_begin: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Частота кліпань (1/хв) у ковзному вікні з кроком step_s, тобто як частота змінювалась у часі."""
        if not recs or t_end <= t_begin:
            return np.zeros(0), np.zeros(0)
        t0 = np.array([r.t0 for r in recs])
        grid = np.arange(t_begin + min(window_s, t_end - t_begin), t_end + 1e-9, step_s)
        out = []
        for g in grid:
            cov = min(window_s, g - t_begin)
            n = int(np.count_nonzero((t0 > g - cov) & (t0 <= g)))
            out.append(n * 60.0 / max(cov, 1e-6))
        return grid, np.array(out)

    # --- класифікація ---
    def classify(self, t: float, r0: float, d0: float, perclos: float = 0.0,
                 long_s: float = 0.40) -> PatternInfo:
        """Оновлює патерн. r0 і d0 це особиста норма: частота (1/хв) і тривалість кліпання (с)."""
        if self._t_ref is None:
            self._t_ref = t
        r0 = max(6.0, float(r0))
        d0 = max(0.06, float(d0))
        cov = min(self.window_s, max(0.0, t - self._t_ref))
        recs = [b for b in self._b if b.t0 > t - self.window_s]
        info = PatternInfo(n=len(recs))
        if cov < 30.0:
            self.info = info
            self._set(NONE, t, force=True)
            return info
        info.rate = len(recs) * 60.0 / cov
        info.dur_med = float(np.median([b.dur for b in recs])) if len(recs) >= 3 else d0
        _, ibi = self.intervals_of(recs)
        _, opn = self.open_of(recs)
        info.ibi_med = float(np.median(ibi)) if len(ibi) else 0.0
        info.open_med = float(np.median(opn)) if len(opn) else 0.0

        # тренди за останні trend_s секунд (потрібно ≥ 8 кліпань на ≥ 60 с)
        tr_recs = [b for b in self._b if b.t0 > t - self.trend_s]
        if len(tr_recs) >= 8 and (tr_recs[-1].t0 - tr_recs[0].t0) >= 60.0:
            ti, yi = self.intervals_of(tr_recs)
            to, yo = self.open_of(tr_recs)
            tc, yc = self.closures_of(tr_recs)
            info.ibi_trend = linear_slope(ti, yi) * 60.0
            info.open_trend = linear_slope(to, yo) * 60.0
            info.dur_trend = linear_slope(tc, yc) * 60.0 * 1000.0
            info.trend_ready = True

        # спершу перевіряємо втому: якщо кліпання і часті, і довгі, це втома
        n_long = sum(1 for b in recs if b.dur >= long_s)
        long_ratio = n_long / max(1, len(recs))
        slow = info.dur_med >= 1.5 * d0
        creeping = info.trend_ready and info.dur_trend >= 25.0 and info.dur_med >= 1.2 * d0
        if slow or long_ratio >= 0.25 or perclos >= 0.12 or creeping:
            raw = FATIGUE
        elif info.rate >= DRY_RATE_FACTOR * r0 and info.dur_med <= 1.25 * d0 and perclos < 0.08:
            raw = DRY
        elif info.rate <= 0.5 * r0 and info.dur_med <= 1.25 * d0:
            raw = RARE
        else:
            raw = NORMAL
        self._set(raw, t, force=(raw == FATIGUE))
        info.pattern = self.pattern
        self.info = info
        return info

    def _set(self, raw: str, t: float, force: bool = False) -> None:
        """Гістерезис: новий патерн приймаємо, коли він тримається hold_s секунд, а втому одразу."""
        if force or raw == self.pattern:
            self.pattern = raw
            self._cand = raw
            return
        if raw != self._cand:
            self._cand, self._cand_t = raw, t
        elif t - self._cand_t >= self.hold_s:
            self.pattern = raw


# ============================================================================
# "Хвиля" кліпань для графіків: у нормі рідкі провали, при сухості частіші й вузькі, при втомі широкі
# ============================================================================
def reconstruct_openness(recs: Sequence[BlinkRec], t_begin: float, t_end: float,
                         fs: float = 30.0) -> Tuple[np.ndarray, np.ndarray]:
    """Відновлює криву відкритості повік 0..1 з подій кліпання, кожне кліпання малюється провалом у формі косинуса."""
    t = np.arange(t_begin, t_end, 1.0 / fs)
    y = np.ones_like(t)
    for r in recs:
        if r.t1 < t_begin or r.t0 > t_end:
            continue
        m = (t >= r.t0) & (t <= r.t1)
        if not np.any(m):
            continue
        x = (t[m] - r.t0) / max(r.dur, 1e-3)
        dip = 0.5 * (1.0 - np.cos(2.0 * np.pi * x))          # від 0 до 1 і назад до 0
        y[m] = np.minimum(y[m], 1.0 - (1.0 - max(0.0, r.depth)) * dip)
    return t, y


def reference_wave(t: np.ndarray, rate_per_min: float, depth: float = 0.5, phase_t: float = 0.0) -> np.ndarray:
    """Еталон нормального кліпання: плавна синусоїда з частотою, як норма водія.

    1.0 означає, що очі відкриті, а 1.0-depth це момент кліпання (мінімум у кожному періоді).
    """
    f = max(1.0, float(rate_per_min)) / 60.0
    return 1.0 - depth * 0.5 * (1.0 + np.cos(2.0 * np.pi * f * (np.asarray(t, float) - phase_t)))


def dry_rate(rate_per_min: float) -> float:
    """Скільки разів за хвилину кліпає людина з нормою rate_per_min, коли очі подразнює сухе повітря чи пил.

    Наприклад, норма 17/хв дає 17 · 1,5 ≈ 26/хв, тобто інтервал 2,3 с замість 3,5 с.
    """
    return DRY_RATE_FACTOR * max(1.0, float(rate_per_min))


def dry_reference_wave(t: np.ndarray, rate_per_min: float, depth: float = 0.5, phase_t: float = 0.0) -> np.ndarray:
    """Друга еталонна синусоїда для сухого повітря чи пилу: частота в DRY_RATE_FACTOR раза більша, а глибина
    провалу така сама, як у нормі (кліпання короткі). rate_per_min це особиста норма водія.
    """
    return reference_wave(t, dry_rate(rate_per_min), depth, phase_t)


def blink_dip_depth(dur: float, d0: float) -> float:
    """Глибина провалу на графіку для кліпання тривалістю dur при особистій нормі d0.

    Звичайне кліпання (до 1,3·d0, коротке теж) дає 0,5, як провал еталонної синусоїди, тобто глибина
    показує відхилення від особистої норми. Що довше кліпання, то глибший провал, аж до 1,0 на закритті
    від max(0,5 с; 2·d0), і це вже ознака сонливості.
    """
    d0 = max(0.06, float(d0))
    lo, hi = 1.3 * d0, max(0.5, 2.0 * d0)
    return 0.5 + 0.5 * float(np.clip((float(dur) - lo) / max(1e-3, hi - lo), 0.0, 1.0))


def wave_from_blinks(recs: Sequence[BlinkRec], t: np.ndarray, d0: float = 0.14, sigma: float = 0.32) -> np.ndarray:
    """Плавна "хвиля" кліпань водія: кожне кліпання це гладкий провал (гаусіана) в момент кліпання.

    Глибину дає blink_dip_depth (норма 0,5, як в еталона, довге кліпання глибше), ширина росте з
    тривалістю. Сусідні провали беремо за максимумом, тому два кліпання поспіль лишаються двома
    окремими провалами і не злипаються в один плаский.
    """
    t = np.asarray(t, float)
    y = np.zeros_like(t)
    d0 = max(0.06, float(d0))
    for r in recs:
        mid = r.t0 + 0.5 * r.dur
        a = blink_dip_depth(r.dur, d0)
        w = sigma * min(2.5, max(0.8, (r.dur / d0) ** 0.5))
        y = np.maximum(y, a * np.exp(-0.5 * ((t - mid) / w) ** 2))
    return 1.0 - np.minimum(1.0, y)
