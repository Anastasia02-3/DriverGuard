"""Цифрова обробка сигналів і зображень.

Фільтри в часі: EMA, ковзна медіана, One-Euro, фільтр Калмана, ковзні вікна. Обробка кадру: оцінка
якості, гамма-корекція, CLAHE у просторі Lab, розпізнавання ІЧ-камери.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import cv2
import numpy as np


# ============================================================================
# Фільтри в часі
# ============================================================================
class EMA:
    """Експоненційне ковзне середнє з урахуванням кроку часу: що більший dt, то сильніше важить нове значення."""

    def __init__(self, tau_s: float, init: Optional[float] = None) -> None:
        self.tau = max(1e-3, tau_s)
        self.value = init
        self._t: Optional[float] = None

    def update(self, x: float, t: float) -> float:
        if self.value is None or self._t is None:
            self.value = x
        else:
            dt = max(0.0, t - self._t)
            a = 1.0 - math.exp(-dt / self.tau)
            self.value += a * (x - self.value)
        self._t = t
        return self.value  # type: ignore[return-value]


class MedianFilter:
    """Ковзна медіана з n останніх значень, прибирає поодинокі викиди.

    До відкритості очей її навмисно не застосовуємо: при 15 к/с кліпання триває 1-2 кадри,
    і медіана з 3 стирає його так само, як шум.
    """

    def __init__(self, n: int = 3) -> None:
        self.buf: Deque[float] = deque(maxlen=max(1, n))

    def update(self, x: float) -> float:
        self.buf.append(x)
        return float(np.median(self.buf))

    def reset(self) -> None:
        self.buf.clear()


class OneEuroFilter:
    """One-Euro фільтр (Casiez та ін., 2012) для кутів голови.

    Коли голова рухається швидко, фільтр майже не запізнюється, а коли повільно, сильно згладжує тремтіння.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: Optional[float] = None
        self._dx = 0.0
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x = None
        self._t = None
        self._dx = 0.0

    def update(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t, self._dx = x, t, 0.0
            return x
        dt = t - self._t
        if dt <= 0:
            return self._x
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx += a_d * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)  # швидкий рух дає вищу частоту зрізу і менше запізнення
        a = self._alpha(cutoff, dt)
        self._x += a * (x - self._x)
        self._t = t
        return self._x


class Kalman1D:
    """Фільтр Калмана зі станом [значення, швидкість зміни], ним згладжуємо швидкість авто.

    Вимірювання приходять з GPS чи OBD, а на виході згладжена швидкість і заодно прискорення.
    """

    def __init__(self, q: float = 4.0, r: float = 1.0) -> None:
        self.q = q          # дисперсія шуму процесу (км/год/с)^2
        self.r = r          # дисперсія шуму вимірювання (км/год)^2
        self.x = np.zeros(2)
        self.P = np.eye(2) * 100.0
        self._t: Optional[float] = None
        self.initialized = False

    def reset(self) -> None:
        self.__init__(self.q, self.r)  # type: ignore[misc]

    def update(self, z: float, t: float) -> Tuple[float, float]:
        if not self.initialized or self._t is None:
            self.x = np.array([z, 0.0])
            self.P = np.diag([self.r, 25.0])
            self._t = t
            self.initialized = True
            return float(self.x[0]), 0.0
        dt = max(1e-3, t - self._t)
        self._t = t
        F = np.array([[1.0, dt], [0.0, 1.0]])
        G = np.array([[0.5 * dt * dt], [dt]])
        Q = (G @ G.T) * self.q
        # прогноз: нове значення = старе + швидкість * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        # корекція виміром z: K каже, наскільки вірити виміру, а наскільки прогнозу
        H = np.array([[1.0, 0.0]])
        S = float((H @ self.P @ H.T)[0, 0]) + self.r
        K = (self.P @ H.T) / S
        y = z - float((H @ self.x)[0])
        self.x = self.x + (K.flatten() * y)
        self.P = (np.eye(2) - K @ H) @ self.P
        return float(self.x[0]), float(self.x[1])


class TimeWindow:
    """Значення з часовими мітками, старші за span_s секунд викидаються самі."""

    def __init__(self, span_s: float) -> None:
        self.span = span_s
        self.items: Deque[Tuple[float, float]] = deque()

    def add(self, t: float, v: float) -> None:
        self.items.append((t, v))
        self.prune(t)

    def prune(self, now: float) -> None:
        lim = now - self.span
        while self.items and self.items[0][0] < lim:
            self.items.popleft()

    def values(self) -> np.ndarray:
        return np.array([v for _, v in self.items], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.items)

    def percentile(self, q: float, default: float = 0.0) -> float:
        if not self.items:
            return default
        return float(np.percentile(self.values(), q))


class EventCounter:
    """Скільки подій було за останні span_s секунд (можна з вагами)."""

    def __init__(self, span_s: float) -> None:
        self.span = span_s
        self.items: Deque[Tuple[float, float]] = deque()  # (t, вага)

    def add(self, t: float, weight: float = 1.0) -> None:
        self.items.append((t, weight))

    def count(self, now: float, weighted: bool = False) -> float:
        lim = now - self.span
        while self.items and self.items[0][0] < lim:
            self.items.popleft()
        if weighted:
            return float(sum(w for _, w in self.items))
        return float(len(self.items))


def linear_slope(ts: np.ndarray, ys: np.ndarray) -> float:
    """Нахил прямої за методом найменших квадратів: на скільки y змінюється за одиницю t."""
    if len(ts) < 3:
        return 0.0
    tm = ts - ts.mean()
    den = float((tm * tm).sum())
    if den < 1e-9:
        return 0.0
    return float((tm * (ys - ys.mean())).sum() / den)


def clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


# ============================================================================
# Просторова обробка кадру
# ============================================================================
@dataclass
class FrameQuality:
    brightness: float = 128.0     # середня яскравість 0..255
    contrast: float = 50.0        # СКВ яскравості
    sharpness: float = 100.0      # дисперсія лапласіана
    overexposed: float = 0.0      # частка пересвічених пікселів
    underexposed: float = 0.0     # частка дуже темних пікселів
    is_ir: bool = False           # майже сіре зображення, як з ІЧ-камери
    low_light: bool = False
    backlit: bool = False
    score: float = 1.0            # загальна оцінка якості 0..1

    def label(self) -> str:
        flags = []
        if self.is_ir:
            flags.append("IR")
        if self.low_light:
            flags.append("LOW-LIGHT")
        if self.overexposed > 0.25:
            flags.append("OVEREXP")
        if self.backlit:
            flags.append("BACKLIT")
        if self.sharpness < 25:
            flags.append("BLUR")
        return ",".join(flags) if flags else "OK"


class ImageEnhancer:
    """Попередня обробка кадру: гамма-корекція, CLAHE в Lab і легке розмиття від шуму, коли треба."""

    def __init__(self, mode: str = "auto") -> None:
        self.mode = mode
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._lut_cache: dict = {}

    def analyze(self, frame: np.ndarray) -> FrameQuality:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            diff = float(np.mean(np.abs(small[:, :, 0].astype(np.int16) - small[:, :, 2].astype(np.int16))))
            is_ir = diff < 4.0  # синій і червоний канали майже однакові, тобто картинка сіра
        else:
            gray = small
            is_ir = True
        mean, std = cv2.meanStdDev(gray)
        mean_v, std_v = float(mean[0][0]), float(std[0][0])
        lap = cv2.Laplacian(gray, cv2.CV_64F)  # різкість: дисперсія лапласіана
        sharp = float(lap.var())
        over = float(np.mean(gray > 245))
        under = float(np.mean(gray < 25))
        # контрове світло (вікно за спиною): центр кадру темніший за краї
        h, w = gray.shape
        centre = float(np.mean(gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]))
        border = (float(np.mean(gray)) * h * w - centre * (h // 2) * (w // 2)) / max(1, h * w - (h // 2) * (w // 2))
        backlit = border - centre > 45.0
        low = mean_v < 70.0
        score = 1.0
        if low:
            score -= min(0.4, (70.0 - mean_v) / 150.0)
        if over > 0.25:
            score -= 0.2
        if backlit:
            score -= 0.2
        if std_v < 25:
            score -= 0.15
        return FrameQuality(mean_v, std_v, sharp, over, under, is_ir, low, backlit, max(0.0, min(1.0, score)))

    def _gamma_lut(self, gamma: float) -> np.ndarray:
        key = round(gamma, 2)
        lut = self._lut_cache.get(key)
        if lut is None:
            inv = 1.0 / key
            lut = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
            if len(self._lut_cache) > 64:
                self._lut_cache.clear()
            self._lut_cache[key] = lut
        return lut

    def enhance(self, frame: np.ndarray, q: Optional[FrameQuality] = None) -> np.ndarray:
        if self.mode == "off":
            return frame
        if q is None:
            q = self.analyze(frame)
        out = frame
        need_gamma = None
        if q.low_light:
            # гаму підбираємо так, щоб середня яскравість стала ~115
            m = max(8.0, q.brightness)
            need_gamma = math.log(m / 255.0) / math.log(115.0 / 255.0) if m < 115 else 1.0
            need_gamma = max(1.0, min(2.8, need_gamma))
        elif q.overexposed > 0.25 or q.brightness > 190:
            need_gamma = 0.75
        if self.mode == "always" and need_gamma is None:
            need_gamma = 1.0
        if need_gamma is not None and abs(need_gamma - 1.0) > 0.05:
            out = cv2.LUT(out, self._gamma_lut(need_gamma))
        use_clahe = self.mode == "always" or q.contrast < 38.0 or q.backlit or q.low_light
        if use_clahe:
            if out.ndim == 3 and not q.is_ir:
                lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
                out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                g = self._clahe.apply(g)
                out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if frame.ndim == 3 else g
        if q.low_light and q.sharpness < 40:
            out = cv2.GaussianBlur(out, (3, 3), 0)  # при слабкому світлі матриця шумить, трохи розмиваємо
        return out


def ensure_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame
