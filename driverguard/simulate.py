"""Модель водія з синтетичними ознаками для тестів, оцінювання і демо.

Модель зроблена за описами з літератури. У бадьорого водія 12-20 кліпань за хвилину по 100-150 мс;
коли він засинає, кліпання сповільнюються (до 400-800 мс), з'являються позіхання (3-7 с), кивки
й мікросни на 1-3 с. Це лабораторна модель, клінічних даних тут немає. Вона потрібна, щоб налагоджувати
й порівнювати алгоритми.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .geometry import pose_weighted_ear
from .tracker import Observation


# ============================================================================
# Профілі зовнішності
# ============================================================================
@dataclass
class DriverModel:
    name: str
    ear_open: float = 0.30       # EAR відкритого ока
    ear_closed: float = 0.06     # EAR закритого ока
    ear_noise: float = 0.012     # СКВ шуму вимірювання EAR
    mar_closed: float = 0.04
    blink_rate: float = 17.0     # кліпань/хв у стані бадьорості
    blink_dur: float = 0.14      # с
    pitch0: float = 6.0          # нейтральний нахил відносно моделі (від положення камери)
    yaw0: float = -3.0
    glasses: bool = False        # відблиски: випадкові викиди EAR
    dropout: float = 0.0005      # ймовірність втрати обличчя на кадр
    iod: float = 110.0


PROFILES: Dict[str, DriverModel] = {
    "european": DriverModel("european", ear_open=0.30, ear_closed=0.06),
    "narrow_eyes": DriverModel("narrow_eyes", ear_open=0.20, ear_closed=0.05, ear_noise=0.010, pitch0=4.0),
    "wide_eyes": DriverModel("wide_eyes", ear_open=0.37, ear_closed=0.09, ear_noise=0.014, pitch0=9.0),
    "glasses": DriverModel("glasses", ear_open=0.27, ear_closed=0.07, ear_noise=0.022, glasses=True, pitch0=7.0),
    "low_light": DriverModel("low_light", ear_open=0.26, ear_closed=0.06, ear_noise=0.028, dropout=0.002, pitch0=2.0),
    "slow_blinker": DriverModel("slow_blinker", ear_open=0.29, ear_closed=0.06, blink_rate=11.0, blink_dur=0.21),
}


# ============================================================================
# Дії (кліпання, позіхання, кивки, відволікання)
# ============================================================================
@dataclass
class _Act:
    kind: str                    # eyelid | mouth | pitch | yaw | squint | talk
    t0: float
    up: float                    # тривалість наростання
    hold: float
    down: float
    amp: float = 1.0
    extra: float = 0.0           # додатковий параметр (наприклад, вплив на повіки)

    @property
    def end(self) -> float:
        return self.t0 + self.up + self.hold + self.down

    def val(self, t: float) -> float:
        x = t - self.t0
        if x < 0 or x > self.up + self.hold + self.down:
            return 0.0
        if x < self.up:
            return self.amp * 0.5 * (1 - math.cos(math.pi * x / max(1e-6, self.up)))
        if x < self.up + self.hold:
            return self.amp
        y = x - self.up - self.hold
        return self.amp * 0.5 * (1 + math.cos(math.pi * y / max(1e-6, self.down)))


@dataclass
class Plan:
    """Сценарій: функція рівня сонливості L(t) від 0 до 1 і чи є відволікання."""

    name: str
    duration: float
    level: Callable[[float], float]
    distractors: bool = True       # косоокість, погляд униз, розмова, поворот голови (перевірка на хибні тривоги)
    force_micro_at: Tuple[float, ...] = ()   # моменти примусового мікросну, с

    def L(self, t: float) -> float:
        return float(min(1.0, max(0.0, self.level(t))))


def plan_alert(duration: float = 600.0, distractors: bool = True) -> Plan:
    return Plan("alert", duration, lambda t: 0.0, distractors)


def plan_progressive(duration: float = 1500.0, start: float = 120.0, ramp: float = 900.0,
                     distractors: bool = True) -> Plan:
    """Монотонна їзда: спершу бадьорість, потім сонливість поступово росте (S-подібна крива)."""
    def lv(t: float) -> float:
        if t < start:
            return 0.0
        x = min(1.0, (t - start) / ramp)
        return x * x * (3 - 2 * x)
    return Plan("progressive", duration, lv, distractors)


def plan_demo() -> Plan:
    """Коротший сценарій для демо (~3,5 хв): калібрування, бадьорість, сонливість росте, мікросон, відновлення."""
    def lv(t: float) -> float:
        if t < 22:
            return 0.0
        if t < 170:
            x = (t - 22) / 148.0
            return x * x * (3 - 2 * x)
        if t < 195:
            return 1.0
        return max(0.0, 1.0 - (t - 195) / 25.0)
    return Plan("demo", 225.0, lv, True, force_micro_at=(152.0, 168.0))


# ============================================================================
# Генератор
# ============================================================================
class SyntheticDriver:
    def __init__(self, model: DriverModel, plan: Plan, fps: float = 30.0, seed: int = 0,
                 t0: float = 0.0) -> None:
        self.m = model
        self.plan = plan
        self.fps = fps
        self.dt = 1.0 / fps
        self.rng = np.random.default_rng(seed)
        # окремий генератор для поглядів на перехресті й поворотів голови: коли додаємо ці чинники,
        # решта випадкової послідовності (кліпання, позіхання, мікросни) лишається тією самою
        self.rng_turn = np.random.default_rng(seed + 7919)
        self.t = t0
        self._t0 = t0
        self.acts: List[_Act] = []
        self._next_blink = t0 + self.rng.exponential(60.0 / model.blink_rate)
        self._forced = list(plan.force_micro_at)
        self._drop_left = 0
        self._glare_left = 0
        self._glare_scale = 1.0
        self.truth_events: List[Tuple[float, str, float]] = []   # (t, kind, dur) правильні відповіді для оцінювання

    # ---- допоміжне ----
    def _poisson(self, per_min: float) -> bool:
        return self.rng.random() < per_min / 60.0 * self.dt

    def _add(self, a: _Act, kind: Optional[str] = None) -> None:
        self.acts.append(a)
        if kind:
            self.truth_events.append((a.t0, kind, a.up + a.hold + a.down))

    def _spawn(self, t: float) -> None:
        m, rng = self.m, self.rng
        L = self.plan.L(t - self._t0)
        # --- кліпання ---
        if t >= self._next_blink:
            rate = m.blink_rate * (1.0 + 0.6 * math.sin(math.pi * min(1.0, L * 1.2)) - 0.35 * L)
            rate = max(5.0, rate)
            self._next_blink = t + rng.exponential(60.0 / rate)
            d = max(0.07, rng.normal(m.blink_dur * (1.0 + 1.8 * L), 0.02 + 0.04 * L))
            self._add(_Act("eyelid", t, 0.35 * d, 0.0, 0.65 * d, amp=1.0), None)
        # --- повільні закриття / мікросни ---
        if L > 0.2 and self._poisson(14.0 * L ** 1.5):
            h = float(rng.uniform(0.2, 0.5))
            self._add(_Act("eyelid", t, 0.12, h, 0.22), "long_closure")
        if L > 0.7 and self._poisson(3.2 * (L - 0.6)):
            h = float(rng.uniform(0.9, 2.4))
            self._add(_Act("eyelid", t, 0.14, h, 0.3), "microsleep")
        while self._forced and (t - self._t0) >= self._forced[0]:
            self._forced.pop(0)
            self._add(_Act("eyelid", t, 0.15, float(rng.uniform(1.2, 2.2)), 0.3), "microsleep")
        # --- позіхання ---
        if L > 0.15 and self._poisson(0.55 * L):
            hold = float(rng.uniform(2.0, 4.5))
            self._add(_Act("mouth", t, 0.8, hold, 1.0, amp=float(rng.uniform(0.75, 1.0))), "yawn")
            self._add(_Act("squint", t, 0.8, hold, 0.8, amp=0.45))
        # --- кивки ---
        if L > 0.4 and self._poisson(2.0 * (L - 0.3)):
            hold = float(rng.uniform(0.2, 0.9))
            self._add(_Act("pitch", t, 0.55, hold, 0.22, amp=float(rng.uniform(15, 26))), "nod")
            self._add(_Act("eyelid", t, 0.2, hold * 0.6 + 0.1, 0.3, amp=0.9))
        # --- відволікання, на які тривоги бути НЕ повинно ---
        if self.plan.distractors:
            if self._poisson(1.2):    # погляд вниз (панель приладів)
                self._add(_Act("pitch", t, 0.25, float(rng.uniform(0.6, 1.6)), 0.25, amp=float(rng.uniform(10, 20))), "glance_down")
                self._add(_Act("squint", t, 0.25, 1.4, 0.25, amp=0.30))
            if self._poisson(0.9):    # дзеркало
                self._add(_Act("yaw", t, 0.3, float(rng.uniform(0.6, 1.4)), 0.3,
                               amp=float(rng.choice([-1, 1]) * rng.uniform(25, 50)),
                               extra=float(self.rng_turn.uniform(0.6, 1.0))), "mirror")
            r2 = self.rng_turn
            if r2.random() < 0.5 / 60.0 * self.dt:   # перехрестя, світлофор, "сліпа зона": голова сильно вбік,
                self._add(_Act("yaw", t, 0.3, float(r2.uniform(0.5, 1.4)), 0.3,   # погляд до 2 с (NHTSA)
                               amp=float(r2.choice([-1, 1]) * r2.uniform(50, 70)),
                               extra=float(r2.uniform(0.6, 1.0))), "traffic_check")
            if self._poisson(0.5):    # косоокість від світла
                self._add(_Act("squint", t, 0.4, float(rng.uniform(3, 9)), 0.6, amp=float(rng.uniform(0.25, 0.4))), "squint")
            if self._poisson(0.6):    # розмова
                self._add(_Act("talk", t, 0.1, float(rng.uniform(2, 8)), 0.1, amp=float(rng.uniform(0.15, 0.3))), "talk")
            if self._poisson(0.25):   # сміх, широка усмішка
                self._add(_Act("mouth", t, 0.15, float(rng.uniform(0.4, 0.9)), 0.2, amp=0.6), "laugh")
        # скидання відблисків окулярів
        if self.m.glasses and self._glare_left <= 0 and self._poisson(5.0):
            self._glare_left = int(rng.integers(1, 4))
            self._glare_scale = float(rng.choice([0.55, 1.45]))

    # ---- основний крок ----
    def step(self) -> Observation:
        t = self.t
        self._spawn(t)
        self.acts = [a for a in self.acts if a.end > t - 0.05]
        m, rng = self.m, self.rng
        closure = 0.0
        squint = 0.0
        mouth = 0.0
        dpitch = 0.0
        dyaw = 0.0
        art_u = 0.0
        talk = 0.0
        for a in self.acts:
            v = a.val(t)
            if a.kind == "eyelid":
                closure = max(closure, v)
            elif a.kind == "squint":
                squint = max(squint, v)
            elif a.kind == "mouth":
                mouth = max(mouth, v)
            elif a.kind == "pitch":
                dpitch += v
            elif a.kind == "yaw":
                dyaw += v
                art_u = max(art_u, a.extra)
            elif a.kind == "talk" and v > 0:
                talk = max(talk, v * (0.5 + 0.5 * math.sin(2 * math.pi * 3.2 * t) ** 2))
        L = self.plan.L(t - self._t0)
        # слабке опущення повік (птоз) при сонливості
        droop = 0.22 * L
        openness = (1.0 - closure) * (1.0 - squint) * (1.0 - droop)
        openness = min(1.0, max(0.0, openness))
        ear_true = m.ear_closed + (m.ear_open - m.ear_closed) * openness
        ear_n = ear_true + rng.normal(0, m.ear_noise)
        if self._glare_left > 0:
            self._glare_left -= 1
            ear_n *= self._glare_scale
        ear_l = ear_n + rng.normal(0, m.ear_noise * 0.5)
        ear_r = ear_n + rng.normal(0, m.ear_noise * 0.5)
        mar = m.mar_closed + 0.9 * mouth + talk + abs(rng.normal(0, 0.006))
        pitch = m.pitch0 + dpitch + rng.normal(0, 0.5)
        yaw = m.yaw0 + dyaw + rng.normal(0, 0.5)
        # Поворот голови: дальнє око на зображенні вужчає (на 42° воно 16 px, а ближнє 37 px), а десь від 30°
        # MediaPipe все гірше бачить повіки, і EAR падає, ніби очі закриваються. На справжній камері 23.11 на
        # повороті 58-63° середній EAR упав з 0,33 до 0,11-0,18. У моделі це зроблено для обох очей.
        ya = abs(yaw)
        w_near = m.iod * 0.3 * math.cos(math.radians(0.5 * ya))
        w_far = m.iod * 0.3 * max(0.05, math.cos(math.radians(min(89.0, 1.6 * ya))))
        k_art = min(1.0, max(0.0, (ya - 30.0) / 30.0)) * (art_u if art_u > 0 else 0.8)
        f_near, f_far = 1.0 - 0.65 * k_art, 1.0 - 0.8 * k_art
        if yaw >= 0:     # голова повернута так, що від камери відвертається праве око
            ear_r, ear_l, w_r, w_l = ear_r * f_far, ear_l * f_near, w_far, w_near
        else:
            ear_r, ear_l, w_r, w_l = ear_r * f_near, ear_l * f_far, w_near, w_far
        obs = Observation(t=t, face=True, ear=pose_weighted_ear(ear_r, ear_l, w_r, w_l), ear_l=ear_l, ear_r=ear_r,
                          eye_w_r=w_r, eye_w_l=w_l, mar=mar,
                          pitch=pitch, yaw=yaw, roll=rng.normal(0, 0.6), pose_ok=True, iod=m.iod,
                          frame_wh=(640, 360))
        # втрата обличчя
        if self._drop_left > 0:
            self._drop_left -= 1
            obs.face = False
        elif rng.random() < m.dropout:
            self._drop_left = int(rng.integers(1, 6))
            obs.face = False
        obs.latent = {"openness": openness, "mouth": mouth + talk, "pitch": dpitch + m.pitch0, "yaw": dyaw + m.yaw0, "level": L}  # type: ignore[attr-defined]
        self.t += self.dt
        return obs

    def stream(self, duration: Optional[float] = None) -> Iterator[Observation]:
        dur = self.plan.duration if duration is None else duration
        end = self._t0 + dur
        while self.t < end:
            yield self.step()


# ============================================================================
# Малюємо "аватар" для демо без камери
# ============================================================================
def draw_avatar(w: int, h: int, obs: Observation, t: float) -> np.ndarray:
    """Схематичне обличчя, яке показує стан синтетичного водія (кліпання, рот, нахил голови)."""
    lat = getattr(obs, "latent", None) or {"openness": 1.0, "mouth": 0.0, "pitch": 0.0, "yaw": 0.0, "level": 0.0}
    img = np.zeros((h, w, 3), np.uint8)
    # фон: градієнт, ніби салон авто
    for i in range(0, h, 4):
        c = int(18 + 22 * (i / h))
        img[i:i + 4, :] = (c + 8, c + 4, c)
    cv2.circle(img, (int(w * 0.5), int(h * 0.55)), int(h * 0.62), (34, 30, 26), -1)
    cx = int(w * 0.5 + lat["yaw"] * 2.0)
    cy = int(h * 0.50 + (lat["pitch"] - 6) * 2.2)
    fw, fh = int(w * 0.20), int(h * 0.33)
    ang = float(obs.roll)
    cv2.ellipse(img, (cx, cy), (fw, fh), ang, 0, 360, (140, 170, 205), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (fw, fh), ang, 0, 360, (110, 140, 175), 3, cv2.LINE_AA)
    # волосся
    cv2.ellipse(img, (cx, cy - int(fh * 0.25)), (int(fw * 1.05), int(fh * 0.95)), ang, 195, 345, (45, 40, 38), -1, cv2.LINE_AA)
    ex = int(fw * 0.42)
    ey = cy - int(fh * 0.12)
    o = float(lat["openness"])
    for sx in (-1, 1):
        px = cx + sx * ex
        cv2.ellipse(img, (px, ey), (int(fw * 0.27), int(fh * 0.115)), 0, 0, 360, (235, 235, 235), -1, cv2.LINE_AA)
        # повіка: еліпс кольору шкіри зверху
        iris_r = int(fh * 0.075)
        cv2.circle(img, (px + int(lat["yaw"] * 0.15), ey + int(max(0, lat["pitch"] - 6) * 0.2)), iris_r, (70, 50, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (px + int(lat["yaw"] * 0.15), ey + int(max(0, lat["pitch"] - 6) * 0.2)), max(2, iris_r // 2), (10, 10, 10), -1, cv2.LINE_AA)
        lid = int((1.0 - o) * fh * 0.115 * 2.1)
        if lid > 0:
            cv2.rectangle(img, (px - int(fw * 0.30), ey - int(fh * 0.13)), (px + int(fw * 0.30), ey - int(fh * 0.13) + lid),
                          (140, 170, 205), -1)
        cv2.ellipse(img, (px, ey), (int(fw * 0.27), int(fh * 0.115)), 0, 0, 360, (60, 60, 70), 2, cv2.LINE_AA)
        by = ey - int(fh * 0.24) + int((1 - o) * 4)
        cv2.line(img, (px - int(fw * 0.28), by + (6 if sx < 0 else 0)), (px + int(fw * 0.28), by + (0 if sx < 0 else 6)),
                 (50, 45, 42), 4, cv2.LINE_AA)
    # ніс
    cv2.line(img, (cx, ey + 6), (cx - 6, cy + int(fh * 0.22)), (110, 140, 175), 3, cv2.LINE_AA)
    cv2.line(img, (cx - 6, cy + int(fh * 0.22)), (cx + 8, cy + int(fh * 0.22)), (110, 140, 175), 3, cv2.LINE_AA)
    # рот
    my = cy + int(fh * 0.52)
    mo = min(1.0, float(lat["mouth"]) * 1.3)
    mw = int(fw * 0.34)
    mh = int(4 + mo * fh * 0.26)
    cv2.ellipse(img, (cx, my), (mw, mh), 0, 0, 360, (40, 30, 90), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, my), (mw, mh), 0, 0, 360, (60, 60, 150), 3, cv2.LINE_AA)
    # шия й плечі
    cv2.rectangle(img, (cx - int(fw * 0.35), cy + int(fh * 0.9)), (cx + int(fw * 0.35), h), (120, 150, 185), -1)
    cv2.ellipse(img, (cx, h + int(h * 0.05)), (int(w * 0.33), int(h * 0.26)), 0, 180, 360, (70, 66, 62), -1, cv2.LINE_AA)
    return img

