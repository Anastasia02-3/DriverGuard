"""Особисте калібрування: пороги підлаштовуються під очі конкретного водія.

У людей різна форма очей. У вузьких відкрите око має EAR 0,18-0,22, у широких 0,32-0,40. Один спільний
поріг 0,2-0,25 комусь давав би постійні хибні тривоги, а комусь пропускав би закриття. Тому за перші 10 с
програма міряє EAR відкритого й закритого ока і далі працює з відкритістю
o = (EAR - EAR_floor) / (EAR_open - EAR_floor), де 0 це закрите око, 1 відкрите.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .config import CalibrationCfg, ThresholdCfg
from .core_types import UserProfile
from .detectors import BlinkDetector

log = logging.getLogger(__name__)


def profile_path(base_dir: Path, name: str) -> Path:
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "default"
    return base_dir / f"{safe}.json"


def save_profile(p: UserProfile, base_dir: Path) -> Optional[Path]:
    try:
        base_dir.mkdir(parents=True, exist_ok=True)
        path = profile_path(base_dir, p.name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(p.to_dict(), fh, ensure_ascii=False, indent=2)
        return path
    except OSError as exc:
        log.warning("Не вдалося зберегти профіль: %s", exc)
        return None


def load_profile(name: str, base_dir: Path) -> Optional[UserProfile]:
    path = profile_path(base_dir, name)
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as fh:
                p = UserProfile.from_dict(json.load(fh))
            if 0.08 < p.ear_open < 0.7 and 0.0 <= p.ear_floor < p.ear_open * 0.6:
                return p
    except (OSError, ValueError) as exc:
        log.warning("Профіль %s пошкоджено: %s", path, exc)
    return None


class Calibrator:
    """Збирає EAR, MAR і кути голови протягом duration_s (10 с), а потім рахує з них UserProfile."""

    def __init__(self, cfg: CalibrationCfg, th: ThresholdCfg) -> None:
        self.cfg = cfg
        self.th = th
        self.active = False
        self.t0 = 0.0
        self._prev_t: Optional[float] = None
        self.valid_time = 0.0
        self.total_time = 0.0
        self.ts: List[float] = []
        self.ear: List[float] = []
        self.mar: List[float] = []
        self.pitch: List[float] = []
        self.yaw: List[float] = []
        self.fail_reason = ""
        self.profile_name = cfg.profile_name

    def start(self, t: float) -> None:
        self.active = True
        self.t0 = t
        self._prev_t = None
        self.valid_time = self.total_time = 0.0
        self.ts, self.ear, self.mar, self.pitch, self.yaw = [], [], [], [], []
        self.fail_reason = ""

    @property
    def progress(self) -> float:
        if not self.active:
            return 0.0
        return min(1.0, self.total_time / max(1e-3, self.cfg.duration_s))

    def feed(self, t: float, valid: bool, ear: float, mar: float, pitch: float, yaw: float) -> bool:
        """Додає один кадр. Повертає True, коли час вийшов і можна викликати finish()."""
        if not self.active:
            return False
        dt = 0.0 if self._prev_t is None else min(0.25, max(0.0, t - self._prev_t))
        self._prev_t = t
        self.total_time += dt
        if valid:
            self.valid_time += dt
            self.ts.append(t)
            self.ear.append(ear)
            self.mar.append(mar)
            self.pitch.append(pitch)
            self.yaw.append(yaw)
        return self.total_time >= self.cfg.duration_s

    def finish(self) -> Tuple[bool, UserProfile]:
        self.active = False
        prof = UserProfile(name=self.profile_name, ear_open=self.cfg.default_ear_open,
                           ear_floor=self.cfg.default_ear_floor, calibrated=False, created=time.time())
        n = len(self.ear)
        ratio = self.valid_time / max(1e-3, self.total_time)
        if n < 12 or ratio < self.cfg.min_valid_ratio:  # обличчя було видно менше ніж 60 % часу
            self.fail_reason = "calib_no_face"
            return False, prof
        ear = np.asarray(self.ear)
        # --- відкрите око: 75-й перцентиль, бо кліпання тягнуть нижню частину розподілу вниз ---
        ear_open = float(np.percentile(ear, 75))
        if not (0.12 <= ear_open <= 0.65):
            self.fail_reason = "calib_bad_ear"
            return False, prof
        top = ear[ear >= np.median(ear)]
        if top.size > 5 and float(np.std(top)) > 0.22 * ear_open:  # EAR відкритого ока сильно скаче, мабуть, водій крутив головою
            self.fail_reason = "calib_unstable"
            return False, prof
        # --- закрите око: нижній перцентиль, якщо були кліпання, інакше типова частка від відкритого ---
        p2 = float(np.percentile(ear, 2))
        floor = p2 if p2 < 0.55 * ear_open else 0.2 * ear_open
        floor = float(min(max(floor, 0.12 * ear_open, 0.03), 0.33 * ear_open))
        if ear_open - floor < 0.05:
            self.fail_reason = "calib_bad_ear"
            return False, prof
        prof.ear_open, prof.ear_floor = ear_open, floor
        prof.mar_closed = float(np.median(self.mar))
        prof.pitch0 = float(np.median(self.pitch))
        prof.yaw0 = float(np.median(self.yaw))
        # --- норма кліпання: проганяємо запис через той самий детектор кліпань ---
        det = BlinkDetector(self.th)
        durs: List[float] = []
        for t, e in zip(self.ts, self.ear):
            o = prof.openness(e)
            for ev in det.update(t, o, True):
                if ev.kind == "blink" and 0.05 <= ev.data["dur"] <= 0.6:
                    durs.append(ev.data["dur"])
        if durs:
            prof.blink_dur0 = float(np.clip(np.median(durs), 0.08, 0.30))
        span = max(1.0, self.total_time)
        measured = len(durs) * 60.0 / span
        prof.blink_rate0 = float(np.clip(0.5 * measured + 0.5 * self.th.blink_rate_default, 10.0, 26.0))  # за 10 с кліпань мало, тому змішуємо навпіл зі стандартною нормою 17/хв
        prof.calibrated = True
        return True, prof
