"""Типи даних, якими обмінюються частини програми: стадія, подія, стан рушія, профіль водія."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional


class Stage(IntEnum):
    ALERT = 0       # водій бадьорий
    TIRED = 1       # перші ознаки втоми
    DROWSY = 2      # виражена сонливість
    CRITICAL = 3    # критичний рівень, мікросон


@dataclass
class Event:
    t: float
    kind: str                    # blink | long_blink | microsleep | sleep | yawn | nod | head_down | look_away | face_lost | stage | incident
    severity: int = 0            # 0 інформація, 1 увага, 2 попередження, 3 тривога
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {"t": round(self.t, 3), "kind": self.kind, "severity": self.severity}
        d.update(self.data)
        return d


@dataclass
class EngineState:
    t: float = 0.0
    face: bool = False
    calibrating: bool = False
    calib_progress: float = 0.0
    calibrated: bool = False
    # поточні виміри
    ear: float = 0.0
    openness: float = 1.0        # 0 закрите, 1 повністю відкрите
    mar: float = 0.0
    pitch_d: float = 0.0         # відхилення від нейтрального положення, більше 0 означає вниз
    yaw_d: float = 0.0
    roll: float = 0.0
    eyes_closed: bool = False
    closure_s: float = 0.0
    closure_dist_m: float = 0.0
    eyes_occluded: bool = False
    small_face: bool = False
    eyes_turned: bool = False    # голова сильно повернута від камери, повіки зараз не оцінюються
    offroad_s: float = 0.0       # скільки секунд погляд був поза дорогою в поточній серії (вікно 30 с)
    # ознаки, пораховані за вікно
    perclos: float = 0.0
    perclos70: float = 0.0
    perclos_ready: bool = False
    blink_rate: float = 0.0
    blink_dur: float = 0.0
    blinks_total: int = 0
    long_blinks: int = 0
    microsleeps: int = 0
    yawns: int = 0
    nods: int = 0
    yawning_now: bool = False
    # оцінка втоми
    score: float = 0.0
    stage: Stage = Stage.ALERT
    eta_critical_s: Optional[float] = None
    features: Dict[str, float] = field(default_factory=dict)
    # ряди кліпання
    blink_pattern: str = ""       # none | normal | dry | fatigue | rare
    ibi_s: float = 0.0           # медіана інтервалу між кліпаннями, с
    open_s: float = 0.0          # медіана тривалості відкритих очей, с
    ibi_trend: float = 0.0       # зміна інтервалу, с за хвилину
    dur_trend: float = 0.0       # зміна тривалості кліпання, мс за хвилину
    trend_ready: bool = False
    norm_rate: float = 0.0       # особиста норма: кліпань за хвилину (з калібрування)
    norm_dur: float = 0.0        # особиста норма: тривалість кліпання, с
    # увага
    distraction: str = ""        # "", "look_away" або "head_down" (один погляд від 3 с), "vats" (серія коротких поглядів)
    face_lost_s: float = 0.0
    # тривоги
    alert_level: int = 0
    alert_reason: str = ""
    advice: str = ""
    events: List[Event] = field(default_factory=list)
    # сесія
    drive_s: float = 0.0
    risk_context: str = ""
    fps: float = 0.0


@dataclass
class UserProfile:
    """Особисті параметри водія з калібрування, під них підлаштовуються пороги."""

    name: str = "default"
    ear_open: float = 0.28
    ear_floor: float = 0.04
    mar_closed: float = 0.05
    pitch0: float = 0.0
    yaw0: float = 0.0
    blink_dur0: float = 0.15
    blink_rate0: float = 17.0
    calibrated: bool = False
    created: float = 0.0

    def openness(self, ear: float) -> float:
        """Відкритість ока 0..1: на рівні ear_floor це 0 (закрите), на рівні ear_open це 1 (відкрите)."""
        span = max(1e-4, self.ear_open - self.ear_floor)
        v = (ear - self.ear_floor) / span
        return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}  # type: ignore[attr-defined]

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "UserProfile":
        p = UserProfile()
        for k, v in d.items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p
