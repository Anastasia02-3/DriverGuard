"""Налаштування програми: dataclass-и з усіма параметрами і читання/запис config.json."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict

log = logging.getLogger(__name__)


@dataclass
class CameraCfg:
    source: str = "auto"          # "auto", індекс камери ("0"), шлях до відео, rtsp://..., GStreamer-pipeline
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = False          # дзеркально відобразити кадр (для вебкамери так звичніше)
    loop_file: bool = False       # зациклювати відеофайл
    realtime_file: bool = True    # відтворювати файл у реальному темпі


@dataclass
class ProcessingCfg:
    process_width: int = 640      # ширина кадру, що йде у нейромережу (економія CPU)
    enhance: str = "auto"         # попередня обробка (гама, CLAHE): auto | off | always
    num_faces: int = 1
    min_detection_conf: float = 0.5
    min_presence_conf: float = 0.5
    min_tracking_conf: float = 0.5
    min_iod_px: float = 28.0      # мінімальна відстань між очима в пікселях, менше означає, що обличчя задалеко
    # вирізка обличчя з повного кадру для 1080p/4K, тоді очі аналізуються в повній роздільності
    roi_enable: bool = True
    roi_min_width: int = 1900     # вмикати, якщо ширина кадру камери не менша
    roi_side: int = 640           # розмір вирізки, що йде у нейромережу (px)
    roi_margin: float = 2.3       # розмір вирізки відносно обличчя
    roi_max_scale: float = 2.2    # вирізка потрібна, лише якщо вона не більша за roi_side x цього числа
                                  # (для великого обличчя звичайний аналіз так само точний і швидший)
    roi_search: bool = True       # шукати мале обличчя по вікнах повного кадру, якщо у зменшеному його не видно
    profile: str = "balanced"     # lite | balanced | quality


@dataclass
class ThresholdCfg:
    # --- повіки / PERCLOS ---
    blink_enter: float = 0.50     # відкритість падає нижче, і починається кліпання
    blink_exit: float = 0.65      # піднімається вище, і кліпання закінчилось (гістерезис)
    closed_p80: float = 0.20      # око закрите на 80 % і більше (P80)
    closed_p70: float = 0.30      # око закрите на 70 % і більше (P70)
    perclos_window_s: float = 60.0
    perclos_drowsy: float = 0.15  # при такому PERCLOS (P80) ознака вже максимальна, тобто 1
    perclos_floor: float = 0.03   # нижче цього значення ознака вважається нульовою
    long_blink_s: float = 0.40    # від такої тривалості кліпання вважається довгим (повільним)
    warn_closure_s: float = 0.50  # раннє попередження "відкрийте очі": закриті довше за звичайне кліпання
    microsleep_s: float = 0.70    # мікросон; кліпання триває до 0,4 с, а в Euro NCAP і ISO небезпечні закриття від 0,5-1 с
    sleep_s: float = 2.00         # очі закриті так довго, що це вже сон
    min_blink_s: float = 0.04
    # --- рот / позіхання ---
    yawn_mar_abs: float = 0.50    # мін. MAR для позіхання
    yawn_mar_delta: float = 0.38  # або MAR закритого рота + delta, береться більше з двох
    yawn_exit_ratio: float = 0.70 # гістерезис виходу
    yawn_min_s: float = 1.50
    yawn_cooldown_s: float = 4.0
    # --- голова ---
    nod_down_deg: float = 12.0    # нахил голови вниз відносно нейтрального положення
    nod_min_s: float = 0.35
    head_down_s: float = 3.0
    look_away_deg: float = 35.0   # поворот голови убік
    look_away_s: float = 3.0      # погляд убік довше 3 с це відволікання (так у Euro NCAP)
    eye_yaw_max_deg: float = 45.0  # голова повернута від камери сильніше, і повіки вже не оцінюємо
    eye_yaw_back_deg: float = 38.0  # а знову оцінюємо, коли поворот став меншим за цей (гістерезис)
    # короткі погляди, що повторюються (VATS в Euro NCAP): разом 10 с поза дорогою за 30 с;
    # якщо водій 2 с поспіль дивиться на дорогу, лічильник обнуляється
    vats_window_s: float = 30.0
    vats_total_s: float = 10.0
    vats_reset_s: float = 2.0
    distraction_min_kmh: float = 20.0   # нижче (паркування, поворот на перехресті) про відволікання не попереджаємо
    face_lost_warn_s: float = 3.0
    face_lost_alarm_s: float = 6.0
    # --- частота кліпання ---
    blink_rate_default: float = 17.0  # кліпань за хвилину, норма 12-20


@dataclass
class FusionCfg:
    w_perclos: float = 0.30
    w_blink: float = 0.20
    w_micro: float = 0.20
    w_yawn: float = 0.10
    w_nod: float = 0.12
    w_rate: float = 0.08
    stage_up: tuple = (25.0, 43.0, 70.0)    # пороги входу в стадії Втома, Сонливість, Критично
    stage_down: tuple = (19.0, 36.0, 60.0)  # пороги виходу (гістерезис)
    tau_up_s: float = 4.0
    tau_down_s: float = 25.0
    break_after_min: float = 120.0          # рекомендувати перерву після N хв за кермом


@dataclass
class CalibrationCfg:
    duration_s: float = 10.0
    min_valid_ratio: float = 0.6
    auto_start: bool = True
    adapt: bool = True                       # повільна адаптація базового рівня під час руху
    profile_name: str = "default"
    default_ear_open: float = 0.28
    default_ear_floor: float = 0.04


@dataclass
class AlertCfg:
    sound: bool = True


@dataclass
class SpeedCfg:
    source: str = "none"                    # none | sim (демо) | manual | gps:COM5 | udp:10110 | tcp:host:port | gpsd | obd:COM6 | csv:file | flow:video
    max_valid_age_s: float = 3.0
    limit_kmh: float = 0.0                  # 0 означає не перевіряти перевищення
    flow_scale: float = 0.12                # (км/год) / (піксель/с) для оцінки швидкості за відео дороги
    unit: str = "kmh"                       # kmh | mph


@dataclass
class UiCfg:
    lang: str = "uk"                        # uk | en
    window_w: int = 1280
    window_h: int = 720
    fullscreen: bool = False
    auto_size: bool = True                  # Windows: вікно підбирається під екран (інакше window_w x window_h)
    show_mesh: bool = True
    theme: str = "rose"                     # rose (рожева) | dark (темна)
    font_path: str = ""
    window_title: str = "DriverGuard"


@dataclass
class OutputCfg:
    headless: bool = False
    stream_port: int = 0                    # якщо більше 0, вмикається HTTP-сервер з MJPEG і /status
    stream_host: str = "0.0.0.0"
    udp_status: str = ""                    # "host:port", куди слати JSON-статус по UDP
    gpio_buzzer: int = -1                   # номер GPIO на Raspberry Pi, -1 означає вимкнено
    record_dir: str = "sessions"
    record_video: bool = False
    snapshot_on_event: bool = True
    log_csv: bool = True


@dataclass
class Config:
    camera: CameraCfg = field(default_factory=CameraCfg)
    processing: ProcessingCfg = field(default_factory=ProcessingCfg)
    thresholds: ThresholdCfg = field(default_factory=ThresholdCfg)
    fusion: FusionCfg = field(default_factory=FusionCfg)
    calibration: CalibrationCfg = field(default_factory=CalibrationCfg)
    alerts: AlertCfg = field(default_factory=AlertCfg)
    speed: SpeedCfg = field(default_factory=SpeedCfg)
    ui: UiCfg = field(default_factory=UiCfg)
    output: OutputCfg = field(default_factory=OutputCfg)


def _merge(obj: Any, data: Dict[str, Any], path: str = "") -> None:
    """Переносить значення з dict у dataclass (рекурсивно). Невідомі ключі пропускаємо з попередженням у журналі."""
    if not isinstance(data, dict):
        return
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key not in known:
            log.warning("Невідомий параметр конфігурації: %s%s", path, key)
            continue
        cur = getattr(obj, key)
        if is_dataclass(cur):
            _merge(cur, value, path + key + ".")
        else:
            try:
                if isinstance(cur, bool):
                    value = bool(value)
                elif isinstance(cur, int) and not isinstance(cur, bool):
                    value = int(value)
                elif isinstance(cur, float):
                    value = float(value)
                elif isinstance(cur, tuple):
                    value = tuple(float(v) for v in value)
                elif isinstance(cur, str):
                    value = str(value)
            except (TypeError, ValueError):
                log.warning("Некоректне значення %s%s=%r, лишаю %r", path, key, value, cur)
                continue
            setattr(obj, key, value)


def load_config(path: str | None = None) -> Config:
    cfg = Config()
    if path:
        p = Path(path)
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    _merge(cfg, json.load(fh))
            except (OSError, json.JSONDecodeError) as exc:
                log.error("Не вдалося прочитати %s: %s. Використано значення за замовчуванням.", p, exc)
        else:
            log.warning("Файл конфігурації %s не знайдено, використано значення за замовчуванням", p)
    return cfg


def save_config(cfg: Config, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(asdict(cfg), fh, ensure_ascii=False, indent=2)


def apply_profile(cfg: Config) -> None:
    """Профілі продуктивності: lite для вбудованих пристроїв, quality для ПК."""
    prof = cfg.processing.profile
    if prof == "lite":
        cfg.processing.process_width = min(cfg.processing.process_width, 416)
        cfg.camera.width, cfg.camera.height, cfg.camera.fps = 640, 480, 20
        cfg.ui.show_mesh = False
    elif prof == "quality":
        cfg.processing.process_width = max(cfg.processing.process_width, 800)
