"""Швидкість автомобіля.

Камера дивиться на водія і швидкості не бачить, тому програма бере її з окремого джерела:

  gps:COM5[:9600]      GPS-приймач (NMEA через послідовний порт, USB чи Bluetooth-COM)
  udp:10110            NMEA по UDP (наприклад, застосунок на смартфоні, що транслює GPS)
  tcp:host:port        NMEA по TCP
  gpsd[:host:port]     служба gpsd (Linux, Raspberry Pi)
  obd:COM6[:38400]     адаптер ELM327 (OBD-II, PID 010D "Vehicle speed"), швидкість з блоку керування
  csv:file.csv         відтворення запису (t, speed_kmh) для відладки й демо
  flow:road.mp4|index  експериментальна оцінка за оптичним потоком відео дороги
  sim                  імітація поїздки (демо)
  manual               ручне керування клавішами +/-
  none                 без швидкості

Усі джерела проходять через один фільтр Калмана, який ще й відкидає викиди.
GPS і OBD на справжньому авто не перевірялись, тільки на записаних рядках у тестах.
"""
from __future__ import annotations

import json
import logging
import math
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .dsp import Kalman1D

log = logging.getLogger(__name__)


@dataclass
class SpeedReading:
    kmh: Optional[float] = None       # згладжена швидкість
    accel: float = 0.0                # км/год за секунду
    source: str = "none"
    ok: bool = False                  # дані свіжі
    trip_km: float = 0.0
    max_kmh: float = 0.0
    avg_kmh: float = 0.0
    status: str = ""                  # пояснення для інтерфейсу, наприклад "немає сигналу GPS"


# ============================================================================
# Розбір протоколів
# ============================================================================
def nmea_checksum_ok(line: str) -> bool:
    line = line.strip()
    if not line.startswith("$"):
        return False
    if "*" not in line:
        return True  # деякі застосунки не додають контрольну суму
    body, _, chk = line[1:].partition("*")
    try:
        want = int(chk[:2], 16)
    except ValueError:
        return False
    got = 0
    for ch in body:
        got ^= ord(ch)
    return got == want


def parse_nmea_speed(line: str) -> Optional[float]:
    """Повертає швидкість, км/год, із речень RMC/VTG (будь-який talker: GP/GN/GL/GA/BD) або None."""
    line = line.strip()
    if not line.startswith("$") or not nmea_checksum_ok(line):
        return None
    body = line[1:].split("*")[0]
    f = body.split(",")
    if not f or len(f[0]) < 5:
        return None
    kind = f[0][-3:]
    try:
        if kind == "RMC" and len(f) > 7:
            if f[2] != "A":          # A = дані дійсні
                return None
            if f[7] == "":
                return None
            return float(f[7]) * 1.852
        if kind == "VTG" and len(f) > 7:
            if len(f) > 9 and f[9] in ("N",):
                return None          # режим "дані недійсні"
            if f[7] != "":
                return float(f[7])
            if f[5] != "":
                return float(f[5]) * 1.852
    except ValueError:
        return None
    return None


def parse_obd_speed(resp: str) -> Optional[int]:
    """Розбирає відповідь на запит 010D: '41 0D 3C' це 60 км/год (0x3C). Ехо, пробіли, '>' і NO DATA теж обробляє."""
    s = "".join(ch for ch in resp.upper() if ch in "0123456789ABCDEF")
    i = s.find("410D")
    if i < 0 or len(s) < i + 6:
        return None
    try:
        return int(s[i + 4:i + 6], 16)
    except ValueError:
        return None


def parse_gpsd_tpv(line: str) -> Optional[float]:
    try:
        d = json.loads(line)
    except ValueError:
        return None
    if d.get("class") != "TPV" or d.get("mode", 0) < 2:
        return None
    sp = d.get("speed")
    return None if sp is None else float(sp) * 3.6


# ============================================================================
# Базовий клас з фільтрацією
# ============================================================================
class SpeedProvider:
    name = "none"

    def __init__(self, max_valid_age_s: float = 3.0) -> None:
        self.max_age = max_valid_age_s
        self._lock = threading.Lock()
        self._kf = Kalman1D(q=6.0, r=1.0)
        self._t_raw: Optional[float] = None
        self._kmh: Optional[float] = None
        self._acc = 0.0
        self._outliers = 0
        self._trip_km = 0.0
        self._t_int: Optional[float] = None
        self._max = 0.0
        self._sum_t = 0.0
        self._sum_v = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.status = ""

    # ---- потік ----
    def start(self) -> None:
        pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _spawn(self, fn: Callable[[], None]) -> None:
        self._thread = threading.Thread(target=fn, name=f"speed-{self.name}", daemon=True)
        self._thread.start()

    # ---- надходження вимірювань ----
    def push(self, kmh: float, t: Optional[float] = None) -> None:
        t = time.monotonic() if t is None else t
        if not math.isfinite(kmh) or kmh < 0 or kmh > 400:
            return
        with self._lock:
            if self._kf.initialized and self._t_raw is not None:
                dt = t - self._t_raw
                if abs(kmh - float(self._kf.x[0])) > 30.0 and dt < 1.5:
                    self._outliers += 1
                    if self._outliers < 3:
                        return                      # одиночний викид відкидаємо
                    self._kf.reset()                # три викиди поспіль означають, що швидкість справді змінилась, перезапускаємо фільтр
                self._outliers = 0
            v, a = self._kf.update(kmh, t)
            self._kmh = max(0.0, v)
            self._acc = a
            self._t_raw = t

    def read(self, now: Optional[float] = None) -> SpeedReading:
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._t_raw is None or self._kmh is None:
                return SpeedReading(source=self.name, ok=False, status=self.status or "no_data")
            age = now - self._t_raw
            ok = age <= self.max_age
            kmh = self._kmh if ok else None
            if self._t_int is not None and ok:
                dt = max(0.0, min(1.0, now - self._t_int))
                self._trip_km += (self._kmh or 0.0) * dt / 3600.0
                self._sum_v += (self._kmh or 0.0) * dt
                self._sum_t += dt
                self._max = max(self._max, self._kmh or 0.0)
            self._t_int = now
            avg = self._sum_v / self._sum_t if self._sum_t > 1e-6 else 0.0
            return SpeedReading(kmh=kmh, accel=self._acc if ok else 0.0, source=self.name,
                                ok=ok, trip_km=self._trip_km, max_kmh=self._max, avg_kmh=avg,
                                status="" if ok else "stale")


# ============================================================================
# Джерела
# ============================================================================
class NoSpeed(SpeedProvider):
    name = "none"

    def read(self, now: Optional[float] = None) -> SpeedReading:
        return SpeedReading(source="none", ok=False, status="disabled")


class SimulatedSpeed(SpeedProvider):
    """Імітація поїздки: розгін, місто, траса, обгін, гальмування. Щоразу однакова."""

    name = "sim"

    PROFILE: List[Tuple[float, float]] = [  # (час, км/год), між точками лінійна інтерполяція
        (0, 0), (8, 30), (25, 52), (45, 48), (60, 62), (80, 85), (105, 98), (130, 102), (155, 96),
        (175, 70), (195, 40), (210, 0), (225, 0),
    ]

    def __init__(self, max_valid_age_s: float = 3.0, time_fn: Optional[Callable[[], float]] = None) -> None:
        super().__init__(max_valid_age_s)
        self._t0: Optional[float] = None
        self._time_fn = time_fn or time.monotonic
        self._rng = np.random.default_rng(7)

    def _value(self, tt: float) -> float:
        P = self.PROFILE
        tt = tt % P[-1][0]
        for (t0, v0), (t1, v1) in zip(P[:-1], P[1:]):
            if t0 <= tt <= t1:
                a = (tt - t0) / max(1e-6, t1 - t0)
                base = v0 + a * (v1 - v0)
                return max(0.0, base + 1.3 * math.sin(tt * 0.7) * (base / 100.0))
        return 0.0

    def read(self, now: Optional[float] = None) -> SpeedReading:
        now = self._time_fn() if now is None else now
        if self._t0 is None:
            self._t0 = now
        raw = self._value(now - self._t0) + float(self._rng.normal(0, 0.4))
        self.push(max(0.0, raw), now)
        return super().read(now)


class ManualSpeed(SpeedProvider):
    name = "manual"

    def __init__(self, max_valid_age_s: float = 3.0) -> None:
        super().__init__(max_valid_age_s)
        self.value = 0.0

    def adjust(self, delta: float) -> None:
        self.value = float(min(250.0, max(0.0, self.value + delta)))

    def read(self, now: Optional[float] = None) -> SpeedReading:
        now = time.monotonic() if now is None else now
        self.push(self.value, now)
        return super().read(now)


class _LineSource(SpeedProvider):
    """Базовий клас для джерел, що читають рядки в окремому потоці."""

    def start(self) -> None:
        self._spawn(self._run)

    def _run(self) -> None:  # pragma: no cover (потрібне обладнання)
        raise NotImplementedError


class GpsSerialSpeed(_LineSource):
    name = "gps"

    def __init__(self, port: str, baud: int = 9600, max_valid_age_s: float = 3.0) -> None:
        super().__init__(max_valid_age_s)
        self.port, self.baud = port, baud

    def _run(self) -> None:  # pragma: no cover
        try:
            import serial  # pyserial
        except ImportError:
            self.status = "pyserial_missing"
            log.error("Для GPS потрібен pyserial: pip install pyserial")
            return
        while not self._stop.is_set():
            try:
                with serial.Serial(self.port, self.baud, timeout=1.0) as ser:
                    self.status = "connected"
                    while not self._stop.is_set():
                        raw = ser.readline()
                        if not raw:
                            continue
                        v = parse_nmea_speed(raw.decode("ascii", errors="ignore"))
                        if v is not None:
                            self.push(v)
            except Exception as exc:
                self.status = "error"
                log.warning("GPS %s: %s (повтор через 2 с)", self.port, exc)
                time.sleep(2.0)


class NmeaNetSpeed(_LineSource):
    name = "nmea-net"

    def __init__(self, mode: str, host: str, port: int, max_valid_age_s: float = 3.0) -> None:
        super().__init__(max_valid_age_s)
        self.mode, self.host, self.port = mode, host, port

    def _run(self) -> None:  # pragma: no cover
        while not self._stop.is_set():
            try:
                if self.mode == "udp":
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    s.bind(("0.0.0.0", self.port))
                    s.settimeout(1.0)
                    self.status = f"udp:{self.port}"
                    while not self._stop.is_set():
                        try:
                            data, _ = s.recvfrom(4096)
                        except socket.timeout:
                            continue
                        for ln in data.decode("ascii", errors="ignore").splitlines():
                            v = parse_nmea_speed(ln)
                            if v is not None:
                                self.push(v)
                    s.close()
                else:
                    with socket.create_connection((self.host, self.port), timeout=5.0) as s:
                        s.settimeout(1.0)
                        buf = ""
                        self.status = f"tcp:{self.host}:{self.port}"
                        while not self._stop.is_set():
                            try:
                                chunk = s.recv(4096)
                            except socket.timeout:
                                continue
                            if not chunk:
                                break
                            buf += chunk.decode("ascii", errors="ignore")
                            *lines, buf = buf.split("\n")
                            for ln in lines:
                                v = parse_nmea_speed(ln)
                                if v is not None:
                                    self.push(v)
            except Exception as exc:
                self.status = "error"
                log.warning("NMEA %s: %s (повтор через 2 с)", self.mode, exc)
                time.sleep(2.0)


class GpsdSpeed(_LineSource):
    name = "gpsd"

    def __init__(self, host: str = "127.0.0.1", port: int = 2947, max_valid_age_s: float = 3.0) -> None:
        super().__init__(max_valid_age_s)
        self.host, self.port = host, port

    def _run(self) -> None:  # pragma: no cover
        while not self._stop.is_set():
            try:
                with socket.create_connection((self.host, self.port), timeout=5.0) as s:
                    s.sendall(b'?WATCH={"enable":true,"json":true};\n')
                    s.settimeout(1.0)
                    buf = ""
                    self.status = "connected"
                    while not self._stop.is_set():
                        try:
                            chunk = s.recv(4096)
                        except socket.timeout:
                            continue
                        if not chunk:
                            break
                        buf += chunk.decode("utf-8", errors="ignore")
                        *lines, buf = buf.split("\n")
                        for ln in lines:
                            v = parse_gpsd_tpv(ln)
                            if v is not None:
                                self.push(v)
            except Exception as exc:
                self.status = "error"
                log.warning("gpsd: %s (повтор через 2 с)", exc)
                time.sleep(2.0)


class Obd2Speed(_LineSource):
    """ELM327 (USB/Bluetooth/Wi-Fi через COM). Запит PID 010D ≈ 5 разів/с."""

    name = "obd2"

    def __init__(self, port: str, baud: int = 38400, max_valid_age_s: float = 3.0) -> None:
        super().__init__(max_valid_age_s)
        self.port, self.baud = port, baud

    @staticmethod
    def _xfer(ser, cmd: str, timeout: float = 1.5) -> str:  # pragma: no cover
        ser.reset_input_buffer()
        ser.write((cmd + "\r").encode("ascii"))
        t0 = time.monotonic()
        buf = b""
        while time.monotonic() - t0 < timeout:
            ch = ser.read(1)
            if not ch:
                continue
            buf += ch
            if ch == b">":
                break
        return buf.decode("ascii", errors="ignore")

    def _run(self) -> None:  # pragma: no cover
        try:
            import serial
        except ImportError:
            self.status = "pyserial_missing"
            log.error("Для OBD-II потрібен pyserial: pip install pyserial")
            return
        while not self._stop.is_set():
            try:
                with serial.Serial(self.port, self.baud, timeout=0.3) as ser:
                    for cmd in ("ATZ", "ATE0", "ATL0", "ATS0", "ATH0", "ATSP0"):
                        self._xfer(ser, cmd, 2.5)
                        time.sleep(0.1)
                    self.status = "connected"
                    while not self._stop.is_set():
                        v = parse_obd_speed(self._xfer(ser, "010D"))
                        if v is not None:
                            self.push(float(v))
                        time.sleep(0.12)
            except Exception as exc:
                self.status = "error"
                log.warning("OBD-II %s: %s (повтор через 3 с)", self.port, exc)
                time.sleep(3.0)


class CsvReplaySpeed(SpeedProvider):
    name = "csv"

    def __init__(self, path: str, max_valid_age_s: float = 3.0) -> None:
        super().__init__(max_valid_age_s)
        data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
        names = data.dtype.names or ()
        tcol = names[0]
        vcol = names[1] if len(names) > 1 else names[0]
        self.t = np.atleast_1d(data[tcol]).astype(float)
        self.v = np.atleast_1d(data[vcol]).astype(float)
        if self.t.size < 2:
            raise ValueError("CSV має містити щонайменше 2 рядки (t,speed_kmh)")
        self._t0: Optional[float] = None

    def read(self, now: Optional[float] = None) -> SpeedReading:
        now = time.monotonic() if now is None else now
        if self._t0 is None:
            self._t0 = now
        tt = (now - self._t0) % float(self.t[-1] - self.t[0] + 1e-6) + float(self.t[0])
        self.push(float(np.interp(tt, self.t, self.v)), now)
        return super().read(now)


class OpticalFlowSpeed(_LineSource):
    """Експериментально: швидкість за оптичним потоком відео дороги (друга камера дивиться вперед).

    У нижній частині кадру шукаємо кути Ши-Томазі, відстежуємо їх пірамідою Лукаса-Канаде, беремо медіану
    вертикального зсуву (px/с) і множимо на коефіцієнт: швидкість = k · потік. k (км/год на px/с) залежить
    від висоти й нахилу камери, його задають у config.json (speed.flow_scale).
    """

    name = "flow"

    def __init__(self, source: str, scale: float = 0.12, max_valid_age_s: float = 3.0) -> None:
        super().__init__(max_valid_age_s)
        self.source = source
        self.scale = scale

    @staticmethod
    def flow_px_s(prev_gray: np.ndarray, gray: np.ndarray, dt: float, roi_top: float = 0.55) -> Optional[float]:
        import cv2
        h = gray.shape[0]
        y0 = int(h * roi_top)
        mask = np.zeros_like(gray)
        mask[y0:, :] = 255
        p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=mask)
        if p0 is None or len(p0) < 8 or dt <= 0:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
        if p1 is None:
            return None
        good = st.reshape(-1) == 1
        if good.sum() < 8:
            return None
        dy = (p1.reshape(-1, 2)[good, 1] - p0.reshape(-1, 2)[good, 1])
        return float(abs(np.median(dy))) / dt

    def start(self) -> None:
        self._spawn(self._run)

    def _run(self) -> None:  # pragma: no cover (потрібне відео)
        import cv2
        src = int(self.source) if str(self.source).isdigit() else self.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.status = "no_video"
            log.error("Не вдалося відкрити відео дороги: %s", self.source)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        is_file = not isinstance(src, int) and not str(src).startswith(("rtsp", "http"))
        prev, t_prev = None, time.monotonic()
        ema = None
        while not self._stop.is_set():
            ok, fr = cap.read()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    prev = None
                    continue
                time.sleep(0.05)
                continue
            now = time.monotonic()
            g = cv2.cvtColor(cv2.resize(fr, (320, int(320 * fr.shape[0] / fr.shape[1]))), cv2.COLOR_BGR2GRAY)
            dt = (1.0 / fps) if is_file else (now - t_prev)
            if prev is not None:
                f = self.flow_px_s(prev, g, dt)
                if f is not None:
                    ema = f if ema is None else 0.8 * ema + 0.2 * f
                    self.push(self.scale * ema, now)
            prev, t_prev = g, now
            if is_file:
                time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - now)))


# ============================================================================
# Фабрика
# ============================================================================
def make_speed_provider(spec: str, max_age: float = 3.0, flow_scale: float = 0.12,
                        time_fn: Optional[Callable[[], float]] = None) -> SpeedProvider:
    spec = (spec or "none").strip()
    low = spec.lower()
    if low in ("none", "off", ""):
        return NoSpeed()
    if low == "sim":
        return SimulatedSpeed(max_age, time_fn)
    if low == "manual":
        return ManualSpeed(max_age)
    kind, _, arg = spec.partition(":")
    kind = kind.lower()
    parts = arg.split(":") if arg else []
    if kind == "gps":
        if not parts:
            raise ValueError("gps:PORT[:BAUD], наприклад gps:COM5:9600")
        return GpsSerialSpeed(parts[0], int(parts[1]) if len(parts) > 1 else 9600, max_age)
    if kind == "udp":
        return NmeaNetSpeed("udp", "0.0.0.0", int(parts[0]) if parts else 10110, max_age)
    if kind == "tcp":
        if len(parts) < 2:
            raise ValueError("tcp:HOST:PORT")
        return NmeaNetSpeed("tcp", parts[0], int(parts[1]), max_age)
    if kind == "gpsd":
        return GpsdSpeed(parts[0] if parts else "127.0.0.1", int(parts[1]) if len(parts) > 1 else 2947, max_age)
    if kind in ("obd", "obd2"):
        if not parts:
            raise ValueError("obd:PORT[:BAUD], наприклад obd:COM6:38400")
        return Obd2Speed(parts[0], int(parts[1]) if len(parts) > 1 else 38400, max_age)
    if kind == "csv":
        return CsvReplaySpeed(arg, max_age)
    if kind == "flow":
        return OpticalFlowSpeed(arg, flow_scale, max_age)
    raise ValueError(f"Невідоме джерело швидкості: {spec}")
