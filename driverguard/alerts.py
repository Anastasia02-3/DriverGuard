"""Звук тривоги (Windows: winsound; Linux і macOS: aplay, paplay, afplay) і зумер на GPIO для Raspberry Pi."""
from __future__ import annotations

import io
import logging
import os
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# прості біпи (частота Гц, тривалість мс), запасний варіант, коли WAV не грає
Pattern = List[Tuple[int, int]]

PATTERNS: Dict[int, Pattern] = {
    1: [(880, 180)],
    2: [(1000, 220), (0, 90), (1000, 220)],
    3: [(1500, 170), (950, 170), (1500, 170), (950, 170), (1500, 170), (950, 170)],
}
COOLDOWN = {1: 30.0, 2: 7.0, 3: 2.2}  # скільки секунд мовчати після сигналу цього рівня, щоб не пищало без перерви


# ---------------------------------------------------------------------------------------------
# Звуки синтезуємо самі: кілька гармонік, м'який початок і згасання, а гучність росте з рівнем.
# Писк системного динаміка (winsound.Beep) лишився тільки запасним варіантом.
#   1: спокійний передзвін (інформація);
#   2: "дінь-дон" двічі (очі закриваються, сонливість);
#   3: гучна сирена, тон іде вгору (мікросон, небезпека).
# ---------------------------------------------------------------------------------------------
RATE = 44100


def _voice(f0: float, f1: float, dur: float, harm: Tuple[float, ...], amp: float, decay: float = 0.0,
           attack: float = 0.006, release: float = 0.02, rate: int = RATE) -> np.ndarray:
    n = max(1, int(rate * dur))
    tt = np.arange(n) / rate
    f = np.linspace(f0, f1, n)
    ph = 2.0 * np.pi * np.cumsum(f) / rate
    y = np.zeros(n)
    for k, a in enumerate(harm, start=1):
        y += a * np.sin(k * ph)
    env = np.minimum(1.0, tt / max(attack, 1e-4)) * np.minimum(1.0, (dur - tt) / max(release, 1e-4))
    if decay > 0:
        env = env * np.exp(-tt / decay)
    return y * env * amp


def _gap(dur: float, rate: int = RATE) -> np.ndarray:
    return np.zeros(int(rate * dur))


def synth_sound(level: int, rate: int = RATE) -> bytes:
    """WAV-дані сигналу для заданого рівня тривоги (1..3). Моно, 16 біт."""
    bell = (1.0, 0.45, 0.22, 0.10)
    if level <= 1:
        parts = [_voice(784, 784, 0.40, bell, 0.55, decay=0.14, rate=rate),
                 _voice(1047, 1047, 0.65, bell, 0.55, decay=0.22, rate=rate)]
    elif level == 2:
        parts = []
        for _ in range(2):
            parts += [_voice(880, 880, 0.30, bell, 0.80, decay=0.16, rate=rate),
                      _voice(1175, 1175, 0.40, bell, 0.80, decay=0.20, rate=rate), _gap(0.12, rate)]
    else:
        saw = (1.0, 0.5, 0.33, 0.25, 0.2)
        parts = []
        for i in range(6):                                   # шість завивань сирени, тон іде вгору
            parts.append(_voice(780, 1560, 0.28, saw, 1.0, attack=0.01, release=0.03, rate=rate))
            parts.append(_gap(0.02, rate))
    y = np.concatenate(parts) if parts else np.zeros(1)
    y = np.tanh(1.6 * y) / np.tanh(1.6) if level >= 3 else y      # м'яке обмеження через tanh, звук стає гучнішим і щільнішим
    pk = float(np.max(np.abs(y))) or 1.0
    y = y / pk * (0.97 if level >= 3 else 0.88 if level == 2 else 0.75)
    data = (y * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
    return buf.getvalue()


class AlertManager:
    def __init__(self, enabled: bool = True, dry_run: bool = False) -> None:
        self.enabled = enabled
        self.muted = False
        self.dry_run = dry_run
        self.play_count = 0
        self._last: Dict[int, float] = {}
        self._q: "queue.Queue[Tuple[int, str]]" = queue.Queue(maxsize=2)
        self._cancel_level = 99          # сигнали цього рівня й вище, що зараз звучать, переривати
        self._playing = 0
        self._preempt = 0                # якщо зараз звучить сигнал нижчого рівня, його перериваємо
        self._hooks: List[Callable[[int, str], None]] = []
        self._stop = threading.Event()
        self._sys = platform.system()
        self._player = None
        if self._sys != "Windows":
            for cand in ("paplay", "aplay", "afplay"):
                if shutil.which(cand):
                    self._player = cand
                    break
        self._wav_cache: Dict[int, str] = {}
        self._raw_cache: Dict[int, bytes] = {}
        self._thread = threading.Thread(target=self._worker, name="alerts", daemon=True)
        self._thread.start()

    def add_hook(self, fn: Callable[[int, str], None]) -> None:
        self._hooks.append(fn)

    def cancel(self, min_level: int = 3) -> None:
        """Негайно зупиняє сигнали рівня >= min_level: очищає чергу й перериває той, що звучить (між тонами)."""
        keep = []
        try:
            while True:
                keep.append(self._q.get_nowait())
        except queue.Empty:
            pass
        for item in keep:
            if item[0] < min_level:
                try:
                    self._q.put_nowait(item)
                except queue.Full:
                    pass
        if self._playing >= min_level:
            self._cancel_level = min_level

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def trigger(self, level: int, reason: str, now: Optional[float] = None) -> bool:
        """Запит на сигнал. Повторні запити в межах cooldown ігноруються; вищий рівень перебиває нижчий."""
        if level <= 0:
            return False
        now = time.monotonic() if now is None else now
        last = self._last.get(level, -1e9)
        higher = max([self._last.get(l, -1e9) for l in COOLDOWN if l > level] or [-1e9])
        if now - last < COOLDOWN.get(level, 5.0) or (now - higher) < 1.5:
            return False
        self._last[level] = now
        if level >= 3 and 0 < self._playing < level:
            self._preempt = level                     # м'який сигнал не має затримувати тривогу
        for h in self._hooks:
            try:
                h(level, reason)
            except Exception as exc:  # хук не повинен ламати основний цикл
                log.debug("alert hook error: %s", exc)
        if not self.enabled or self.muted:
            return False
        try:
            self._q.put_nowait((level, reason))
        except queue.Full:
            try:            # черга повна: викидаємо найстаріший сигнал, свіжий потрібніший
                self._q.get_nowait()
                self._q.put_nowait((level, reason))
            except (queue.Empty, queue.Full):
                return False
        return True

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                level, reason = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            self.play_count += 1
            if self.dry_run:
                continue
            try:
                self._cancel_level = 99
                self._preempt = 0
                self._playing = level
                self._play(level)
                self._playing = 0
            except Exception as exc:
                log.debug("Звук недоступний: %s", exc)

    def _wav_path(self, level: int, raw: bytes) -> str:
        path = self._wav_cache.get(level)
        if path is None or not os.path.exists(path):
            fd, path = tempfile.mkstemp(suffix=f"_dg{level}.wav")
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            self._wav_cache[level] = path
        return path

    def _aborted(self, level: int) -> bool:
        return level >= self._cancel_level or level < self._preempt

    def _wav(self, level: int) -> bytes:
        raw = self._raw_cache.get(level)
        if raw is None:
            raw = synth_sound(level)
            self._raw_cache[level] = raw
        return raw

    def _play(self, level: int) -> None:
        raw = self._wav(level)
        dur = (len(raw) - 44) / 2.0 / RATE
        if self._sys == "Windows":
            import winsound  # type: ignore
            try:
                path = self._wav_path(level, raw)      # з пам'яті winsound асинхронно не грає, тому пишемо у файл
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                t_end = time.monotonic() + dur + 0.05
                while time.monotonic() < t_end:
                    if self._aborted(level):                 # очі відкрилися або прийшов вищий сигнал
                        winsound.PlaySound(None, winsound.SND_PURGE)
                        return
                    time.sleep(0.02)
                return
            except Exception as exc:                          # запасний варіант: простий сигнал динаміком
                log.debug("PlaySound недоступний (%s), використовую Beep", exc)
                for f, ms in PATTERNS.get(level, PATTERNS[2]):
                    if self._aborted(level):
                        return
                    if f <= 0:
                        time.sleep(ms / 1000.0)
                    else:
                        winsound.Beep(int(max(37, min(32767, f))), int(ms))
                return
        if self._player:
            path = self._wav_path(level, raw)
            proc = subprocess.Popen([self._player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t_end = time.monotonic() + dur + 1.0
            while proc.poll() is None and time.monotonic() < t_end:
                if self._aborted(level):
                    proc.terminate()
                    return
                time.sleep(0.02)
            if proc.poll() is None:
                proc.terminate()
        else:
            print("\a", end="", flush=True)

    def close(self) -> None:
        self._stop.set()
        for p in self._wav_cache.values():
            try:
                os.remove(p)
            except OSError:
                pass


class GpioBuzzer:
    """Зумер/світлодіод на GPIO (Raspberry Pi). Потребує gpiozero; без нього працює як заглушка."""

    def __init__(self, pin: int) -> None:
        self.dev = None
        try:
            from gpiozero import Buzzer  # type: ignore
            self.dev = Buzzer(pin)
            log.info("GPIO-зумер на піні %d", pin)
        except Exception as exc:
            log.warning("GPIO недоступний (%s) - зумер вимкнено", exc)

    def __call__(self, level: int, reason: str) -> None:
        if self.dev is None:
            return
        n = {1: 1, 2: 2, 3: 6}.get(level, 1)
        on = 0.25 if level < 3 else 0.15
        try:
            self.dev.beep(on_time=on, off_time=0.1, n=n, background=True)
        except Exception:
            pass
