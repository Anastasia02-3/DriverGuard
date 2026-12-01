"""Захоплення відео: вебкамера, відеофайл, RTSP/IP-камера, GStreamer (Raspberry Pi).

Для живої камери кадри читає окремий потік, і зберігається тільки найновіший кадр. Тоді затримка
не накопичується, навіть якщо обробка повільніша за камеру.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from . import sources
from .config import CameraCfg

log = logging.getLogger(__name__)

Frame = Tuple[np.ndarray, float]


class FrameSource:
    def __init__(self, cfg: CameraCfg) -> None:
        self.cfg = cfg
        self.cap: Optional[cv2.VideoCapture] = None
        self.name = str(cfg.source)
        self.is_file = False
        self.fps = float(cfg.fps)
        self.eof = False
        self._lock = threading.Condition()
        self._latest: Optional[Frame] = None
        self._seq = 0
        self._last_seq = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._t_offset = 0.0
        self._last_pts = -1.0
        self._wall0: Optional[float] = None
        self._pts0 = 0.0
        self.frames_total = 0
        self.reconnects = 0
        self.live_fail = False
        self.active: Optional[sources.Candidate] = None
        self._cands: list = []
        self._switch_req = False
        self._usb_ring: Optional[list] = None
        self.frame_wh = (0, 0)          # фактичний розмір кадру камери (ширина, висота)
        self.downshifted: Optional[Tuple[int, int]] = None   # до якого режиму знизили, якщо 4K ішло надто повільно
        self._rate_t0 = 0.0
        self._rate_n = 0
        self._rate_done = False

    # --- відкриття ---
    def _try_candidates(self, cands, quick: bool = False) -> bool:
        for c in cands:
            try:
                res = sources.open_candidate(c, self.cfg.width, self.cfg.height, self.cfg.fps, quick=quick)
            except Exception:  # noqa: BLE001
                continue
            if res is not None:
                self.cap, self.name = res
                self.active = c
                self.is_file = False
                return True
        return False

    def open(self) -> bool:
        src = str(self.cfg.source).strip()
        try:
            cands = sources.resolve(src)
        except ValueError as exc:
            log.error("%s", exc)
            return False
        self._cands = cands
        if src.lower() in ("", "auto"):
            # автовибір: кольорова камера з найбільшою роздільністю; ІЧ-камеру Windows Hello і віртуальні чорні пропускаємо
            found = sources.open_best_usb(self.cfg.width, self.cfg.height, self.cfg.fps)
            if found is None:
                return False
            self.cap, idx, info = found
            self.name = f"USB-камера {idx}"
            self.active = sources.Candidate(self.name, "index", idx)
            self._cands = [self.active]          # при перепідключенні повертаємось саме до цієї камери
            self.is_file = False
            log.info("Автовибір: %s, кадр %dx%d (%s)", self.name, info.get("width", 0), info.get("height", 0),
                     info.get("backend", "?"))
        elif cands and cands[0].kind == "other":
            # відеофайл, GStreamer-конвеєр або невідомий формат
            target = str(cands[0].target)
            if " ! " in target or target.lower().startswith("gst:"):
                pipe = target[4:] if target.lower().startswith("gst:") else target
                self.cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
            else:
                self.cap = cv2.VideoCapture(target)
            self.name = os.path.basename(target) if os.path.exists(target) else target
            if self.cap is None or not self.cap.isOpened():
                if self.cap is not None:
                    self.cap.release()
                self.cap = None
                return False
            self.is_file = os.path.isfile(target)
        elif not self._try_candidates(cands):
            return False
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap is not None else 0.0
        if fps and 1.0 < fps < 240.0:
            self.fps = float(fps)
        if self.is_file:
            log.info("Відеоджерело відкрито: %s (%.1f fps)", self.name, self.fps)
        else:
            self._thread = threading.Thread(target=self._grab_loop, name="grabber", daemon=True)
            self._thread.start()
            log.info("Відеоджерело відкрито: %s (%.1f fps, запитано %dx%d)", self.name, self.fps,
                     self.cfg.width, self.cfg.height)
        return True

    def request_switch(self) -> None:
        """Клавіша N: перейти до наступної USB-камери. Саме перемикання робить потік захоплення."""
        self._switch_req = True

    def _do_switch(self) -> None:
        self._switch_req = False
        if self.is_file:
            return
        if self._usb_ring is None:
            self._usb_ring = [c["index"] for c in sources.scan_usb(8)]
        ring = self._usb_ring
        if len(ring) < 2:
            log.info("Інших USB-камер не знайдено")
            return
        cur = None
        if self.active is not None and self.active.kind == "index":
            cur = int(self.active.target)
        nxt = ring[(ring.index(cur) + 1) % len(ring)] if cur in ring else ring[0]
        old = self.cap
        self.cap = None
        try:
            if old is not None:
                old.release()
        except Exception:  # noqa: BLE001
            pass
        cand = sources.Candidate(f"USB-камера {nxt}", "index", nxt)
        if self._try_candidates([cand]):
            self.cfg.source = str(nxt)
            self._cands = [cand]
            log.info("Перемкнуто на %s", self.name)

    # --- читання з камери в окремому потоці ---
    def _grab_loop(self) -> None:
        fails = 0
        while not self._stop.is_set():
            if self._switch_req:
                self._do_switch()
            cap = self.cap
            if cap is None:
                time.sleep(0.2)
                fails += 1
                if fails > 15:  # камеру не вдалось повернути, пробуємо ще
                    self._reconnect()
                    fails = 0
                continue
            try:
                ok, fr = cap.read()
            except Exception:  # noqa: BLE001
                ok, fr = False, None
            if not ok or fr is None or not fr.size:
                fails += 1
                time.sleep(0.02)
                if fails > 60:  # приблизно 1,5 с без кадрів, перепідключаємось
                    self._reconnect()
                    fails = 0
                continue
            fails = 0
            self.live_fail = False
            t = time.monotonic()
            if self.cfg.mirror:
                fr = cv2.flip(fr, 1)
            self.frame_wh = (fr.shape[1], fr.shape[0])
            if not self._rate_done:
                self._watch_rate(cap, fr.shape[1], t)
            # лишаємо тільки найновіший кадр (тіпа буфер на один кадр), старий просто перезаписується
            with self._lock:
                self._latest = (fr, t)
                self._seq += 1
                self.frames_total += 1
                self._lock.notify_all()

    # --- контроль швидкості камери ---
    MIN_RATE_4K = 12.0          # к/с; якщо менше, 4K по цьому кабелю чи порту не тягне, і режим знижуємо
    RATE_WINDOW_S = 8.0

    def _watch_rate(self, cap, width: int, now: float) -> None:
        """Через 8 с роботи перевіряє, скільки кадрів на секунду камера віддає насправді. Якщо це 4K і менше 12 к/с
        (зазвичай порт USB 2.0 або слабкий кабель), самі переходимо на 2K чи Full HD, щоб відео не смикалось.
        """
        if self._rate_t0 == 0.0:
            self._rate_t0, self._rate_n = now, 0
            return
        self._rate_n += 1
        span = now - self._rate_t0
        if span < self.RATE_WINDOW_S:
            return
        self._rate_done = True
        rate = self._rate_n / span if span > 0 else 0.0
        if width < 3000 or rate >= self.MIN_RATE_4K or self.is_file or not hasattr(cap, "set"):
            return
        log.warning("Камера віддає 4K лише %.1f к/с - знижуємо роздільність", rate)
        for w, h in ((2560, 1440), (1920, 1080)):
            try:
                sources._set_mode(cap, w, h, self.cfg.fps)
                fr = sources._read_ok(cap, 8)
            except Exception:  # noqa: BLE001
                fr = None
            if fr is not None and fr.shape[1] >= 0.9 * w:
                self.downshifted = (fr.shape[1], fr.shape[0])
                msg = (f"Камера віддавала 4K лише {rate:.0f} к/с (схоже на порт USB 2.0 або слабкий кабель) - "
                       f"автоматично перейшли на {fr.shape[1]}x{fr.shape[0]}.")
                print("[УВАГА] " + msg, file=sys.stderr)
                log.warning(msg)
                return

    def _reconnect(self) -> None:
        self.live_fail = True
        self.reconnects += 1
        log.warning("Втрачено відеопотік, спроба перепідключення (%d)…", self.reconnects)
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:  # noqa: BLE001
            pass
        self.cap = None
        time.sleep(1.0)
        try:
            cands = self._cands or sources.resolve(str(self.cfg.source))
            if cands and cands[0].kind == "other":
                self.cap = cv2.VideoCapture(str(cands[0].target))
            else:
                self._try_candidates(cands, quick=True)
        except Exception as exc:  # pragma: no cover  # noqa: BLE001
            log.error("Помилка перепідключення: %s", exc)

    # --- читання кадру ---
    def read(self, timeout: float = 1.0) -> Optional[Frame]:
        """Повертає (кадр BGR, час у секундах) або None, якщо нового кадру немає чи файл закінчився."""
        if self.is_file:
            return self._read_file()
        deadline = time.monotonic() + timeout
        with self._lock:
            # чекаємо, поки потік камери покладе новий кадр
            while self._seq == self._last_seq:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._lock.wait(rem)
            self._last_seq = self._seq
            return self._latest

    def _read_file(self) -> Optional[Frame]:
        if self.cap is None:
            return None
        ok, fr = self.cap.read()
        if not ok or fr is None:
            if self.cfg.loop_file:
                dur = max(0.0, self._last_pts) + 1.0 / max(self.fps, 1.0)
                self._t_offset += dur
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._wall0 = None
                self._last_pts = -1.0
                ok, fr = self.cap.read()
            if not ok or fr is None:
                self.eof = True
                return None
        pos = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        pts = pos / 1000.0 if pos and pos > 0 else (self.frames_total / max(self.fps, 1.0))
        if pts <= self._last_pts:
            pts = self._last_pts + 1.0 / max(self.fps, 1.0)
        self._last_pts = pts
        self.frames_total += 1
        # файл відтворюємо в темпі запису, ніби це жива камера
        if self.cfg.realtime_file:
            now = time.monotonic()
            if self._wall0 is None:
                self._wall0, self._pts0 = now, pts
            lag = (self._wall0 + (pts - self._pts0)) - now
            if lag > 0:
                time.sleep(min(lag, 0.5))
        if self.cfg.mirror:
            fr = cv2.flip(fr, 1)
        return fr, pts + self._t_offset

    # --- закриття ---
    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
