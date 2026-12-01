"""Запис сесії: метрики в CSV раз на секунду, події в JSONL, кліпання, знімки подій, відео і підсумок."""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .core_types import EngineState, Event

log = logging.getLogger(__name__)

BLINK_FIELDS = ["t_start", "t_end", "dur", "min_open", "long", "pattern"]
CSV_FIELDS = ["t", "wall", "stage", "score", "perclos", "blink_rate", "blink_dur", "yawns", "nods",
              "microsleeps", "long_blinks", "openness", "ear", "mar", "pitch_d", "yaw_d", "speed_kmh", "closure_s", "alert",
              "pattern", "ibi_s", "open_s", "turned"]


class SessionRecorder:
    def __init__(self, base_dir: str, csv_on: bool = True, video: bool = False, snapshots: bool = True) -> None:
        self.ok = True
        self.dir = Path(base_dir) / time.strftime("%Y%m%d_%H%M%S")
        self._csv_fh = None
        self._csv = None
        self._ev_fh = None
        self._bl_fh = None
        self._bl = None
        self._last_row_t = -1e9
        self._video: Optional[cv2.VideoWriter] = None
        self._video_wanted = video
        self._snap_on = snapshots
        self._snap_n = 0
        self._t0 = time.time()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            if csv_on:
                self._csv_fh = open(self.dir / "metrics.csv", "w", newline="", encoding="utf-8")
                self._csv = csv.DictWriter(self._csv_fh, fieldnames=CSV_FIELDS)
                self._csv.writeheader()
            self._ev_fh = open(self.dir / "events.jsonl", "w", encoding="utf-8")
            if csv_on:
                # усі кліпання, і довгі, і звичайні: з них потім будуються ряди "інтервал" і "відкриті очі"
                self._bl_fh = open(self.dir / "blinks.csv", "w", newline="", encoding="utf-8")
                self._bl = csv.DictWriter(self._bl_fh, fieldnames=BLINK_FIELDS)
                self._bl.writeheader()
            if snapshots:
                (self.dir / "snapshots").mkdir(exist_ok=True)
        except OSError as exc:
            log.warning("Запис сеансу вимкнено: %s", exc)
            self.ok = False

    def log_state(self, st: EngineState, speed_kmh: Optional[float]) -> None:
        if not self.ok or self._csv is None or st.t - self._last_row_t < 1.0:
            return
        self._last_row_t = st.t
        try:
            self._csv.writerow({
                "t": round(st.t, 2), "wall": time.strftime("%H:%M:%S"), "stage": int(st.stage),
                "score": round(st.score, 1), "perclos": round(st.perclos, 4), "blink_rate": round(st.blink_rate, 1),
                "blink_dur": round(st.blink_dur, 3), "yawns": st.yawns, "nods": st.nods,
                "microsleeps": st.microsleeps, "long_blinks": st.long_blinks, "openness": round(st.openness, 3),
                "ear": round(st.ear, 3), "mar": round(st.mar, 3), "pitch_d": round(st.pitch_d, 1),
                "yaw_d": round(st.yaw_d, 1), "speed_kmh": "" if speed_kmh is None else round(speed_kmh, 1),
                "closure_s": round(st.closure_s, 2), "alert": st.alert_reason,
                "pattern": st.blink_pattern, "ibi_s": round(st.ibi_s, 2), "open_s": round(st.open_s, 2),
                "turned": int(st.eyes_turned)})   # 1 означає, що голова сильно повернута і повіки не оцінювались
            if int(st.t) % 10 == 0 and self._csv_fh is not None:
                self._csv_fh.flush()
        except (OSError, ValueError) as exc:
            log.warning("Помилка запису CSV: %s", exc)
            self.ok = False

    def log_event(self, ev: Event) -> None:
        if not self.ok or self._ev_fh is None:
            return
        if ev.kind in ("blink", "long_blink"):
            self._log_blink(ev)
        if ev.kind == "blink" and not ev.data.get("long"):
            return
        try:
            d = ev.to_dict()
            d["wall"] = time.strftime("%H:%M:%S")
            self._ev_fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            self._ev_fh.flush()
        except (OSError, ValueError, TypeError) as exc:
            log.warning("Помилка запису події: %s", exc)

    def _log_blink(self, ev: Event) -> None:
        if self._bl is None:
            return
        try:
            t0 = float(ev.data.get("t_start", ev.t - float(ev.data.get("dur", 0.0))))
            dur = float(ev.data.get("dur", 0.0))
            self._bl.writerow({"t_start": round(t0, 3), "t_end": round(t0 + dur, 3), "dur": round(dur, 3),
                               "min_open": ev.data.get("min_open", ""), "long": int(bool(ev.data.get("long"))),
                               "pattern": ev.data.get("pattern", "")})
        except (OSError, ValueError, TypeError) as exc:
            log.warning("Помилка запису кліпання: %s", exc)

    def snapshot(self, frame: np.ndarray, tag: str) -> Optional[Path]:
        if not self.ok or not self._snap_on or self._snap_n >= 300:
            return None
        self._snap_n += 1
        path = self.dir / "snapshots" / f"{time.strftime('%H%M%S')}_{tag}.jpg"
        try:
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return path
        except Exception:
            return None

    def write_video(self, frame: np.ndarray, fps: float = 20.0) -> None:
        if not self.ok or not self._video_wanted:
            return
        if self._video is None:
            h, w = frame.shape[:2]
            self._vsize = (w, h)
            for fourcc, ext in (("mp4v", "mp4"), ("MJPG", "avi")):
                vw = cv2.VideoWriter(str(self.dir / f"session.{ext}"), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
                if vw.isOpened():
                    self._video = vw
                    break
            if self._video is None:
                log.warning("Не вдалося створити відеофайл - запис відео вимкнено")
                self._video_wanted = False
                return
        vs = getattr(self, "_vsize", None)
        if vs is not None and (frame.shape[1], frame.shape[0]) != vs:
            frame = cv2.resize(frame, vs, interpolation=cv2.INTER_AREA)   # вікно могли розтягнути
        self._video.write(frame)

    def close(self, summary: Optional[Dict[str, Any]] = None) -> None:
        try:
            if summary is not None and self.ok:
                summary = dict(summary)
                summary["duration_s"] = round(time.time() - self._t0, 1)
                with open(self.dir / "summary.json", "w", encoding="utf-8") as fh:
                    json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
        except (OSError, TypeError) as exc:
            log.warning("Не вдалося записати summary.json: %s", exc)
        for fh in (self._csv_fh, self._ev_fh, self._bl_fh):
            try:
                if fh is not None:
                    fh.close()
            except OSError:
                pass
        if self._video is not None:
            self._video.release()
