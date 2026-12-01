"""Пошук обличчя через MediaPipe Face Landmarker (478 точок) і підрахунок EAR, MAR та пози для кадру."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from . import geometry as geo
from .config import ProcessingCfg
from .dsp import FrameQuality

log = logging.getLogger(__name__)


@dataclass
class Observation:
    """Що програма побачила на одному кадрі. Це вхід для FatigueEngine."""

    t: float
    face: bool = False
    ear: float = 0.0              # EAR двох очей; на повороті голови ближнє до камери око важить більше
    ear_l: float = 0.0
    ear_r: float = 0.0
    eye_w_r: float = 0.0          # видима ширина ока на зображенні, px (0 означає невідомо)
    eye_w_l: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0            # градуси, більше 0 означає голову вниз
    yaw: float = 0.0
    roll: float = 0.0
    pose_ok: bool = False
    iod: float = 0.0              # міжочна відстань, px
    eyes_occluded: bool = False   # темні окуляри чи щось закриває очі
    small_face: bool = False      # обличчя задалеко або замале
    pts: Optional[np.ndarray] = None            # (478, 3) координати точок у кадрі обробки
    frame_wh: Tuple[int, int] = (0, 0)
    quality: Optional[FrameQuality] = None
    infer_ms: float = 0.0
    roi: bool = False             # аналіз зроблено у вирізці з повного кадру (4K/1080p)
    src_wh: Tuple[int, int] = (0, 0)   # розмір кадру камери (до зменшення)


class FaceTracker:
    def __init__(self, cfg: ProcessingCfg, model_bytes: bytes) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.cfg = cfg
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max(1, cfg.num_faces),
            min_face_detection_confidence=cfg.min_detection_conf,
            min_face_presence_confidence=cfg.min_presence_conf,
            min_tracking_confidence=cfg.min_tracking_conf,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._pose = geo.HeadPoseEstimator()
        self._last_ts_ms = -1
        self._errors = 0

    def close(self) -> None:
        try:
            self._lm.close()
        except Exception:
            pass

    def process(self, frame_bgr: np.ndarray, t: float, quality: Optional[FrameQuality] = None,
                remap: Optional[Tuple[float, float, float, int, int]] = None) -> Observation:
        """remap=(ox, oy, k, W, H) передаємо, коли на вхід іде вирізка з великого кадру.

        Тоді точки переводимо в координати кадру обробки W x H за формулою x' = ox + x*k, і решта програми
        працює так само, як із цілим кадром.
        """
        h, w = frame_bgr.shape[:2]
        obs = Observation(t=t, frame_wh=(remap[3], remap[4]) if remap else (w, h), quality=quality)
        t0 = time.perf_counter()
        # MediaPipe в режимі VIDEO вимагає, щоб мітка часу кожного кадру була більша за попередню
        ts_ms = int(t * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        try:
            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._lm.detect_for_video(mp_img, ts_ms)
            self._errors = 0
        except Exception as exc:  # збій окремого кадру не повинен зупиняти програму
            self._errors += 1
            if self._errors in (1, 10, 100):
                log.warning("Помилка детектора (%d): %s", self._errors, exc)
            if self._errors > 300:
                raise
            obs.infer_ms = (time.perf_counter() - t0) * 1000.0
            return obs
        obs.infer_ms = (time.perf_counter() - t0) * 1000.0

        faces = res.face_landmarks
        if not faces:
            self._pose.reset()
            return obs

        # обираємо найбільше (найближче) обличчя
        best_iod, best_pts = -1.0, None
        for lms in faces:
            arr = np.array([(p.x * w, p.y * h, p.z * w) for p in lms], dtype=np.float32)
            iod = geo.interocular_distance(arr)
            if iod > best_iod:
                best_iod, best_pts = iod, arr
        pts = best_pts
        if pts is None or pts.shape[0] < 468:
            self._pose.reset()
            return obs

        obs.eyes_occluded = self._eyes_occluded(frame_bgr, pts)     # міряємо у вирізці, бо там очі найчіткіші
        obs.small_face = best_iod < self.cfg.min_iod_px
        if remap is not None:
            ox, oy, k, pw, ph = remap
            pts = pts.copy()
            pts[:, 0] = ox + pts[:, 0] * k
            pts[:, 1] = oy + pts[:, 1] * k
            pts[:, 2] = pts[:, 2] * k
            w, h = pw, ph
            best_iod = geo.interocular_distance(pts)
            obs.roi = True
        ear_r, ear_l = geo.eye_aspect_ratios(pts)
        obs.face = True
        obs.pts = pts
        obs.iod = float(best_iod)
        obs.ear_r, obs.ear_l = ear_r, ear_l
        obs.eye_w_r, obs.eye_w_l = geo.eye_widths_2d(pts)
        obs.ear = geo.pose_weighted_ear(ear_r, ear_l, obs.eye_w_r, obs.eye_w_l)
        obs.mar = geo.mouth_aspect_ratio(pts)
        angles = self._pose.estimate(pts, w, h)
        if angles is not None:
            obs.pitch, obs.yaw, obs.roll = angles
            obs.pose_ok = True
        return obs

    @staticmethod
    def _eye_box(pts: np.ndarray, idx, w: int, h: int, pad: float = 0.25):
        sel = pts[idx, :2]
        x0, y0 = sel.min(axis=0)
        x1, y1 = sel.max(axis=0)
        pw, ph = (x1 - x0) * pad, (y1 - y0) * pad + 2
        x0, x1 = int(max(0, x0 - pw)), int(min(w, x1 + pw))
        y0, y1 = int(max(0, y0 - ph)), int(min(h, y1 + ph))
        return x0, y0, x1, y1

    def _eyes_occluded(self, frame: np.ndarray, pts: np.ndarray) -> bool:
        """Темні окуляри: області обох очей дуже темні й майже однотонні."""
        h, w = frame.shape[:2]
        dark_cnt = 0
        for idx in (geo.R_EYE_CONTOUR, geo.L_EYE_CONTOUR):
            x0, y0, x1, y1 = self._eye_box(pts, idx, w, h)
            if x1 - x0 < 6 or y1 - y0 < 4:
                continue
            roi = frame[y0:y1, x0:x1]
            g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
            m, s = cv2.meanStdDev(g)
            if float(m[0][0]) < 38.0 and float(s[0][0]) < 14.0:
                dark_cnt += 1
        return dark_cnt >= 2
