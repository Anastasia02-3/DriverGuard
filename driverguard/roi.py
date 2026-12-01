"""Аналіз обличчя у вирізці з повного кадру (для камер 1080p і 4K).

Нейромережі для точок обличчя потрібен невеликий кадр, близько 640 px. Якщо стиснути весь кадр 4K до 640 px,
обличчя займе кілька десятків пікселів, а очі зовсім кілька, і з 4K не буде жодної користі.

Тому робимо у два кроки, як у візуальних трекерах:
  1) обличчя шукаємо в зменшеному кадрі (це швидко);
  2) з повного кадру вирізаємо квадрат навколо обличчя (приблизно 2,3 його розміру) і віддаємо в нейромережу,
     тоді очі видно в справжній роздільності камери;
  3) знайдені точки переводимо назад у координати кадру обробки, тож решта програми
     (EAR, PERCLOS, інтерфейс) навіть не знає, що аналіз ішов у вирізці.
Якщо у вирізці обличчя загубилось, наступний кадр знову аналізуємо цілим.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from . import geometry as geo
from .config import ProcessingCfg
from .dsp import FrameQuality, ImageEnhancer
from .tracker import FaceTracker, Observation

log = logging.getLogger(__name__)


# Вікна для пошуку малого обличчя в повному кадрі: (частка ширини кадру, центр x, центр y).
# Кожен кадр без обличчя пробує наступне вікно, повний огляд займає близько 6 кадрів.
SEARCH_WINDOWS = [(0.55, 0.5, 0.5), (0.55, 0.28, 0.5), (0.55, 0.72, 0.5),
                  (0.30, 0.5, 0.5), (0.30, 0.3, 0.5), (0.30, 0.7, 0.5)]


class FaceRoi:
    def __init__(self, cfg: ProcessingCfg, model_bytes: bytes, tracker: Optional[FaceTracker] = None) -> None:
        self.cfg = cfg
        self._model = model_bytes
        self._tr = tracker                      # другий екземпляр нейромережі, створюється, коли вперше знадобиться
        self.box: Optional[Tuple[float, float, float]] = None     # (центр x, центр y, сторона) у пікселях повного кадру
        self._ts: Optional[FaceTracker] = None  # окремий екземпляр для пошуку по вікнах
        self._si = 0

    # --- керування ---
    def wanted(self, full: np.ndarray) -> bool:
        return bool(self.cfg.roi_enable) and full.shape[1] >= self.cfg.roi_min_width

    def reset(self) -> None:
        self.box = None

    def close(self) -> None:
        for t in (self._tr, self._ts):
            if t is not None:
                t.close()

    # --- геометрія ---
    def seed(self, obs: Observation, full_wh: Tuple[int, int]) -> None:
        """Запам'ятовує, де знайшли обличчя (obs.pts у координатах кадру обробки)."""
        if not obs.face or obs.pts is None or obs.frame_wh[0] <= 0:
            self.box = None
            return
        k = full_wh[0] / float(obs.frame_wh[0])
        self._update_box(obs.pts[:, :2] * k, full_wh)

    def _update_box(self, pts_full: np.ndarray, full_wh: Tuple[int, int]) -> None:
        oval = pts_full[geo.FACE_OVAL]
        x0, y0 = oval.min(axis=0)
        x1, y1 = oval.max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(x1 - x0, y1 - y0) * float(self.cfg.roi_margin)
        side = float(min(max(side, 256.0), min(full_wh)))
        if self.box is not None:                       # згладжування, щоб вирізка не тремтіла
            bx, by, bs = self.box
            cx, cy, side = 0.5 * bx + 0.5 * cx, 0.5 * by + 0.5 * cy, 0.5 * bs + 0.5 * side
        self.box = (float(cx), float(cy), float(side))

    def useful(self) -> bool:
        """Вирізка має сенс, тільки коли обличчя в кадрі обробки дрібне (вирізка ненабагато більша за вхід мережі)."""
        return self.box is not None and self.box[2] <= self.cfg.roi_side * self.cfg.roi_max_scale

    # --- основний шлях ---
    def analyze(self, full: np.ndarray, proc: np.ndarray, t: float, q: Optional[FrameQuality],
                enhancer: ImageEnhancer, global_tracker: FaceTracker) -> Observation:
        """Аналіз кадру по черзі: спершу вирізка, потім зменшений кадр, потім пошук по вікнах."""
        fh, fw = full.shape[:2]
        pwh = (proc.shape[1], proc.shape[0])
        if self.useful():
            obs = self.process(full, pwh, t, q, enhancer)
            if obs is not None:
                return obs
        obs = global_tracker.process(enhancer.enhance(proc, q) if q is not None else proc, t, q)
        obs.src_wh = (fw, fh)
        if obs.face:
            self.seed(obs, (fw, fh))
            return obs
        if self.cfg.roi_search:
            found = self.search(full, pwh, t, q, enhancer)
            if found is not None:
                return found
        return obs

    def search(self, full: np.ndarray, proc_wh: Tuple[int, int], t: float, q: Optional[FrameQuality],
               enhancer: ImageEnhancer) -> Optional[Observation]:
        """Шукає мале обличчя в одному вікні повного кадру (за один виклик одне вікно)."""
        fh, fw = full.shape[:2]
        f, cxr, cyr = SEARCH_WINDOWS[self._si % len(SEARCH_WINDOWS)]
        self._si += 1
        w = int(fw * f)
        h = int(fh * f)
        x0 = int(min(max(cxr * fw - w / 2.0, 0), fw - w))
        y0 = int(min(max(cyr * fh - h / 2.0, 0), fh - h))
        crop = full[y0:y0 + h, x0:x0 + w]
        ow = int(min(w, self.cfg.roi_side))
        oh = max(1, int(round(h * ow / w)))
        if ow != w:
            crop = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA)
        if q is not None:
            crop = enhancer.enhance(crop, q)
        if self._ts is None:
            self._ts = FaceTracker(self.cfg, self._model)
        pw, ph = proc_wh
        kf = pw / float(fw)
        obs = self._ts.process(crop, t, q, remap=(x0 * kf, y0 * kf, (w / float(ow)) * kf, pw, ph))
        obs.src_wh = (fw, fh)
        if not obs.face:
            return None
        self.box = None
        self._update_box(obs.pts[:, :2] / kf, (fw, fh))
        self._si = 0
        return obs

    def crop_rect(self, full_wh: Tuple[int, int]) -> Optional[Tuple[int, int, int]]:
        """(x0, y0, сторона) вирізки, яка повністю лежить усередині кадру."""
        if self.box is None:
            return None
        cx, cy, side = self.box
        fw, fh = full_wh
        s = int(round(min(side, fw, fh)))
        x0 = int(round(min(max(cx - s / 2.0, 0), fw - s)))
        y0 = int(round(min(max(cy - s / 2.0, 0), fh - s)))
        return x0, y0, s

    # --- аналіз ---
    def process(self, full: np.ndarray, proc_wh: Tuple[int, int], t: float, q: Optional[FrameQuality],
                enhancer: ImageEnhancer) -> Optional[Observation]:
        """Спостереження у вирізці або None, тоді кадр аналізуємо повністю."""
        fh, fw = full.shape[:2]
        rect = self.crop_rect((fw, fh))
        if rect is None:
            return None
        x0, y0, s = rect
        crop = full[y0:y0 + s, x0:x0 + s]
        out = int(min(s, self.cfg.roi_side))
        if out != s:
            crop = cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA)
        if q is not None:
            crop = enhancer.enhance(crop, q)
        if self._tr is None:
            self._tr = FaceTracker(self.cfg, self._model)
        pw, ph = proc_wh
        k_full = pw / float(fw)                       # коефіцієнт з повного кадру в кадр обробки
        remap = (x0 * k_full, y0 * k_full, (s / float(out)) * k_full, pw, ph)
        obs = self._tr.process(crop, t, q, remap=remap)
        obs.src_wh = (fw, fh)
        if not obs.face:
            self.box = None
            self._tr_reset()
            return None
        self._update_box(obs.pts[:, :2] / k_full, (fw, fh))
        return obs

    def _tr_reset(self) -> None:
        pose = getattr(self._tr, "_pose", None)
        if pose is not None:
            try:
                pose.reset()
            except Exception:  # noqa: BLE001
                pass
