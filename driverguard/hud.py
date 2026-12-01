"""Графічний інтерфейс у вікні OpenCV.

Фігури малюємо через cv2, а текст (кирилицю) через Pillow, одним проходом на кадр.
Статичні елементи (панелі, підписи) малюються один раз і далі копіюються з кешу.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import geometry as geo
from .config import Config
from .core_types import EngineState, Event
from .dsp import linear_slope
from .i18n import tr
from .series import (DRY, FATIGUE, NONE, NORMAL, RARE, BlinkRec, BlinkSeries, dry_rate, dry_reference_wave,
                     reference_wave, wave_from_blinks)
from .speed import SpeedReading
from .tracker import Observation

try:  # Pillow потрібен для кирилиці
    from PIL import Image, ImageDraw, ImageFont
    HAVE_PIL = True
except Exception:  # pragma: no cover
    HAVE_PIL = False

W, H = 1280, 720

RGB = Tuple[int, int, int]

THEMES: Dict[str, Dict[str, object]] = {
    "dark": dict(BG=(11, 15, 20), PANEL=(18, 25, 35), BORDER=(34, 46, 62), TEXT=(240, 245, 250),
                 MUTED=(176, 188, 203), GREEN=(46, 204, 113), YELLOW=(241, 196, 15), ORANGE=(255, 159, 26),
                 RED=(255, 71, 87), BLUE=(59, 130, 246), CYAN=(34, 211, 238),
                 CHIP_BG=(11, 15, 20), CHIP_TEXT=(240, 245, 250), WARN=(250, 204, 21), INK=0.0,
                 PANEL_R=12, HEARTS=False),
    # рожева тема: пастельні кольори, великі заокруглення, сердечка
    "rose": dict(BG=(255, 232, 242), PANEL=(255, 248, 252), BORDER=(246, 176, 208), TEXT=(58, 14, 50),
                 MUTED=(112, 48, 94), GREEN=(38, 190, 140), YELLOW=(255, 178, 40), ORANGE=(255, 118, 84),
                 RED=(228, 36, 104), BLUE=(150, 108, 240), CYAN=(255, 92, 170),
                 CHIP_BG=(58, 12, 50), CHIP_TEXT=(255, 246, 251), WARN=(158, 74, 0), INK=0.45,
                 PANEL_R=22, HEARTS=True),
}
BG: RGB = THEMES["dark"]["BG"]  # type: ignore[assignment]
PANEL: RGB = THEMES["dark"]["PANEL"]  # type: ignore[assignment]
BORDER: RGB = THEMES["dark"]["BORDER"]  # type: ignore[assignment]
TEXT: RGB = THEMES["dark"]["TEXT"]  # type: ignore[assignment]
MUTED: RGB = THEMES["dark"]["MUTED"]  # type: ignore[assignment]
GREEN: RGB = THEMES["dark"]["GREEN"]  # type: ignore[assignment]
YELLOW: RGB = THEMES["dark"]["YELLOW"]  # type: ignore[assignment]
ORANGE: RGB = THEMES["dark"]["ORANGE"]  # type: ignore[assignment]
RED: RGB = THEMES["dark"]["RED"]  # type: ignore[assignment]
BLUE: RGB = THEMES["dark"]["BLUE"]  # type: ignore[assignment]
CYAN: RGB = THEMES["dark"]["CYAN"]  # type: ignore[assignment]
CHIP_BG: RGB = THEMES["dark"]["CHIP_BG"]  # type: ignore[assignment]
CHIP_TEXT: RGB = THEMES["dark"]["CHIP_TEXT"]  # type: ignore[assignment]
WARN: RGB = THEMES["dark"]["WARN"]  # type: ignore[assignment]
INK: float = 0.0       # наскільки затемнювати кольорові написи на світлому тлі
PANEL_R: int = 12
HEARTS: bool = False
STAGE_COL = [GREEN, YELLOW, ORANGE, RED]


def apply_theme(name: str) -> str:
    """Перемикає палітру модуля (усі функції малювання читають глобальні кольори під час виклику)."""
    global BG, PANEL, BORDER, TEXT, MUTED, GREEN, YELLOW, ORANGE, RED, BLUE, CYAN, CHIP_BG, CHIP_TEXT
    global PANEL_R, HEARTS, STAGE_COL, WARN, INK
    name = name if name in THEMES else "dark"
    th = THEMES[name]
    BG, PANEL, BORDER, TEXT, MUTED = th["BG"], th["PANEL"], th["BORDER"], th["TEXT"], th["MUTED"]  # type: ignore[assignment]
    GREEN, YELLOW, ORANGE, RED, BLUE, CYAN = (th["GREEN"], th["YELLOW"], th["ORANGE"], th["RED"],  # type: ignore[assignment]
                                              th["BLUE"], th["CYAN"])
    CHIP_BG, CHIP_TEXT = th["CHIP_BG"], th["CHIP_TEXT"]  # type: ignore[assignment]
    PANEL_R, HEARTS = int(th["PANEL_R"]), bool(th["HEARTS"])  # type: ignore[arg-type]
    WARN, INK = th["WARN"], float(th["INK"])  # type: ignore[assignment,arg-type]
    STAGE_COL = [GREEN, YELLOW, ORANGE, RED]
    return name


def bgr(c: RGB) -> Tuple[int, int, int]:
    return (c[2], c[1], c[0])


def mix(a: RGB, b: RGB, k: float) -> RGB:
    return (int(a[0] + (b[0] - a[0]) * k), int(a[1] + (b[1] - a[1]) * k), int(a[2] + (b[2] - a[2]) * k))


def ink(c: RGB) -> RGB:
    """Колір для тексту: на світлій темі кольори затемнюються, щоб напис добре читався."""
    return mix(c, (40, 10, 36), INK) if INK > 0 else c


# ============================================================================
# Шрифти
# ============================================================================
class FontBook:
    CANDIDATES_REG = [
        "segoeui.ttf", "arial.ttf", "calibri.ttf", "tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
    ]
    CANDIDATES_BOLD = [
        "segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "tahomabd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
    ]

    def __init__(self, user_path: str = "") -> None:
        self.reg = self._find(([user_path] if user_path else []) + self._local() + self.CANDIDATES_REG)
        self.bold = self._find(self._local(bold=True) + self.CANDIDATES_BOLD) or self.reg
        self.ok = HAVE_PIL and self.reg is not None
        self._cache: Dict[Tuple[int, bool], "ImageFont.FreeTypeFont"] = {}

    @staticmethod
    def _local(bold: bool = False) -> List[str]:
        d = Path(__file__).resolve().parent.parent / "assets"
        names = ["font-bold.ttf"] if bold else ["font.ttf"]
        return [str(d / n) for n in names]

    @staticmethod
    def _find(cands: List[str]) -> Optional[str]:
        if not HAVE_PIL:
            return None
        for c in cands:
            if not c:
                continue
            try:
                f = ImageFont.truetype(c, 14)
                if f.getlength("Жїє") > 0:   # має підтримувати кирилицю
                    return c
            except Exception:
                continue
        return None

    def get(self, size: int, bold: bool = False):
        key = (size, bold)
        f = self._cache.get(key)
        if f is None:
            path = (self.bold if bold else self.reg) or self.reg
            f = ImageFont.truetype(path, size)
            self._cache[key] = f
        return f


TextCmd = Tuple[int, int, str, int, RGB, str, bool]


class TextLayer:
    """Накопичує команди тексту й малює їх одним проходом."""

    def __init__(self, fonts: FontBook) -> None:
        self.fonts = fonts
        self.cmds: List[TextCmd] = []
        self._wcache: Dict[Tuple[str, int, bool], float] = {}

    def clear(self) -> None:
        self.cmds.clear()

    def add(self, x: int, y: int, text: str, size: int = 14, color: Optional[RGB] = None, anchor: str = "lm",
            bold: bool = False) -> None:
        self.cmds.append((int(x), int(y), text, size, TEXT if color is None else color, anchor, bold))

    def fit(self, text: str, size: int, max_w: int, bold: bool = False, min_size: int = 12) -> int:
        """Найбільший розмір шрифту (не більший за size), при якому текст вміщується в max_w."""
        while size > min_size and self.width(text, size, bold) > max_w:
            size -= 1
        return size

    def _draw_pil(self, img_bgr: np.ndarray, scale: float, ox: int, oy: int) -> np.ndarray:
        pil = Image.fromarray(np.ascontiguousarray(img_bgr))
        d = ImageDraw.Draw(pil)
        for x, y, text, size, color, anchor, bold in self.cmds:
            try:
                d.text((int(round(x * scale)) + ox, int(round(y * scale)) + oy), text,
                       font=self.fonts.get(max(6, int(round(size * scale))), bold),
                       fill=(color[2], color[1], color[0]), anchor=anchor)
            except Exception:
                pass
        return np.asarray(pil)

    def width(self, text: str, size: int, bold: bool = False) -> float:
        key = (text, size, bold)
        w = self._wcache.get(key)
        if w is None:
            w = float(self.fonts.get(size, bold).getlength(text)) if self.fonts.ok else len(text) * size * 0.55
            if len(self._wcache) > 4000:          # кеш ширин: ті самі підписи вимірюються щокадру
                self._wcache.clear()
            self._wcache[key] = w
        return w

    def wrap(self, text: str, size: int, max_w: int, bold: bool = False, max_lines: int = 2) -> List[str]:
        words, lines, cur = text.split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if self.width(t, size, bold) <= max_w or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = lines[-1].rstrip(" .,") + "…"
        return lines

    def draw(self, img_bgr: np.ndarray, scale: float = 1.0, ox: int = 0, oy: int = 0,
             region: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """Малює текст. scale, ox і oy задають масштаб і зсув, щоб літери писались одразу в розмірі вікна.
        Якщо ж розтягувати готову картинку, текст розмивається.
        """
        if not self.cmds:
            return img_bgr
        if self.fonts.ok:
            # PIL отримує BGR-масив так, ніби це RGB, тому колір тексту подаємо в оберненому порядку (B, G, R).
            # Так не треба двічі перетворювати кольори всього кадру (на великому вікні це кілька мс на кадр).
            # region (x0, y0, x1, y1) у логічних координатах: весь текст лежить у цій ділянці, і PIL обробляє
            # тільки її.
            if region is not None:
                h, w = img_bgr.shape[:2]
                rx0, ry0 = max(0, int(region[0] * scale) + ox), max(0, int(region[1] * scale) + oy)
                rx1, ry1 = min(w, int(round(region[2] * scale)) + ox + 1), min(h, int(round(region[3] * scale)) + oy + 1)
                if rx1 <= rx0 or ry1 <= ry0:
                    return img_bgr
                out = img_bgr if img_bgr.flags.writeable else img_bgr.copy()
                out[ry0:ry1, rx0:rx1] = self._draw_pil(out[ry0:ry1, rx0:rx1], scale, ox - rx0, oy - ry0)
                return out
            return self._draw_pil(img_bgr, scale, ox, oy)
        # запасний варіант: ASCII через Hershey
        if not img_bgr.flags.writeable:
            img_bgr = img_bgr.copy()
        for x, y, text, size, color, anchor, bold in self.cmds:
            t = text.encode("ascii", "replace").decode("ascii")
            sc = size * scale / 30.0
            x, y = int(x * scale) + ox, int(y * scale) + oy
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, 2 if bold else 1)
            px = x - (tw if anchor[0] == "r" else tw // 2 if anchor[0] == "m" else 0)
            cv2.putText(img_bgr, t, (px, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, sc, bgr(color),
                        2 if bold else 1, cv2.LINE_AA)
        return img_bgr


# ============================================================================
# Примітиви
# ============================================================================
def rrect(img: np.ndarray, x: int, y: int, w: int, h: int, r: int, color: RGB) -> None:
    c = bgr(color)
    r = max(0, min(r, w // 2, h // 2))
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), c, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), c, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(img, (cx, cy), r, c, -1, cv2.LINE_AA)


def panel(img: np.ndarray, x: int, y: int, w: int, h: int, r: int = 12) -> None:
    r = max(r, PANEL_R)
    rrect(img, x, y, w, h, r, BORDER)
    rrect(img, x + 1, y + 1, w - 2, h - 2, max(0, r - 1), PANEL)


def heart(img: np.ndarray, cx: int, cy: int, size: float, color: RGB, outline: Optional[RGB] = None) -> None:
    """Сердечко (параметрична крива), size це приблизна напівширина в пікселях."""
    t = np.linspace(0.0, 2.0 * math.pi, 48)
    x = 16.0 * np.sin(t) ** 3
    y = -(13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t))
    k = size / 17.0
    pts = np.stack([cx + x * k, cy + y * k - size * 0.12], axis=1).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(img, [pts], bgr(color), cv2.LINE_AA)
    if outline is not None:
        cv2.polylines(img, [pts], True, bgr(outline), 1, cv2.LINE_AA)


def blend_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: RGB, alpha: float) -> None:
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    over = np.empty_like(roi)
    over[:] = bgr(color)
    cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, roi)


def hgrad_rect(img: np.ndarray, x: int, y: int, w: int, h: int, r: int, c0: RGB, c1: RGB) -> None:
    """Заокруглений прямокутник з горизонтальним градієнтом від c0 до c1 (для шкал і смуг)."""
    if w <= 0 or h <= 0:
        return
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    k = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)[None, :, None]
    a = np.array(bgr(c0), np.float32)[None, None, :]
    b = np.array(bgr(c1), np.float32)[None, None, :]
    strip = (a + (b - a) * k).astype(np.uint8)
    strip = np.repeat(strip, y1 - y0, axis=0)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    rrect(mask, x0 - x0, y0 - y0, x1 - x0, y1 - y0, r, (255, 255, 255))
    roi = img[y0:y1, x0:x1]
    roi[mask > 0] = strip[mask > 0]


def glow(img: np.ndarray, cx: int, cy: int, radius: int, color: RGB, strength: float = 0.45) -> None:
    """М'яке кольорове світіння навколо точки (розмитий диск, змішаний з тлом)."""
    if radius <= 2 or strength <= 0:
        return
    pad = radius * 2
    x0, y0 = max(0, cx - pad), max(0, cy - pad)
    x1, y1 = min(img.shape[1], cx + pad), min(img.shape[0], cy + pad)
    if x1 <= x0 or y1 <= y0:
        return
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    cv2.circle(layer, (cx - x0, cy - y0), radius, bgr(color), -1, cv2.LINE_AA)
    k = max(3, (radius // 2) | 1)
    layer = cv2.GaussianBlur(layer, (k * 2 + 1, k * 2 + 1), 0)
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(layer, strength, roi, 1.0, 0, roi)


def area_under(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, y_base: int, color: RGB, alpha: float) -> None:
    """Напівпрозора заливка під кривою (xs, ys) до рівня y_base."""
    if len(xs) < 2:
        return
    poly = np.concatenate([np.stack([xs, ys], axis=1), [[xs[-1], y_base], [xs[0], y_base]]]).astype(np.int32)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(min(ys.min(), y_base)), int(max(ys.max(), y_base)) + 1
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    layer = roi.copy()
    cv2.fillPoly(layer, [poly - np.array([x0, y0])], bgr(color), cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0, roi)


def dashed_polyline(img: np.ndarray, pts: np.ndarray, color: RGB, thickness: int = 2,
                    dash: float = 9.0, gap: float = 6.0) -> None:
    """Пунктирна крива: штрихи відміряємо вздовж самої кривої, тоді на крутих схилах вони не злипаються."""
    p = np.asarray(pts, np.float32).reshape(-1, 2)
    if len(p) < 2:
        return
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))])
    on = (s % (dash + gap)) < dash
    runs, start = [], None
    for i, flag in enumerate(on):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append(p[start:i + 1])
            start = None
    if start is not None:
        runs.append(p[start:])
    runs = [r.astype(np.int32).reshape(-1, 1, 2) for r in runs if len(r) > 1]
    if runs:
        cv2.polylines(img, runs, False, bgr(color), thickness, cv2.LINE_AA)


def fmt_hms(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def describe_event(lang: str, ev: Event) -> Optional[Tuple[str, int]]:
    k, d = ev.kind, ev.data
    uk = lang == "uk"
    if k == "yawn":
        return ("Позіхання" if uk else "Yawn", 1)
    if k == "nod":
        return ("Кивок головою" if uk else "Head nod", 2)
    if k == "long_blink":
        return ((f"Повільне кліпання {d.get('dur', 0):.1f} с" if uk else f"Slow blink {d.get('dur', 0):.1f} s"), 1)
    if k == "microsleep":
        return ("Мікросон ≥ %.1f с" % d.get("dur", 1.0) if uk else "Microsleep ≥ %.1f s" % d.get("dur", 1.0), 3)
    if k == "sleep":
        return ("Тривале закриття очей" if uk else "Prolonged eye closure", 3)
    if k == "look_away":
        return ("Погляд убік" if uk else "Looking away", 1)
    if k == "head_down":
        return ("Голова опущена" if uk else "Head down", 1)
    if k in ("face_lost", "face_lost_alarm"):
        return ("Водія не видно" if uk else "Driver not visible", 2)
    if k == "stage":
        names = tr(lang, "stage_names").split("|")
        to = int(d.get("to", 0))
        return ((f"Стадія: {names[to]}" if uk else f"Stage: {names[to]}"), min(3, to))
    if k == "calibrated":
        return (tr(lang, "calib_ok"), 0)
    if k == "calib_failed":
        r = tr(lang, "calib_" + str(d.get("reason", "")).replace("calib_", "")) if d.get("reason") else ""
        return (tr(lang, "calib_failed", r=r), 1)
    return None


# ============================================================================
# HUD
# ============================================================================
class Hud:
    OPEN_SPAN_S = 20.0      # вікно графіка відкритості повік, с

    def __init__(self, cfg: Config, lang: Optional[str] = None) -> None:
        self.cfg = cfg
        self.theme = apply_theme(getattr(cfg.ui, "theme", "dark"))
        self.fonts = FontBook(cfg.ui.font_path)
        self.lang = lang or cfg.ui.lang
        if not self.fonts.ok and self.lang == "uk":
            self.lang = "en"   # без кириличного шрифту інтерфейс англійською
        self.text = TextLayer(self.fonts)
        self._base: Dict[str, np.ndarray] = {}
        self._base_text: Dict[str, List[TextCmd]] = {}
        self._masks: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.openness: Deque[Tuple[float, float]] = deque(maxlen=2400)
        self.scores: Deque[Tuple[float, float, int]] = deque(maxlen=900)
        self._last_score_t = -1e9
        self.log: Deque[Tuple[str, str, int]] = deque(maxlen=4)
        self.blinks: Deque[BlinkRec] = deque(maxlen=600)   # кліпання для рядів на панелі "Кліпання"
        self._ref_phase: Optional[float] = None             # фаза еталонної синусоїди (див. _ref_phase_update)
        self._ref_t = 0.0
        self.show_mesh = cfg.ui.show_mesh
        # render() працює в окремому потоці, а тема й мова перемикаються з основного, тому потрібен замок
        self._lock = threading.RLock()
        self._vign: Tuple = ()
        self._vign_key: Tuple = ()
        # Панелі (індекс, графіки, лічильники) можна оновлювати рідше за відео: 0 означає щокадру (за замовчуванням),
        # 0.1 означає 10 разів на секунду. Програма бере 0.1: оку різниці не видно, а кадр малюється швидше.
        self.panel_refresh_s = 0.0
        self._panel_img: Optional[np.ndarray] = None
        self._panel_key: Tuple = ()
        self._panel_t = -1e9
        self._panel_geom = (1.0, 0, 0)

    def set_lang(self, lang: str) -> None:
        if lang == "uk" and not self.fonts.ok:
            return
        with self._lock:
            self.lang = lang
            self._panel_img = None

    def set_theme(self, name: str) -> str:
        with self._lock:
            self.theme = apply_theme(name)
            self._panel_img = None
            self._base.clear()
            self._base_text.clear()
            return self.theme

    def toggle_theme(self) -> str:
        return self.set_theme("dark" if self.theme == "rose" else "rose")

    def toggle_lang(self) -> str:
        self.set_lang("en" if self.lang == "uk" else "uk")
        return self.lang

    def _key(self) -> str:
        return f"{self.lang}|{self.theme}"

    # --- статичний фон ---
    def _build_base(self) -> None:
        lang = self.lang
        img = np.empty((H, W, 3), np.uint8)
        img[:] = bgr(BG)
        t = TextLayer(self.fonts)
        # верхня панель
        panel(img, 16, 10, 1248, 50, 12)
        # відео-рамка
        panel(img, 16, 70, 804, 384, 12)
        # графіки: "хвиля" кліпань (відкритість повік), ряди кліпання, індекс втоми
        panel(img, 16, 464, 262, 240, 12)
        panel(img, 288, 464, 320, 240, 12)
        panel(img, 618, 464, 202, 240, 12)
        for (lx, lw, key) in ((28, 240, "graph_open"), (300, 296, "graph_blink"), (630, 182, "graph_score")):
            txt = tr(lang, key)
            t.add(lx, 482, txt, t.fit(txt, 14, lw, True, 11), MUTED, "lm", True)
        # праві панелі
        panel(img, 832, 70, 432, 244, 12)
        panel(img, 832, 324, 432, 160, 12)
        panel(img, 832, 494, 432, 210, 12)
        t.add(850, 90, tr(lang, "fatigue_index"), 15, MUTED, "lm", True)
        t.add(850, 344, tr(lang, "speed"), 15, MUTED, "lm", True)
        t.add(850, 648, tr(lang, "events"), 14, MUTED, "lm", True)
        # логотип
        if HEARTS:
            heart(img, 44, 36, 17, CYAN, mix(CYAN, TEXT, 0.25))
            heart(img, 40, 31, 4, mix(CYAN, (255, 255, 255), 0.7))
            for hx, hy, hs in ((372, 22, 5), (390, 44, 4), (406, 20, 3)):
                heart(img, hx, hy, hs, mix(CYAN, PANEL, 0.55))
            sub = "Твій дбайливий помічник за кермом" if lang == "uk" else "Your caring driving buddy"
        else:
            cv2.ellipse(img, (44, 35), (15, 9), 0, 0, 360, bgr(CYAN), 2, cv2.LINE_AA)
            cv2.circle(img, (44, 35), 5, bgr(CYAN), -1, cv2.LINE_AA)
            sub = tr(lang, "app_sub")
        t.add(70, 28, "DriverGuard", 20, TEXT, "lm", True)
        t.add(70, 46, sub, 12, MUTED, "lm")
        hint = tr(lang, "hint_keys")
        t.add(16, 713, hint, t.fit(hint, 13, 1248, True, 11), mix(MUTED, TEXT, 0.25), "lm", True)
        self._base[self._key()] = img
        self._base_text[self._key()] = list(t.cmds)

    # --- допоміжні ---
    def _stage_color(self, st: EngineState) -> RGB:
        if st.calibrating:
            return BLUE
        return STAGE_COL[int(st.stage)]

    def _stage_label(self, st: EngineState, face: bool) -> str:
        if st.calibrating:
            return f"{tr(self.lang, 'calibrating')} {int(st.calib_progress * 100)}%"
        if not face and st.face_lost_s > 1.0:
            return tr(self.lang, "no_face")
        return tr(self.lang, ["stage_alert", "stage_tired", "stage_drowsy", "stage_critical"][int(st.stage)])

    def _speed_text(self, sp: SpeedReading) -> Tuple[str, str]:
        if sp.kmh is None:
            return tr(self.lang, "no_speed"), tr(self.lang, "speed_unit_kmh")
        if self.cfg.speed.unit == "mph":
            return f"{sp.kmh * 0.621371:.0f}", tr(self.lang, "speed_unit_mph")
        return f"{sp.kmh:.0f}", tr(self.lang, "speed_unit_kmh")

    def _source_name(self, name: str) -> str:
        key = "src_" + name.lower()
        txt = tr(self.lang, key)
        return name.upper() if txt == key else txt

    def _quality_text(self, label: str) -> str:
        """Підпис якості кадру (OK / IR,LOW-LIGHT…) мовою інтерфейсу."""
        out = []
        for flag in label.split(","):
            key = "q_" + flag.strip().lower().replace("-", "_")
            txt = tr(self.lang, key)
            out.append(flag if txt == key else txt)
        return ", ".join(out)

    # --- накопичення історії ---
    def push(self, st: EngineState) -> None:
        self.openness.append((st.t, st.openness if st.face else float("nan")))
        if st.t - self._last_score_t >= 1.0:
            self._last_score_t = st.t
            self.scores.append((st.t, st.score, int(st.stage)))
        if st.calibrating:
            self.blinks.clear()
            self._ref_phase = None
        for ev in st.events:
            if ev.kind in ("blink", "long_blink"):
                dur = float(ev.data.get("dur", 0.0))
                self.blinks.append(BlinkRec(float(ev.data.get("t_start", ev.t - dur)), dur,
                                            float(ev.data.get("min_open", 0.0))))
            d = describe_event(self.lang, ev)
            if d is not None:
                self.log.appendleft((time.strftime("%H:%M:%S"), d[0], d[1]))

    # --- відео-панель ---
    def _video_mask(self, w: int, h: int, r: int) -> np.ndarray:
        key = (w, h, r)
        m = self._masks.get(key)
        if m is None:
            arr = np.zeros((h, w), np.uint8)
            rrect(arr, 0, 0, w - 1, h - 1, r, (255, 255, 255))
            m = arr > 0
            if len(self._masks) > 8:
                self._masks.clear()
            self._masks[key] = m
        return m

    def _draw_video(self, out: np.ndarray, frame: Optional[np.ndarray], obs: Optional[Observation],
                    st: EngineState, s: float = 1.0, ox0: int = 0, oy0: int = 0) -> None:
        """Відео малюємо одразу в розмірі вікна (s це масштаб відносно 1280x720, ox0 і oy0 це поля).
        Тому картинка з камери 720p чи 4K лишається чіткою і не розтягується з 800x450.
        """
        def S(v: float) -> int:
            return int(round(v * s))

        px, py, pw, ph = 18, 72, 800, 380
        X0, Y0, X1, Y1 = ox0 + S(px), oy0 + S(py), ox0 + S(px + pw), oy0 + S(py + ph)
        if frame is None:
            self.text.add(px + pw // 2, py + ph // 2, tr(self.lang, "cam_wait"), 22, MUTED, "mm", True)
            return
        fh, fw = frame.shape[:2]
        sc = min((X1 - X0) / fw, (Y1 - Y0) / fh)
        nw, nh = max(1, int(fw * sc)), max(1, int(fh * sc))
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
        ox, oy = X0 + ((X1 - X0) - nw) // 2, Y0 + ((Y1 - Y0) - nh) // 2
        rr = S(PANEL_R - 2)
        corners = []
        if PANEL_R > 14 and rr > 0:
            for cx0, cy0 in ((X0, Y0), (X1 - rr, Y0), (X0, Y1 - rr), (X1 - rr, Y1 - rr)):
                corners.append((cx0, cy0, out[cy0:cy0 + rr, cx0:cx0 + rr].copy()))
        out[oy:oy + nh, ox:ox + nw] = small
        ox_l, oy_l, nw_l, nh_l = (ox - ox0) / s, (oy - oy0) / s, nw / s, nh / s     # у логічних координатах (1280x720)
        # --- накладення: контури очей/рота, рамка обличчя ---
        if obs is not None and obs.face and obs.pts is not None and self.show_mesh:
            s2 = nw / max(1, obs.frame_wh[0])
            pts = obs.pts[:, :2] * s2 + np.array([ox, oy], dtype=np.float32)
            o_state = st.openness
            ecol = GREEN if o_state >= self.cfg.thresholds.blink_enter else (YELLOW if o_state >= 0.2 else RED)
            if st.eyes_closed and st.closure_s > self.cfg.thresholds.long_blink_s:
                ecol = RED
            for idx in (geo.R_EYE_CONTOUR, geo.L_EYE_CONTOUR):
                poly = pts[idx].astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [poly], True, bgr(ecol), max(2, S(2)), cv2.LINE_AA)
            mcol = ORANGE if st.yawning_now else mix(TEXT, BG, 0.4)
            cv2.polylines(out, [pts[geo.LIPS_INNER].astype(np.int32).reshape(-1, 1, 2)], True, bgr(mcol),
                          max(2, S(2)) if st.yawning_now else max(1, S(1)), cv2.LINE_AA)
            oval = pts[geo.FACE_OVAL].astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [oval], True, bgr(mix(self._stage_color(st), BG, 0.35)), max(1, S(1)), cv2.LINE_AA)
            # кутові маркери
            x0, y0 = pts[geo.FACE_OVAL].min(axis=0).astype(int)
            x1, y1 = pts[geo.FACE_OVAL].max(axis=0).astype(int)
            m = S(14)
            col = bgr(self._stage_color(st))
            for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
                cv2.line(out, (cx, cy), (cx + dx * m, cy), col, max(3, S(3)), cv2.LINE_AA)
                cv2.line(out, (cx, cy), (cx, cy + dy * m), col, max(3, S(3)), cv2.LINE_AA)
        # --- чипи з вимірами ---
        # на сильному повороті голови точки повік неточні, тому значення не показуємо, щоб не вводити в оману
        lids = "—" if st.eyes_turned else f"{st.openness * 100:.0f}%"
        ear_s = "—" if st.eyes_turned else f"{st.ear:.2f}"
        chips = [f"{tr(self.lang, 'chip_ear')} {ear_s}", f"{tr(self.lang, 'chip_open')} {lids}",
                 f"{tr(self.lang, 'chip_mar')} {st.mar:.2f}",
                 f"{tr(self.lang, 'head')} {st.pitch_d:+.0f}°/{st.yaw_d:+.0f}°"]
        cx = ox_l + 10
        cy = oy_l + nh_l - 18
        blend_rect(out, ox, oy + nh - S(36), ox + nw, oy + nh, CHIP_BG, 0.62)
        for c in chips:
            self.text.add(cx, cy, c, 15, CHIP_TEXT, "lm", True)
            cx += int(self.text.width(c, 15, True)) + 26
        if obs is not None and obs.roi:
            tag = tr(self.lang, "roi_tag")
            if cx + self.text.width(tag, 13, True) + 20 < ox_l + nw_l:
                self.text.add(ox_l + nw_l - 10, cy, tag, 13, CHIP_TEXT, "rm", True)
        # --- попередження про якість ---
        warn, wcol, wtxt = "", ORANGE, (20, 20, 20)
        if st.eyes_occluded:
            warn = tr(self.lang, "occluded")
        elif st.small_face:
            warn = tr(self.lang, "small_face")
        elif st.eyes_turned:              # звичайна дія водія (дзеркало, світлофор), показуємо спокійним синім
            warn, wcol, wtxt = tr(self.lang, "eyes_turned"), BLUE, (255, 255, 255)
        if warn:
            blend_rect(out, ox, oy, ox + nw, oy + S(28), wcol, 0.75)
            self.text.add(ox_l + 10, oy_l + 14, warn, 15, wtxt, "lm", True)
        # --- закруглення кутів відео ---
        if corners:
            mask = self._video_mask(X1 - X0, Y1 - Y0, rr)
            for cx0, cy0, patch in corners:
                mx0, my0 = cx0 - X0, cy0 - Y0
                m = ~mask[my0:my0 + rr, mx0:mx0 + rr]
                reg = out[cy0:cy0 + rr, cx0:cx0 + rr]
                if reg.shape[:2] == m.shape == patch.shape[:2]:
                    reg[m] = patch[m]

    # --- індикатор ---
    def _draw_gauge(self, canvas: np.ndarray, st: EngineState, face: bool) -> None:
        cx, cy, R, th = 1048, 220, 108, 15
        segs = [(0, 25, GREEN), (25, 43, YELLOW), (43, 70, ORANGE), (70, 100, RED)]
        score = 0.0 if st.calibrating else st.score
        for a, b, col in segs:
            a0, a1 = 180 + a * 1.8, 180 + b * 1.8
            cv2.ellipse(canvas, (cx, cy), (R, R), 0, a0, a1, bgr(mix(col, PANEL, 0.78)), th, cv2.LINE_AA)
            if score > a:
                cv2.ellipse(canvas, (cx, cy), (R, R), 0, a0, 180 + min(score, b) * 1.8, bgr(col), th, cv2.LINE_AA)
        ang = math.radians(180 + score * 1.8)
        mx, my = cx + int(R * math.cos(ang)), cy + int(R * math.sin(ang))
        col = self._stage_color(st)
        # світіння навколо стрілки сильніше з рівнем небезпеки, а на "Критично" пульсує
        if not st.calibrating:
            pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 6.0) if int(st.stage) >= 3 else 0.0
            glow(canvas, mx, my, 26 + int(6 * pulse), col, 0.35 + 0.1 * int(st.stage) + 0.25 * pulse)
            if int(st.stage) >= 2:
                glow(canvas, cx, cy - 52, 46, col, 0.10 + 0.12 * pulse)
        if HEARTS:
            heart(canvas, mx, my, 14, col, TEXT)
        else:
            cv2.circle(canvas, (mx, my), 10, bgr(col), -1, cv2.LINE_AA)
            cv2.circle(canvas, (mx, my), 10, bgr(TEXT), 2, cv2.LINE_AA)
        t = self.text
        if st.calibrating:
            t.add(cx, cy - 52, f"{int(st.calib_progress * 100)}%", 42, BLUE, "mm", True)
        else:
            t.add(cx, cy - 52, f"{score:.0f}", 48, TEXT, "mm", True)
            t.add(cx, cy - 20, "/ 100", 14, MUTED, "mm", True)
        t.add(852, cy + 22, "0", 13, MUTED, "lm", True)
        t.add(1244, cy + 22, "100", 13, MUTED, "rm", True)
        label = self._stage_label(st, face)
        t.add(cx, cy + 24, label, 23, ink(col), "mm", True)
        lines = t.wrap(self._advice(st), 15, 404, True, 2)
        y = cy + 47
        for ln in lines:
            t.add(cx, y, ln, 15, TEXT, "mm", True)
            y += 19
        extra = ""
        if st.eta_critical_s is not None and not st.calibrating:
            extra = tr(self.lang, "eta", m=max(1, int(round(st.eta_critical_s / 60.0))))
        elif st.risk_context and not st.calibrating:
            extra = tr(self.lang, st.risk_context)
        if extra:
            t.add(cx, 304, extra, t.fit(extra, 14, 404, True), WARN, "mm", True)

    def _advice(self, st: EngineState) -> str:
        key = st.advice or "advice_ok"
        return tr(self.lang, key, h=int(self.cfg.fusion.break_after_min // 60))

    # --- швидкість ---
    def _draw_speed(self, canvas: np.ndarray, st: EngineState, sp: SpeedReading) -> None:
        t = self.text
        val, unit = self._speed_text(sp)
        over = self.cfg.speed.limit_kmh > 0 and sp.kmh is not None and sp.kmh > self.cfg.speed.limit_kmh
        col = RED if over else (ink(BLUE) if sp.kmh is not None and sp.kmh > 0 else TEXT)
        vs = 62 if sp.kmh is not None else 44
        t.add(850, 414, val, vs, col if sp.kmh is not None else MUTED, "lm", True)
        vw = int(t.width(val, vs, True))
        t.add(850 + vw + 10, 430, unit, 18, MUTED, "lm", True)
        none_src = sp.source in ("", "none")
        src = "—" if none_src else self._source_name(sp.source)
        ok_col = ink(GREEN) if sp.ok else WARN
        t.add(1246, 344, src + ("" if (sp.ok or none_src) else " ⚠"), 14, MUTED if none_src else ok_col, "rm", True)
        x = 1056
        if sp.ok and sp.kmh is not None:
            conv = 0.621371 if self.cfg.speed.unit == "mph" else 1.0
            km = tr(self.lang, "unit_mi" if conv != 1.0 else "unit_km")
            rows = ((386, f"{tr(self.lang, 'accel')}: {sp.accel / 3.6:+.1f} {tr(self.lang, 'unit_accel')}"),
                    (408, f"{tr(self.lang, 'trip')}: {sp.trip_km * conv:.2f} {km}"),
                    (430, f"{tr(self.lang, 'avg')}: {sp.avg_kmh * conv:.0f} {unit}"))
            fs = min(t.fit(line, 14, 1246 - x, True) for _, line in rows)    # однаковий розмір для всіх рядків
            for yy, line in rows:
                t.add(x, yy, line, fs, TEXT, "lm", True)
        # шкала
        bx, by, bw, bh = 850, 448, 396, 8
        rrect(canvas, bx, by, bw, bh, 4, mix(BORDER, PANEL, 0.2))
        vmax = 200.0
        if sp.kmh is not None:
            fill = int(bw * min(1.0, sp.kmh / vmax))
            if fill > 6:
                hgrad_rect(canvas, bx, by, fill, bh, 4, mix(BLUE, CYAN, 0.6) if not over else ORANGE, RED if over else BLUE)
                glow(canvas, bx + fill, by + bh // 2, 10, RED if over else BLUE, 0.5)
        if self.cfg.speed.limit_kmh > 0:
            lx = bx + int(bw * min(1.0, self.cfg.speed.limit_kmh / vmax))
            cv2.line(canvas, (lx, by - 4), (lx, by + bh + 4), bgr(YELLOW), 2, cv2.LINE_AA)
        for v in (0, 50, 100, 150, 200):
            t.add(bx + int(bw * v / vmax), by + 20, str(v), 12, MUTED, "mm", True)
        if sp.kmh is None and not sp.source.lower().startswith("manual"):
            yy = 384
            hint = tr(self.lang, "speed_hint").split("|")[:4]
            fs = min(t.fit(ln, 14, 1246 - 1056, True) for ln in hint)
            for i, ln in enumerate(hint):
                last = i == len(hint) - 1 and len(hint) > 1
                t.add(1056, yy, ln, fs, TEXT if last else MUTED, "lm", True)
                yy += 20
        if st.eyes_closed and st.closure_dist_m >= 1.0:
            blend_rect(canvas, 850, 354, 1046, 376, RED, 0.92)
            t.add(948, 365, tr(self.lang, "blind_m", m=int(st.closure_dist_m)), 14, (255, 255, 255), "mm", True)

    # --- метрики ---
    def _draw_metrics(self, canvas: np.ndarray, st: EngineState) -> None:
        t = self.text
        th = self.cfg.thresholds
        tiles = [
            (tr(self.lang, "perclos"), f"{st.perclos * 100:.0f}%" if st.perclos_ready else "…",
             min(1.0, st.perclos / 0.25), RED if st.perclos >= th.perclos_drowsy else (YELLOW if st.perclos >= 0.08 else GREEN)),
            (tr(self.lang, "blink_rate"), f"{st.blink_rate:.0f}" if st.blink_rate > 0 else "…",
             min(1.0, st.blink_rate / 40.0), BLUE),
            (tr(self.lang, "blink_dur"), f"{st.blink_dur * 1000:.0f}" if st.blink_dur > 0 else "…",
             min(1.0, st.blink_dur / 0.6), RED if st.blink_dur > 0.35 else (YELLOW if st.blink_dur > 0.25 else GREEN)),
            (tr(self.lang, "yawns"), str(st.yawns), min(1.0, st.yawns / 4.0), YELLOW if st.yawns else GREEN),
            (tr(self.lang, "nods"), str(st.nods), min(1.0, st.nods / 4.0), ORANGE if st.nods else GREEN),
            (tr(self.lang, "micro"), str(st.microsleeps), min(1.0, st.microsleeps / 3.0), RED if st.microsleeps else GREEN),
        ]
        x0, y0, tw, thh, gap = 846, 502, 132, 62, 6
        for i, (label, value, frac, col) in enumerate(tiles):
            cx = x0 + (i % 3) * (tw + gap)
            cy = y0 + (i // 3) * (thh + gap)
            rrect(canvas, cx, cy, tw, thh, 8, mix(PANEL, BG, 0.5))
            rrect(canvas, cx, cy + 8, 4, thh - 16, 2, col)                       # кольоровий акцент зліва
            t.add(cx + 12, cy + 13, label, t.fit(label, 14, tw - 19, True, 11), MUTED, "lm", True)
            t.add(cx + 12, cy + 36, value, 26, TEXT if col == GREEN or value in ("…", "0") else ink(col), "lm", True)
            rrect(canvas, cx + 12, cy + thh - 9, tw - 22, 4, 2, BORDER)
            fw = int((tw - 22) * max(0.0, min(1.0, frac)))
            if fw > 3:
                hgrad_rect(canvas, cx + 12, cy + thh - 9, fw, 4, 2, mix(col, PANEL, 0.35), col)
        # події
        y = 668
        for (ts, msg, sev) in list(self.log)[:2]:
            col = [MUTED, YELLOW, ORANGE, RED][max(0, min(3, sev))]
            cv2.circle(canvas, (856, y), 4, bgr(col), -1, cv2.LINE_AA)
            t.add(868, y, ts, 14, MUTED, "lm", True)
            t.add(958, y, msg, t.fit(msg, 14, 1246 - 958, True), TEXT, "lm", True)
            y += 20

    # --- графіки ---
    def _draw_graphs(self, canvas: np.ndarray, st: EngineState) -> None:
        t = self.text
        # ---- "хвиля" кліпань: кліпання водія на тлі двох еталонів, норми (зелена синусоїда) і сухого повітря
        # чи пилу (синя пунктирна: частота в DRY_RATE_FACTOR раза більша, кліпання такі ж короткі) ----
        gx, gy, gw, gh = 26, 526, 242, 168
        rrect(canvas, gx, gy, gw, gh, 6, mix(PANEL, BG, 0.5))
        for frac in (0.0, 0.5, 1.0):
            yy = gy + gh - int(frac * (gh - 8)) - 4
            cv2.line(canvas, (gx, yy), (gx + gw, yy), bgr(mix(BORDER, PANEL, 0.4)), 1)
        span = self.OPEN_SPAN_S
        r0 = st.norm_rate if st.norm_rate > 1.0 else 17.0
        dry_now = st.blink_pattern == DRY and st.calibrated and not st.calibrating
        if len(self.openness) > 2:
            now = self.openness[-1][0]
            d0 = st.norm_dur if st.norm_dur > 0.0 else 0.14
            grid = now - span * (1.0 - np.arange(gw + 1) / float(gw))

            def Y(v: np.ndarray) -> np.ndarray:
                return gy + gh - (np.clip(v, 0.0, 1.0) * (gh - 8)).astype(int) - 4

            xs = gx + np.arange(gw + 1)
            # справжня відкритість повік тонкою блідою лінією на фоні, щоб було видно сирий сигнал
            pts = []
            runs: List[List[Tuple[int, int]]] = []
            for (tt, o) in self.openness:
                age = now - tt
                if age > span:
                    continue
                if o != o:  # NaN
                    if pts:
                        runs.append(pts)
                        pts = []
                    continue
                pts.append((gx + int(gw * (1.0 - age / span)), int(Y(np.array([o]))[0])))
            if pts:
                runs.append(pts)
            for run in runs:
                if len(run) > 1:
                    cv2.polylines(canvas, [np.array(run, np.int32).reshape(-1, 1, 2)], False,
                                  bgr(mix(CYAN, PANEL, 0.62)), 1, cv2.LINE_AA)
            # кліпання за вікно і поточне закриття очей (його видно одразу, ще до того, як очі відкриються)
            recs = [r for r in self.blinks if r.t1 >= now - span - 1.0]
            if st.eyes_closed and st.closure_s > 0.0:
                recs.append(BlinkRec(now - st.closure_s, st.closure_s, 0.0))
            # еталон: синусоїда нормальних кліпань з частотою особистої норми. Фаза плавно підтягується до справжніх
            # кліпань, тож провали еталона стоять поруч, і видно, частіше чи рідше водій кліпає.
            phase = self._ref_phase_update(recs, now, r0)
            # другий еталон, сухе повітря чи пил: та сама фаза (провали збігаються на останньому кліпанні), але
            # частота в 1,5 раза вища. Поки патерн не "сухість", лінія тонка й бліда, щоб не заважати читати графік.
            dry = np.stack([xs, Y(dry_reference_wave(grid, r0, phase_t=phase))], axis=1)
            dashed_polyline(canvas, dry, BLUE if dry_now else mix(BLUE, PANEL, 0.35), 3 if dry_now else 2)
            ref = np.stack([xs, Y(reference_wave(grid, r0, phase_t=phase))], axis=1).astype(np.int32)
            cv2.polylines(canvas, [ref.reshape(-1, 1, 2)], False, bgr(GREEN), 2 if dry_now else 3, cv2.LINE_AA)
            # хвиля водія: гладка крива з його кліпань
            ym = Y(wave_from_blinks(recs, grid, d0))
            area_under(canvas, xs, ym, gy + 4, CYAN, 0.14)          # заливка від кривої вгору означає "закриті очі"
            mine = np.stack([xs, ym], axis=1).astype(np.int32)
            cv2.polylines(canvas, [mine.reshape(-1, 1, 2)], False, bgr(CYAN), 3, cv2.LINE_AA)
            for r in recs:                                    # позначки моментів кліпань
                xm = gx + int(gw * (1.0 - (now - (r.t0 + 0.5 * r.dur)) / span))
                if gx <= xm <= gx + gw:
                    cv2.circle(canvas, (xm, gy + gh - 4), 3, bgr(CYAN), -1, cv2.LINE_AA)
        # легенда: хто як кліпає і скільки разів за хвилину
        per = "/" + tr(self.lang, "min")
        you = tr(self.lang, "leg_you") + (f" {st.blink_rate:.0f}{per}" if st.blink_rate > 0 else "")
        norm = f"{tr(self.lang, 'leg_norm')} {r0:.0f}{per}"
        dry_lbl = f"{tr(self.lang, 'leg_dry')} ≈{dry_rate(r0):.0f}{per}"
        ly = gy - 25
        fs = 12                                                  # обидва підписи рядка одним розміром
        while fs > 10 and t.width(you, fs, True) + t.width(norm, fs, True) > gw - 31 - 14 - 23 - 2:
            fs -= 1
        cv2.line(canvas, (gx + 8, ly), (gx + 26, ly), bgr(CYAN), 3, cv2.LINE_AA)
        t.add(gx + 31, ly, you, fs, TEXT, "lm", True)
        wx = gx + 31 + int(t.width(you, fs, True)) + 14
        cv2.line(canvas, (wx, ly), (wx + 18, ly), bgr(GREEN), 3, cv2.LINE_AA)
        t.add(wx + 23, ly, norm, fs, TEXT, "lm", True)
        ly2 = gy - 10
        for sx in (gx + 8, gx + 16, gx + 24):                 # значок пунктиру: три короткі штрихи
            cv2.line(canvas, (sx, ly2), (sx + 2, ly2), bgr(BLUE), 3, cv2.LINE_AA)
        t.add(gx + 31, ly2, dry_lbl, t.fit(dry_lbl, 12, gw - 31, True, 10), TEXT if dry_now else MUTED, "lm", True)
        # ---- індекс втоми, 5 хв ----
        hx, hy, hw, hh = 628, 494, 182, 200
        rrect(canvas, hx, hy, hw, hh, 6, mix(PANEL, BG, 0.5))
        bands = [(0, 25, GREEN), (25, 43, YELLOW), (43, 70, ORANGE), (70, 100, RED)]
        for a, b, col in bands:
            y0 = hy + hh - int(b / 100.0 * (hh - 8)) - 4
            y1 = hy + hh - int(a / 100.0 * (hh - 8)) - 4
            blend_rect(canvas, hx, y0, hx + hw, y1, col, 0.07)
        if len(self.scores) > 1:
            now = self.scores[-1][0]
            span = 300.0
            pts2 = []
            for (tt, sc, stg) in self.scores:
                age = now - tt
                if age > span:
                    continue
                pts2.append((hx + int(hw * (1.0 - age / span)), hy + hh - int(sc / 100.0 * (hh - 8)) - 4, stg))
            for (x0_, y0_, s0), (x1_, y1_, s1) in zip(pts2[:-1], pts2[1:]):
                cv2.line(canvas, (x0_, y0_), (x1_, y1_), bgr(STAGE_COL[max(s0, s1)]), 2, cv2.LINE_AA)
        for v in (25, 43, 70):
            t.add(hx + hw - 4, hy + hh - int(v / 100.0 * (hh - 8)) - 4 - 9, str(v), 13, MUTED, "rm", True)
        self._draw_blink_series(canvas, st)

    def _vignette(self, vw: int, vh: int, col: RGB) -> Tuple[np.ndarray, np.ndarray]:
        """(кольоровий шар, маска 0..255) для віньєтки тривоги; рахується один раз на розмір і колір."""
        key = (vw, vh, col)
        if self._vign_key != key:
            yy, xx = np.mgrid[0:vh, 0:vw].astype(np.float32)
            dx = np.minimum(xx, vw - 1 - xx) / max(1.0, vw * 0.22)
            dy = np.minimum(yy, vh - 1 - yy) / max(1.0, vh * 0.30)
            edge = 1.0 - np.clip(np.minimum(dx, dy), 0.0, 1.0)
            mask = (edge ** 2 * 255.0).astype(np.uint8)
            layer = np.empty((vh, vw, 3), np.uint8)
            layer[:] = bgr(col)
            self._vign, self._vign_key = (layer, mask), key
        return self._vign

    def _ref_phase_update(self, recs: List[BlinkRec], now: float, r0: float) -> float:
        """Фаза еталонної синусоїди: м'яко (≤ 0,6 с фази за секунду) зсувається до останнього кліпання."""
        period = 60.0 / max(1.0, r0)
        target = (recs[-1].t0 + 0.5 * recs[-1].dur) if recs else self._ref_phase
        if self._ref_phase is None or target is None:
            self._ref_phase, self._ref_t = (target if target is not None else now), now
            return float(self._ref_phase)
        dt = max(0.0, min(1.0, now - self._ref_t))
        self._ref_t = now
        delta = ((target - self._ref_phase + 0.5 * period) % period) - 0.5 * period
        self._ref_phase += float(np.clip(delta, -0.6 * dt, 0.6 * dt))
        return float(self._ref_phase)

    # --- ряди кліпання ---
    def _series_chart(self, canvas: np.ndarray, x: int, y: int, w: int, h: int, ts: np.ndarray, ys: np.ndarray,
                      now: float, span: float, col: RGB, ymax_min: float = 4.0) -> None:
        """Маленький графік ряду за останні span секунд: точки, лінія і пунктиром тренд (МНК)."""
        t = self.text
        rrect(canvas, x, y, w, h, 5, mix(PANEL, BG, 0.5))
        for frac in (0.5,):
            yy = y + h - int(frac * (h - 6)) - 3
            cv2.line(canvas, (x + 2, yy), (x + w - 2, yy), bgr(mix(BORDER, PANEL, 0.4)), 1)
        if len(ts) == 0:
            return
        m = ts >= now - span
        ts, ys = ts[m], ys[m]
        if len(ts) == 0:
            return
        ymax = max(ymax_min, float(np.max(ys)) * 1.15)

        def XY(tt: float, yy_: float) -> Tuple[int, int]:
            px_ = x + 3 + int((w - 6) * (1.0 - (now - tt) / span))
            py_ = y + h - 3 - int(max(0.0, min(1.0, yy_ / ymax)) * (h - 6))
            return px_, py_

        pts = [XY(float(a), float(b)) for a, b in zip(ts, ys)]
        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, bgr(mix(col, PANEL, 0.35)), 1, cv2.LINE_AA)
        for (px_, py_) in pts:
            cv2.circle(canvas, (px_, py_), 3, bgr(col), -1, cv2.LINE_AA)
        if len(ts) >= 5 and float(ts.max() - ts.min()) >= 60.0:
            a = linear_slope(ts, ys)
            b0 = float(ys.mean()) - a * float(ts.mean())
            p0, p1 = XY(float(ts.min()), a * float(ts.min()) + b0), XY(float(ts.max()), a * float(ts.max()) + b0)
            n = 14
            for i in range(0, n, 2):
                q0 = (p0[0] + (p1[0] - p0[0]) * i // n, p0[1] + (p1[1] - p0[1]) * i // n)
                q1 = (p0[0] + (p1[0] - p0[0]) * (i + 1) // n, p0[1] + (p1[1] - p0[1]) * (i + 1) // n)
                cv2.line(canvas, q0, q1, bgr(ORANGE), 2, cv2.LINE_AA)
        t.add(x + w - 4, y + 9, f"{ymax:.0f}", 12, MUTED, "rm", True)

    def _pattern_style(self, pat: str) -> Tuple[RGB, str, str]:
        col = {NORMAL: GREEN, DRY: BLUE, FATIGUE: ORANGE, RARE: MUTED}.get(pat, MUTED)
        key = pat if pat in (NORMAL, DRY, FATIGUE, RARE) else NONE
        return col, tr(self.lang, "pat_" + key), tr(self.lang, "pat_" + key + "_hint")

    def _draw_blink_series(self, canvas: np.ndarray, st: EngineState) -> None:
        t = self.text
        x, w = 300, 296
        col, name, hint = self._pattern_style(st.blink_pattern if st.calibrated and not st.calibrating else NONE)
        # ярлик патерну
        rrect(canvas, x, 494, w, 24, 12, mix(col, PANEL, 0.80))
        cv2.circle(canvas, (x + 14, 506), 6, bgr(col), -1, cv2.LINE_AA)
        t.add(x + 28, 506, name, 15, ink(col), "lm", True)
        recs = list(self.blinks)
        now = st.t
        span = 300.0
        ts_i, ys_i = BlinkSeries.intervals_of(recs)
        ts_o, ys_o = BlinkSeries.open_of(recs)
        sec = tr(self.lang, "sec")
        # ряд 1: інтервал між кліпаннями
        right = ""
        if st.ibi_s > 0:
            right = f"{st.ibi_s:.1f} {sec}"
            if st.trend_ready:
                right += f"  ({st.ibi_trend:+.1f} {sec}/{tr(self.lang, 'min')})"
        title = tr(self.lang, "ibi_title")
        room = w - int(t.width(right, 13, True)) - 12 if right else w
        t.add(x, 531, title, t.fit(title, 13, room, True, 10), TEXT, "lm", True)
        if right:
            t.add(x + w, 531, right, 13, MUTED, "rm", True)
        self._series_chart(canvas, x, 537, w, 44, ts_i, ys_i, now, span, CYAN, 4.0)
        # ряд 2: тривалість відкритих очей
        right2 = f"{st.open_s:.1f} {sec}" if st.open_s > 0 else ""
        title2 = tr(self.lang, "open_title")
        room2 = w - int(t.width(right2, 13, True)) - 12 if right2 else w
        t.add(x, 595, title2, t.fit(title2, 13, room2, True, 10), TEXT, "lm", True)
        if right2:
            t.add(x + w, 595, right2, 13, MUTED, "rm", True)
        self._series_chart(canvas, x, 601, w, 44, ts_o, ys_o, now, span, BLUE, 4.0)
        # висновок
        for i, ln in enumerate(t.wrap(hint, 13, w, True, 3)):
            t.add(x, 660 + i * 17, ln, 13, TEXT, "lm", True)

    # --- верхня панель ---
    def _draw_top(self, canvas: np.ndarray, st: EngineState, face: bool, info: Dict) -> None:
        t = self.text
        col = self._stage_color(st)
        label = self._stage_label(st, face)
        w = max(240, int(t.width(label, 18, True)) + 54)
        x = 600 - w // 2
        rrect(canvas, x, 17, w, 36, 18, mix(col, PANEL, 0.72))
        rrect(canvas, x + 2, 19, w - 4, 32, 16, mix(col, PANEL, 0.82))
        cv2.circle(canvas, (x + 20, 35), 7, bgr(col), -1, cv2.LINE_AA)
        t.add(x + 38, 35, label, 18, ink(col), "lm", True)
        parts = []
        if info.get("demo"):
            parts.append(tr(self.lang, "demo"))
        if info.get("paused"):
            parts.append(tr(self.lang, "paused"))
        if info.get("muted"):
            parts.append(tr(self.lang, "muted"))
        parts.append(f"{info.get('fps', 0.0):.0f} {tr(self.lang, 'fps')}")
        if info.get("res"):
            parts.append(str(info["res"]))
        if info.get("face_px"):
            parts.append(f"{tr(self.lang, 'face_px')} {int(info['face_px'])} px")
        src = str(info.get("source") or "")
        q = info.get("quality")
        qtxt = f"{tr(self.lang, 'quality')}: {self._quality_text(str(q))}" if q else ""
        tail = [fmt_hms(st.drive_s), time.strftime("%H:%M:%S")]
        avail = 1248 - (x + w + 24)
        # якщо рядок не вміщується, спершу прибираємо якість, потім назву джерела
        for variant in ([src, qtxt], [src], []):
            line = "  ·  ".join(parts + [v for v in variant if v] + tail)
            if t.width(line, 14, True) <= avail:
                break
        t.add(1248, 35, line, 14, MUTED, "rm", True)

    # --- накладення тривог ---
    def _draw_alert_overlay(self, out: np.ndarray, st: EngineState, s: float = 1.0, ox0: int = 0, oy0: int = 0) -> None:
        def S(v: float) -> int:
            return int(round(v * s))

        def PX(v: float) -> int:
            return ox0 + S(v)

        def PY(v: float) -> int:
            return oy0 + S(v)

        lvl = st.alert_level
        if st.calibrating:
            blend_rect(out, PX(18), PY(72), PX(818), PY(452), BG, 0.45)
            cx, cy = 418, 252
            cv2.circle(out, (PX(cx), PY(cy)), S(74), bgr(BORDER), max(2, S(8)), cv2.LINE_AA)
            cv2.ellipse(out, (PX(cx), PY(cy)), (S(74), S(74)), -90, 0, 360 * st.calib_progress, bgr(BLUE),
                        max(2, S(8)), cv2.LINE_AA)
            # "комета" біжить по кільцю, щоб було видно, що програма працює і не зависла
            a_deg = (time.monotonic() * 160.0) % 360.0
            for k in range(6):
                cv2.ellipse(out, (PX(cx), PY(cy)), (S(74), S(74)), -90, a_deg - 8 * (k + 1), a_deg - 8 * k,
                            bgr(mix(CYAN, BLUE, k / 6.0)), max(2, S(8)), cv2.LINE_AA)
            ex = PX(cx) + int(S(74) * math.cos(math.radians(a_deg - 90)))
            ey = PY(cy) + int(S(74) * math.sin(math.radians(a_deg - 90)))
            glow(out, ex, ey, S(14), CYAN, 0.6)
            self.text.add(cx, cy, f"{int(st.calib_progress * 100)}%", 34, TEXT, "mm", True)
            self.text.add(cx, cy + 104, tr(self.lang, "calibrating"), 24, BLUE, "mm", True)
            self.text.add(cx, cy + 132, tr(self.lang, "advice_calib"), 17, TEXT, "mm", True)
            return
        if lvl < 2:
            return
        pulse = 0.5 + 0.5 * math.sin(time.monotonic() * (9.0 if lvl >= 3 else 4.5))
        col = RED if lvl >= 3 else ORANGE
        thick = 3 + int(5 * pulse)
        # віньєтка: краї відео підсвічуються кольором тривоги, центр (обличчя) лишається чистим
        vx0, vy0, vx1, vy1 = PX(18), PY(72), PX(818), PY(452)
        vw, vh = vx1 - vx0, vy1 - vy0
        if vw > 8 and vh > 8:
            # кешована кольорова віньєтка (uint8) змішується цілочисельно лише по смугах країв
            vcol, vmask = self._vignette(vw, vh, col)
            k = 0.28 + 0.22 * pulse
            roi = out[vy0:vy1, vx0:vx1]
            bw, bh = int(vw * 0.22) + 2, int(vh * 0.30) + 2
            for sl in ((slice(0, bh), slice(0, vw)), (slice(vh - bh, vh), slice(0, vw)),
                       (slice(bh, vh - bh), slice(0, bw)), (slice(bh, vh - bh), slice(vw - bw, vw))):
                m = vmask[sl]                                   # 0..255 * k, тобто вага кольору тривоги
                w = (m.astype(np.uint16) * int(k * 256)) >> 8   # uint16, 0..~128
                r = roi[sl].astype(np.uint16)
                c = vcol[sl].astype(np.uint16)
                roi[sl] = ((r * (256 - w[:, :, None]) + c * w[:, :, None]) >> 8).astype(np.uint8)
        cv2.rectangle(out, (PX(18), PY(72)), (PX(818), PY(452)), bgr(col), max(2, S(thick)))
        cv2.rectangle(out, (PX(1), PY(1)), (PX(W - 2), PY(H - 2)), bgr(mix(col, BG, 0.3 + 0.4 * (1 - pulse))),
                      max(2, S(5 if lvl >= 3 else 3)))
        key = {"microsleep": "alert_microsleep", "critical": "alert_critical", "drowsy": "alert_drowsy",
               "tired": "alert_tired", "face_lost": "alert_face_lost", "distraction": "alert_distraction",
               "break": "alert_break", "eyes_closing": "alert_eyes_closing", "head_drop": "alert_head_drop"}.get(st.alert_reason, "alert_critical")
        msg = tr(self.lang, key)
        # банер: градієнт від насиченого кольору до темнішого, з тінню знизу
        dark = mix(col, (40, 0, 20), 0.35)
        band = np.empty((PY(170) - PY(110), PX(818) - PX(18), 3), np.uint8)
        half = band.shape[1] // 2
        hgrad_rect(band, 0, 0, half, band.shape[0], 0, dark, col)
        hgrad_rect(band, half, 0, band.shape[1] - half, band.shape[0], 0, col, dark)
        al = 0.88 + 0.12 * pulse
        roi = out[PY(110):PY(170), PX(18):PX(818)]
        cv2.addWeighted(band, al, roi, 1 - al, 0, roi)
        blend_rect(out, PX(18), PY(170), PX(818), PY(176), (0, 0, 0), 0.18)
        self.text.add(419, 141, msg, 34, mix(dark, (0, 0, 0), 0.5), "mm", True)      # тінь під текстом
        self.text.add(418, 140, msg, 34, (255, 255, 255), "mm", True)

    # --- рендер кадру ---
    def render(self, frame: Optional[np.ndarray], obs: Optional[Observation], st: EngineState,
               sp: SpeedReading, info: Optional[Dict] = None,
               size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """size це справжній розмір області показу (ширина, висота); якщо не задано, береться з config.json."""
        with self._lock:
            return self._render_locked(frame, obs, st, sp, info or {}, size)

    def _render_locked(self, frame: Optional[np.ndarray], obs: Optional[Observation], st: EngineState,
                       sp: SpeedReading, info: Dict, size: Optional[Tuple[int, int]]) -> np.ndarray:
        self.push(st)
        face = bool(obs.face) if obs is not None else st.face
        ow, oh = size if size else (self.cfg.ui.window_w, self.cfg.ui.window_h)
        ow, oh = max(320, int(ow)), max(180, int(oh))
        now = time.monotonic()
        pkey = (self._key(), ow, oh)
        if (self._panel_img is None or self.panel_refresh_s <= 0 or pkey != self._panel_key
                or now - self._panel_t >= self.panel_refresh_s):
            self._panel_img = self._render_panels(st, sp, info, face, ow, oh)
            self._panel_key, self._panel_t = pkey, now
        s, ox0, oy0 = self._panel_geom
        out = self._panel_img.copy()
        # відео, контури, чипи й тривогу малюємо щокадру; їхній текст тільки в ділянці відео, так швидше
        self.text.clear()
        self._draw_video(out, frame, obs, st, s, ox0, oy0)
        self._draw_alert_overlay(out, st, s, ox0, oy0)
        return self.text.draw(out, s, ox0, oy0, region=(18, 72, 818, 452))

    def _render_panels(self, st: EngineState, sp: SpeedReading, info: Dict, face: bool,
                       ow: int, oh: int) -> np.ndarray:
        """Усе, крім відео (фон, індекс, швидкість, лічильники, графіки, верхній рядок), одразу в кінцевому розмірі."""
        if self._key() not in self._base:
            self._build_base()
        canvas = self._base[self._key()].copy()
        self.text.clear()
        self.text.cmds.extend(self._base_text[self._key()])
        self._draw_gauge(canvas, st, face)
        self._draw_speed(canvas, st, sp)
        self._draw_metrics(canvas, st)
        self._draw_graphs(canvas, st)
        self._draw_top(canvas, st, face, info)
        s, ox0, oy0 = 1.0, 0, 0
        if (ow, oh) == (W, H):
            out = canvas
        else:
            # Фон розтягуємо, а текст і відео малюємо вже в кінцевому розмірі, тоді вони чіткі.
            s = min(ow / W, oh / H)
            nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
            scaled = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            if (nw, nh) != (ow, oh):
                out = np.empty((oh, ow, 3), np.uint8)
                out[:] = bgr(BG)
                ox0, oy0 = (ow - nw) // 2, (oh - nh) // 2
                out[oy0:oy0 + nh, ox0:ox0 + nw] = scaled
            else:
                out = scaled
        self._panel_geom = (s, ox0, oy0)
        out = self.text.draw(out, s, ox0, oy0)
        self.text.clear()
        return out

    # --- компактний режим (стрім і запис) ---
    def render_compact(self, frame: np.ndarray, st: EngineState, sp: SpeedReading) -> np.ndarray:
        """Легке накладення на кадр камери (для безекранного режиму та запису відео)."""
        out = frame.copy()
        h, w = out.shape[:2]
        col = self._stage_color(st)
        blend_rect(out, 0, 0, w, 34, BG, 0.65)
        cv2.circle(out, (18, 17), 8, bgr(col), -1, cv2.LINE_AA)
        label = self._stage_label(st, st.face)
        txt = TextLayer(self.fonts)
        txt.add(34, 17, label, 15, col, "lm", True)
        val, unit = self._speed_text(sp)
        txt.add(w - 10, 17, f"{val} {unit}   {st.score:.0f}/100", 15, TEXT, "rm", True)
        if st.alert_level >= 2:
            c = RED if st.alert_level >= 3 else ORANGE
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), bgr(c), 6)
        return txt.draw(out)
