"""Геометрія обличчя: EAR, MAR і поза голови (solvePnP).

Номери точок відповідають сітці MediaPipe Face Landmarker з 478 точок. Відстані рахуємо в 3D у пікселях
(x*W, y*H, z*W), тоді поворот голови менше псує EAR, а пропорції кадру не спотворюють результат.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Індекси орієнтирів
# ----------------------------------------------------------------------------
# праве око людини (на зображенні воно ліворуч): кути і три вертикальні пари точок
R_EYE_H = (33, 133)
R_EYE_V = ((160, 144), (159, 145), (158, 153))
# ліве око людини (на зображенні праворуч)
L_EYE_H = (362, 263)
L_EYE_V = ((385, 380), (386, 374), (387, 373))
# рот, внутрішній контур губ
MOUTH_H = (78, 308)
MOUTH_V = ((81, 178), (13, 14), (311, 402))

# контури очей, губ і овалу обличчя, їх малює інтерфейс
R_EYE_CONTOUR = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
L_EYE_CONTOUR = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# 6 точок для пози голови: ніс, підборіддя, зовнішні кути очей, кути рота
POSE_IDX = (1, 152, 33, 263, 61, 291)
# Ті самі 6 точок на усередненій 3D-моделі голови, у мм. Осі як у камери OpenCV: x вправо, y вниз,
# z від камери. Коли обличчя дивиться прямо в камеру, поворот нульовий.
POSE_MODEL = np.array(
    [
        (0.0, 0.0, 0.0),      # кінчик носа
        (0.0, 68.0, 40.0),    # підборіддя
        (-45.0, -38.0, 38.0),  # зовнішній кут правого ока (ліворуч на зображенні)
        (45.0, -38.0, 38.0),   # зовнішній кут лівого ока
        (-27.0, 31.0, 30.0),   # лівий (на зображенні) кут рота
        (27.0, 31.0, 30.0),    # правий (на зображенні) кут рота
    ],
    dtype=np.float64,
)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def aspect_ratio(pts: np.ndarray, h_idx: Tuple[int, int], v_pairs: Sequence[Tuple[int, int]]) -> float:
    """Відношення висоти до ширини для ока (EAR) або рота (MAR).

    Висота це середнє з трьох вертикальних відстаней між повіками, ширина це відстань між кутами.
    У Soukupová і Čech (2016) EAR = (|p2-p6| + |p3-p5|) / (2|p1-p4|), тут те саме, тільки пар три.
    """
    h = _dist(pts[h_idx[0]], pts[h_idx[1]])
    if h < 1e-6:
        return 0.0
    v = sum(_dist(pts[a], pts[b]) for a, b in v_pairs) / float(len(v_pairs))
    return v / h


def eye_aspect_ratios(pts: np.ndarray) -> Tuple[float, float]:
    return aspect_ratio(pts, R_EYE_H, R_EYE_V), aspect_ratio(pts, L_EYE_H, L_EYE_V)


def eye_widths_2d(pts: np.ndarray) -> Tuple[float, float]:
    """Видима ширина правого й лівого ока на зображенні, px (тільки x і y).

    Коли голова повертається, дальнє око стає вужчим: на повороті 42° воно 16 px, а ближнє 37 px.
    """
    return (_dist(pts[R_EYE_H[0], :2], pts[R_EYE_H[1], :2]),
            _dist(pts[L_EYE_H[0], :2], pts[L_EYE_H[1], :2]))


def pose_weighted_ear(ear_r: float, ear_l: float, w_r: float, w_l: float) -> float:
    """EAR з урахуванням повороту: кожне око важить пропорційно квадрату своєї видимої ширини.

    Якщо дивитись прямо в камеру, ширини однакові, і виходить звичайне середнє. На повороті ближнє око
    видно краще, а повіки дальнього MediaPipe частково домальовує, тому основну вагу має ближнє
    (на 42° це 0,84 проти 0,16).
    """
    a, b = w_r * w_r, w_l * w_l
    if a + b < 1e-9:
        return 0.5 * (ear_r + ear_l)
    return (a * ear_r + b * ear_l) / (a + b)


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    return aspect_ratio(pts, MOUTH_H, MOUTH_V)


def interocular_distance(pts: np.ndarray) -> float:
    """Відстань між зовнішніми кутами очей, px (оцінка розміру обличчя в кадрі)."""
    return _dist(pts[33], pts[263])


# ----------------------------------------------------------------------------
# Поза голови
# ----------------------------------------------------------------------------
def rotation_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """Матрицю повороту R = Rz(roll)·Ry(yaw)·Rx(pitch) переводимо в кути (pitch, yaw, roll), градуси.

    pitch > 0: голова нахилена вниз (підборіддя до грудей);
    yaw > 0: обличчя повернуте ліворуч на зображенні;
    roll > 0: голова нахилена за годинниковою стрілкою на зображенні.
    """
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    yaw = math.asin(sy)
    cy = math.cos(yaw)
    if cy > 1e-6:
        pitch = math.atan2(float(R[2, 1]), float(R[2, 2]))
        roll = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:  # gimbal lock, коли yaw близько 90°
        pitch = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def euler_to_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    p, y, r = (math.radians(v) for v in (pitch_deg, yaw_deg, roll_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return rz @ ry @ rx


class HeadPoseEstimator:
    """Поза голови через solvePnP за 6 точками. Як початкове наближення беремо рішення з попереднього кадру."""

    def __init__(self) -> None:
        self._rvec: Optional[np.ndarray] = None
        self._tvec: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._rvec = None
        self._tvec = None

    def estimate(self, pts_px: np.ndarray, width: int, height: int) -> Optional[Tuple[float, float, float]]:
        """pts_px: точки обличчя в пікселях кадру. Повертає (pitch, yaw, roll) або None."""
        try:
            img_pts = np.ascontiguousarray(pts_px[list(POSE_IDX), :2], dtype=np.float64)
        except IndexError:
            return None
        f = float(width)  # фокус беремо рівним ширині кадру, бо калібровки камери немає
        K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]], dtype=np.float64)
        ok = False
        rvec = tvec = None
        if self._rvec is not None:
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    POSE_MODEL, img_pts, K, None, self._rvec.copy(), self._tvec.copy(),
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            except cv2.error:
                ok = False
            if ok and float(np.ravel(tvec)[2]) <= 0:
                ok = False
        # з минулим рішенням не вийшло, тоді рахуємо з нуля (EPNP) і уточнюємо ітеративно
        if not ok:
            try:
                ok, rvec, tvec = cv2.solvePnP(POSE_MODEL, img_pts, K, None, flags=cv2.SOLVEPNP_EPNP)
                if ok:
                    ok, rvec, tvec = cv2.solvePnP(
                        POSE_MODEL, img_pts, K, None, rvec, tvec,
                        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            except cv2.error:
                ok = False
            if not ok or float(np.ravel(tvec)[2]) <= 0:
                self.reset()
                return None
        self._rvec, self._tvec = rvec, tvec
        R, _ = cv2.Rodrigues(rvec)
        return rotation_to_euler(R)


def project_model(pitch: float, yaw: float, roll: float, width: int, height: int,
                  distance_mm: float = 600.0) -> np.ndarray:
    """Проєктує модель голови на зображення з заданими кутами, це для тестів і симулятора."""
    R = euler_to_rotation(pitch, yaw, roll)
    t = np.array([0.0, 0.0, distance_mm])
    cam = POSE_MODEL @ R.T + t
    f = float(width)
    u = f * cam[:, 0] / cam[:, 2] + width / 2.0
    v = f * cam[:, 1] / cam[:, 2] + height / 2.0
    return np.stack([u, v], axis=1)
