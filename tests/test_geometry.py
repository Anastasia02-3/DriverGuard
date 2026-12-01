import numpy as np
import pytest

from driverguard import geometry as geo


def _eye(open_h: float, w: float = 30.0):
    """Штучні 478 точок із заданим розкриттям правого ока."""
    pts = np.zeros((478, 3), np.float32)
    pts[33] = (0, 0, 0)
    pts[133] = (w, 0, 0)
    for k, (u, l) in enumerate(geo.R_EYE_V):
        x = w * (0.3 + 0.2 * k)
        pts[u] = (x, -open_h / 2, 0)
        pts[l] = (x, open_h / 2, 0)
    return pts


def test_ear_scales_with_opening():
    assert geo.aspect_ratio(_eye(9.0), geo.R_EYE_H, geo.R_EYE_V) == pytest.approx(0.30, abs=1e-6)
    assert geo.aspect_ratio(_eye(0.0), geo.R_EYE_H, geo.R_EYE_V) == pytest.approx(0.0, abs=1e-6)


def test_ear_invariant_to_scale():
    a = geo.aspect_ratio(_eye(6.0, 30.0), geo.R_EYE_H, geo.R_EYE_V)
    b = geo.aspect_ratio(_eye(12.0, 60.0), geo.R_EYE_H, geo.R_EYE_V)
    assert a == pytest.approx(b)


def test_degenerate_width_returns_zero():
    pts = np.zeros((478, 3), np.float32)
    assert geo.aspect_ratio(pts, geo.R_EYE_H, geo.R_EYE_V) == 0.0


@pytest.mark.parametrize("ang", [(0, 0, 0), (15, 0, 0), (-12, 0, 0), (0, 25, 0), (0, -30, 0), (0, 0, 10), (20, -30, 8)])
def test_head_pose_roundtrip(ang):
    est = geo.HeadPoseEstimator()
    pts = geo.project_model(*ang, 640, 480)
    full = np.zeros((478, 2))
    for i, idx in enumerate(geo.POSE_IDX):
        full[idx] = pts[i]
    got = est.estimate(full, 640, 480)
    assert got is not None
    assert got == pytest.approx(ang, abs=0.6)


def test_pitch_sign_down_positive():
    pts = geo.project_model(20, 0, 0, 640, 480)
    # підборіддя (1) і ніс (0): коли голова опущена, ніс у проєкції ближче до рівня підборіддя
    assert pts[1][1] - pts[0][1] < geo.project_model(0, 0, 0, 640, 480)[1][1] - geo.project_model(0, 0, 0, 640, 480)[0][1]


def test_euler_roundtrip():
    R = geo.euler_to_rotation(10, -20, 5)
    assert geo.rotation_to_euler(R) == pytest.approx((10, -20, 5), abs=1e-6)


def test_pose_estimator_bad_input():
    est = geo.HeadPoseEstimator()
    assert est.estimate(np.zeros((3, 2)), 640, 480) is None


def test_pose_weighted_ear_trusts_the_eye_facing_the_camera():
    from driverguard.geometry import pose_weighted_ear
    assert pose_weighted_ear(0.30, 0.20, 30.0, 30.0) == pytest.approx(0.25)        # прямо в камеру, тоді просто середнє
    # поворот ~42° (ширини 16 і 36,6 px, як на знімку 23.11): ближче око важить 0,84
    e = pose_weighted_ear(0.10, 0.32, 16.0, 36.6)
    assert e == pytest.approx(0.84 * 0.32 + 0.16 * 0.10, abs=0.005)
    assert pose_weighted_ear(0.3, 0.2, 0.0, 0.0) == pytest.approx(0.25)            # ширини невідомі
