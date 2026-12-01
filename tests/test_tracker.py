import numpy as np
import pytest

mp = pytest.importorskip("mediapipe")

from driverguard.config import Config
from driverguard.models import load_model_bytes
from driverguard.tracker import FaceTracker


@pytest.fixture(scope="module")
def tracker():
    data, _ = load_model_bytes()
    tr = FaceTracker(Config().processing, data)
    yield tr
    tr.close()


def test_blank_frame_gives_no_face(tracker):
    obs = tracker.process(np.full((360, 640, 3), 90, np.uint8), 0.0)
    assert obs.face is False


def test_noise_and_tiny_frames_do_not_crash(tracker):
    rng = np.random.default_rng(0)
    for i, shape in enumerate([(360, 640, 3), (48, 64, 3), (720, 1280, 3)]):
        obs = tracker.process(rng.integers(0, 255, shape, dtype=np.uint8), 1.0 + i)
        assert obs.face is False


def test_grayscale_and_bgra_inputs_are_accepted(tracker):
    g = np.full((240, 320), 100, np.uint8)
    assert tracker.process(g, 10.0).face is False
    a = np.full((240, 320, 4), 100, np.uint8)
    assert tracker.process(a, 11.0).face is False
