from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from roi_extractor import ROIExtractor, ROI_NAMES, clamp_box, mean_rgb

ROOT = Path(__file__).resolve().parent.parent  # the repository's top folder
MODEL = ROOT / "models" / "face_landmarker.task"
PHOTO = ROOT / "face2.jpg"  # private photo, never committed; test skips if missing


# ---------- helpers ----------
def extractor_with_fake_landmarks(landmarks):
    """An ROIExtractor whose face detector is replaced by a fake one."""
    class FakeLandmarker:
        def detect(self, _image):
            faces = [] if landmarks is None else [landmarks]
            return SimpleNamespace(face_landmarks=faces)

    extractor = ROIExtractor.__new__(ROIExtractor)  # skip __init__ (no model load)
    extractor._landmarker = FakeLandmarker()
    return extractor


def fake_landmarks(overrides):
    """478 landmarks at the image centre, with chosen ones moved."""
    pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    for index, (x, y) in overrides.items():
        pts[index] = SimpleNamespace(x=x, y=y)
    return pts


# A face in the middle of a 400x400 image (x, y as fractions 0..1)
GOOD_FACE = {234: (0.25, 0.50), 454: (0.75, 0.50), 105: (0.40, 0.35),
             334: (0.60, 0.35), 1: (0.50, 0.55), 205: (0.35, 0.55),
             425: (0.65, 0.55)}


def plain_frame(bgr=(50, 100, 200), size=400):
    return np.full((size, size, 3), bgr, dtype=np.uint8)


# ---------- clamp_box ----------
def test_clamp_box_inside_image_is_unchanged():
    assert clamp_box(50, 50, 20, 20, 100, 100) == (40, 40, 60, 60)


def test_clamp_box_is_forced_inside_image():
    x0, y0, x1, y1 = clamp_box(-10, -10, 50, 50, 100, 100)
    assert (x0, y0) == (0, 0) and x1 <= 100 and y1 <= 100
    x0, y0, x1, y1 = clamp_box(110, 110, 50, 50, 100, 100)
    assert (x1, y1) == (100, 100) and x0 >= 0 and y0 >= 0


# ---------- mean_rgb ----------
def test_mean_rgb_known_values():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    frame[:, :10] = (10, 20, 30)
    frame[:, 10:] = (30, 40, 50)
    assert np.allclose(mean_rgb(frame, (0, 0, 20, 20)), (20, 30, 40))


def test_mean_rgb_too_small_box_returns_none():
    assert mean_rgb(plain_frame(), (10, 10, 13, 13)) is None


def test_mean_rgb_empty_box_returns_none():
    assert mean_rgb(plain_frame(), (50, 50, 50, 50)) is None


# ---------- extract: failure cases ----------
@pytest.mark.parametrize("bad_frame", [
    None,
    np.zeros((100, 100, 3), dtype=np.float32),  # wrong data type
    np.zeros((100, 100), dtype=np.uint8),       # grayscale, no colour channels
    np.zeros((0, 0, 3), dtype=np.uint8),        # empty image
])
def test_invalid_frames_are_reported(bad_frame):
    result = extractor_with_fake_landmarks(None).extract(bad_frame)
    assert result.face_found is False
    assert "invalid frame" in result.problems
    assert np.isnan(result.rgb_means).all()


def test_no_face_gives_nan_and_message():
    result = extractor_with_fake_landmarks(None).extract(plain_frame())
    assert result.face_found is False
    assert result.problems == ["no face found"]
    assert np.isnan(result.rgb_means).all()


def test_face_too_small_is_rejected():
    tiny = fake_landmarks({234: (0.50, 0.5), 454: (0.52, 0.5)})
    result = extractor_with_fake_landmarks(tiny).extract(plain_frame())
    assert result.face_found is True
    assert any("face too small" in p for p in result.problems)
    assert np.isnan(result.rgb_means).all()


# ---------- extract: normal case ----------
def test_channel_order_is_rgb():
    # OpenCV frame in BGR: blue=50, green=100, red=200  ->  RGB must be 200,100,50
    result = extractor_with_fake_landmarks(fake_landmarks(GOOD_FACE)).extract(
        plain_frame(bgr=(50, 100, 200)))
    assert result.face_found is True
    assert result.problems == []
    assert result.rgb_means.shape == (3, 3)
    assert np.allclose(result.rgb_means, [200, 100, 50])


def test_boxes_stay_inside_image_and_partial_roi_is_rejected():
    # Face squeezed into the top-left corner: the forehead box would leave the image
    corner = fake_landmarks({234: (0.02, 0.10), 454: (0.32, 0.10),
                             105: (0.10, 0.02), 334: (0.25, 0.02),
                             1: (0.17, 0.20), 205: (0.08, 0.20),
                             425: (0.26, 0.20)})
    result = extractor_with_fake_landmarks(corner).extract(plain_frame())
    for x0, y0, x1, y1 in result.boxes.values():
        assert 0 <= x0 <= x1 <= 400 and 0 <= y0 <= y1 <= 400
    assert any("forehead" in p for p in result.problems)
    assert np.isnan(result.rgb_means[ROI_NAMES.index("forehead")]).all()
    assert not np.isnan(result.rgb_means[ROI_NAMES.index("cheek_image_left")]).any()


# ---------- real model (skipped if files are missing) ----------
@pytest.mark.skipif(not MODEL.exists(), reason="model file missing")
def test_black_image_with_real_model_has_no_face():
    result = ROIExtractor(str(MODEL)).extract(np.zeros((480, 640, 3), dtype=np.uint8))
    assert result.face_found is False


@pytest.mark.skipif(not (MODEL.exists() and PHOTO.exists()),
                    reason="model or face2.jpg missing")
def test_real_photo_gives_valid_values():
    result = ROIExtractor(str(MODEL)).extract(cv2.imread(str(PHOTO)))
    assert result.face_found is True
    assert result.problems == []
    assert not np.isnan(result.rgb_means).any()
    assert ((result.rgb_means >= 0) & (result.rgb_means <= 255)).all()

def test_forehead_box_is_above_eyebrow_landmarks_and_not_too_small():
    # GOOD_FACE has eyebrow landmarks at y = 0.35 * 400 = 140 px, face width 200 px
    result = extractor_with_fake_landmarks(fake_landmarks(GOOD_FACE)).extract(plain_frame())
    x0, y0, x1, y1 = result.boxes["forehead"]
    assert y1 <= 140            # box must not reach the eyebrows
    assert 13 <= (y1 - y0) <= 15  # about 7% of the face width (200 px), allowing rounding