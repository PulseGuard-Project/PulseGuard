"""ROI extraction: face landmarks -> forehead and cheek regions -> mean RGB."""
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROI_NAMES = ("forehead", "cheek_image_left", "cheek_image_right")

# Tuning constants (fractions of face width, chosen by eye on test photos)
CHEEK_OUT = 0.90
CHEEK_UP = 0.05
CHEEK_SIZE = 0.16
FOREHEAD_WIDTH = 0.40
FOREHEAD_HEIGHT = 0.07
FOREHEAD_GAP = 0.02

MIN_ROI_PIXELS = 8      # a box smaller than this (width or height) is rejected
MIN_FACE_WIDTH_PX = 40  # a face narrower than this is too small to trust


@dataclass
class FrameROI:
    face_found: bool
    rgb_means: np.ndarray  # shape (3, 3): rows = ROI_NAMES, columns = R, G, B
    boxes: dict            # name -> (x0, y0, x1, y1) in pixels
    problems: list         # text messages explaining anything rejected


def clamp_box(cx, cy, bw, bh, w, h):
    """Box centred on (cx, cy), forced to stay inside a w x h image."""
    x0 = max(0, int(cx - bw / 2))
    x1 = min(w, int(cx + bw / 2))
    y0 = max(0, int(cy - bh / 2))
    y1 = min(h, int(cy + bh / 2))
    return x0, y0, x1, y1


def mean_rgb(frame_rgb, box):
    """Average R, G, B inside a box, or None if the box is empty/too small."""
    x0, y0, x1, y1 = box
    if (x1 - x0) < MIN_ROI_PIXELS or (y1 - y0) < MIN_ROI_PIXELS:
        return None
    crop = frame_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return crop.reshape(-1, 3).mean(axis=0)


class ROIExtractor:
    def __init__(self, model_path):
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def _detect_landmarks(self, frame_rgb):
        """Run MediaPipe on an RGB frame; return the first face's landmarks, or None."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect(mp_image)
        return result.face_landmarks[0] if result.face_landmarks else None

    def extract(self, frame_bgr):
        """One BGR frame (as OpenCV gives it) -> FrameROI."""
        rgb_means = np.full((3, 3), np.nan)  # NaN means "no valid value"
        problems = []

        if (frame_bgr is None or frame_bgr.dtype != np.uint8
                or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3
                or frame_bgr.size == 0):
            problems.append("invalid frame")
            return FrameROI(False, rgb_means, {}, problems)

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pts = self._detect_landmarks(frame_rgb)
        if pts is None:
            problems.append("no face found")
            return FrameROI(False, rgb_means, {}, problems)

        def px(i):
            return pts[i].x * w, pts[i].y * h

        fw = abs(px(454)[0] - px(234)[0])  # face width in pixels
        if fw < MIN_FACE_WIDTH_PX:
            problems.append(f"face too small ({fw:.0f}px wide)")
            return FrameROI(True, rgb_means, {}, problems)

        # Forehead: just above the eyebrows (landmarks 105 and 334)
        (x105, y105), (x334, y334) = px(105), px(334)
        fh = FOREHEAD_HEIGHT * fw
        forehead_cy = min(y105, y334) - FOREHEAD_GAP * fw - fh / 2
        boxes = {"forehead": clamp_box((x105 + x334) / 2, forehead_cy,
                                       FOREHEAD_WIDTH * fw, fh, w, h)}

        # Cheeks: between landmark 205 / 425 and the nose tip (landmark 1)
        nx, ny = px(1)
        size = CHEEK_SIZE * fw
        for name, idx in (("cheek_image_left", 205), ("cheek_image_right", 425)):
            lx, ly = px(idx)
            cx = CHEEK_OUT * lx + (1 - CHEEK_OUT) * nx
            cy = CHEEK_OUT * ly + (1 - CHEEK_OUT) * ny - CHEEK_UP * fw
            boxes[name] = clamp_box(cx, cy, size, size, w, h)

        for row, name in enumerate(ROI_NAMES):
            value = mean_rgb(frame_rgb, boxes[name])
            if value is None:
                problems.append(f"{name}: box empty or too small")
            else:
                rgb_means[row] = value

        return FrameROI(True, rgb_means, boxes, problems)