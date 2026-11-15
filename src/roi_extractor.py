"""ROI extraction: face landmarks -> forehead and cheek regions -> mean RGB."""
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pathlib import Path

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

# ---------------------------------------------------------------
# Video-level signals: per-frame tables -> three (N, 3) arrays
# ---------------------------------------------------------------
MAX_GAP_SECONDS = 0.2    # longest gap we fill; a starting choice, NOT yet tested
MIN_USABLE_FRAMES = 30   # Member 2's pipeline rejects signals shorter than this


@dataclass
class VideoROI:
    roi_rgb_signals: list       # 3 arrays (forehead, cheek_image_left, cheek_image_right), each (N, 3), RGB
    fps: float
    frame_count: int            # frames read from the video
    face_detected_frames: int
    face_detection_rate: float  # share of frames with a face (same meaning as Member 2's)
    valid_frame_rate: float     # share of frames where all 3 regions were valid
    used_frames: int            # length of each signal after trimming
    duration_seconds: float     # used_frames / fps
    trimmed_start: int
    trimmed_end: int
    filled_frames: int          # region-frames filled by interpolation
    warnings: list


def build_roi_signals(rgb_per_frame, face_found, fps, max_gap_seconds=MAX_GAP_SECONDS):
    """Per-frame results -> the three (N, 3) signals Member 2's pipeline expects.

    rgb_per_frame: array (N, 3, 3) = frame, region, R/G/B. NaN means missing.
    face_found:    array (N,) of bool.
    Raises ValueError if the clip cannot be turned into usable signals.
    """
    rgb = np.asarray(rgb_per_frame, dtype=np.float64)
    found = np.asarray(face_found, dtype=bool)
    if rgb.ndim != 3 or rgb.shape[1:] != (3, 3):
        raise ValueError("rgb_per_frame must have shape (N, 3, 3).")
    if found.shape != (rgb.shape[0],):
        raise ValueError("face_found must have one entry per frame.")
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite.")
    n = rgb.shape[0]
    if n == 0:
        raise ValueError("No frames supplied.")

    # A value is usable if finite and positive (Member 2's pipeline requires this).
    valid = np.isfinite(rgb).all(axis=2) & (rgb > 0).all(axis=2)   # shape (N, 3)
    all_valid = valid.all(axis=1)
    if not all_valid.any():
        raise ValueError("No frame has all three regions valid.")

    start = int(np.argmax(all_valid))
    end = int(n - 1 - np.argmax(all_valid[::-1]))
    used = end - start + 1
    if used < MIN_USABLE_FRAMES:
        raise ValueError(
            f"Only {used} usable frames; at least {MIN_USABLE_FRAMES} are needed.")

    max_gap = int(max_gap_seconds * fps)
    signals = []
    filled = 0
    for r in range(3):
        v = valid[start:end + 1, r]
        values = rgb[start:end + 1, r, :].copy()

        run = longest = 0                      # longest run of missing frames
        for ok in v:
            run = 0 if ok else run + 1
            longest = max(longest, run)
        if longest > max_gap:
            raise ValueError(
                f"Region {r} has a gap of {longest} frames; the limit is {max_gap}.")

        if not v.all():                        # fill gaps with straight lines
            x = np.arange(len(v))
            for c in range(3):
                values[~v, c] = np.interp(x[~v], x[v], values[v, c])
            filled += int((~v).sum())
        signals.append(values)

    trimmed_end = n - 1 - end
    warnings = []
    if start or trimmed_end:
        warnings.append(f"Trimmed {start} frames at the start and {trimmed_end} at the end.")
    if filled:
        warnings.append(f"Filled {filled} region-frames by interpolation (limit {max_gap} frames).")
    valid_rate = float(all_valid.mean())
    if valid_rate < 0.8:
        warnings.append("Fewer than 80% of frames had all three regions valid.")

    return VideoROI(
        roi_rgb_signals=signals,
        fps=fps,
        frame_count=n,
        face_detected_frames=int(found.sum()),
        face_detection_rate=float(found.mean()),
        valid_frame_rate=valid_rate,
        used_frames=used,
        duration_seconds=used / fps,
        trimmed_start=start,
        trimmed_end=trimmed_end,
        filled_frames=filled,
        warnings=warnings,
    )

def extract_video(video_path, model_path=None, max_gap_seconds=MAX_GAP_SECONDS, extractor=None):
    """Read a video and return a VideoROI for Member 2's pipeline.

    Give either model_path (the face_landmarker.task file) or a ready-made extractor.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if extractor is None:
        if model_path is None:
            raise ValueError("Give a model_path or an extractor.")
        extractor = ROIExtractor(str(model_path))

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("The video reports no valid frame rate; refusing to guess one.")

    tables, found = [], []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = extractor.extract(frame)
            tables.append(result.rgb_means)
            found.append(result.face_found)
    finally:
        capture.release()

    if not tables:
        raise RuntimeError("Video contains no readable frames.")
    return build_roi_signals(np.stack(tables), np.array(found), fps, max_gap_seconds)