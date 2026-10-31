from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class VideoROIResult:
    """
    Result of extracting RGB signals from a face video.
    """

    roi_rgb_signals: list[np.ndarray]
    fps: float
    frame_count: int
    face_detected_frames: int
    face_detection_rate: float
    warnings: list[str]


# ---------------------------------------------------------
# ROI landmark groups
#
# These groups are deliberately compact skin regions.
# They avoid the eyes, mouth, and most background pixels.
# ---------------------------------------------------------

FOREHEAD_INDICES = [
    10,
    109,
    67,
    103,
    54,
    21,
    251,
    284,
    332,
    297,
    338,
]

LEFT_CHEEK_INDICES = [
    50,
    101,
    118,
    117,
    111,
    187,
    205,
    36,
    142,
]

RIGHT_CHEEK_INDICES = [
    280,
    330,
    347,
    346,
    340,
    411,
    425,
    266,
    371,
]


def _landmarks_to_polygon(
    landmarks,
    indices: list[int],
    width: int,
    height: int,
) -> np.ndarray:
    """
    Convert normalized MediaPipe landmarks into
    an integer pixel polygon.
    """
    points = []

    for index in indices:
        landmark = landmarks[index]

        x = int(
            np.clip(
                landmark.x * width,
                0,
                width - 1,
            )
        )

        y = int(
            np.clip(
                landmark.y * height,
                0,
                height - 1,
            )
        )

        points.append(
            [x, y]
        )

    points = np.asarray(
        points,
        dtype=np.int32,
    )

    if len(points) < 3:
        raise ValueError(
            "ROI polygon needs at least 3 points."
        )

    hull = cv2.convexHull(
        points
    )

    return hull


def _extract_polygon_rgb(
    frame_rgb: np.ndarray,
    polygon: np.ndarray,
) -> np.ndarray | None:
    """
    Calculate mean RGB from the interior of a polygon.

    Very dark and very bright pixels are excluded so that
    obvious shadows, clipping, or background contamination
    do not dominate the ROI average.
    """
    height, width = (
        frame_rgb.shape[:2]
    )

    mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    cv2.fillConvexPoly(
        mask,
        polygon,
        255,
    )

    pixels = frame_rgb[
        mask > 0
    ]

    if len(pixels) < 20:
        return None

    brightness = np.mean(
        pixels,
        axis=1,
    )

    valid = (
        (brightness > 30.0)
        & (brightness < 245.0)
    )

    pixels = pixels[
        valid
    ]

    if len(pixels) < 20:
        return None

    rgb = np.mean(
        pixels,
        axis=0,
    )

    rgb = np.asarray(
        rgb,
        dtype=np.float64,
    )

    if not np.all(
        np.isfinite(rgb)
    ):
        return None

    if np.any(rgb <= 0):
        return None

    return rgb


def _extract_three_rois(
    frame_rgb: np.ndarray,
    landmarks,
) -> list[np.ndarray | None]:
    """
    Extract forehead, left-cheek and right-cheek RGB.
    """
    height, width = (
        frame_rgb.shape[:2]
    )

    index_groups = [
        FOREHEAD_INDICES,
        LEFT_CHEEK_INDICES,
        RIGHT_CHEEK_INDICES,
    ]

    results = []

    for indices in index_groups:
        try:
            polygon = _landmarks_to_polygon(
                landmarks,
                indices,
                width,
                height,
            )

            rgb = _extract_polygon_rgb(
                frame_rgb,
                polygon,
            )

        except (
            IndexError,
            ValueError,
            cv2.error,
        ):
            rgb = None

        results.append(
            rgb
        )

    return results


def extract_video_rois(
    video_path: str | Path,
    model_path: str | Path,
    min_face_detection_confidence: float = 0.5,
    min_face_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> VideoROIResult:
    """
    Extract three ROI RGB time-series from a face video.

    Output order:

        0 -> forehead
        1 -> left cheek
        2 -> right cheek
    """
    video_path = Path(
        video_path
    )

    model_path = Path(
        model_path
    )

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Face landmark model not found: {model_path}"
        )

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    raw_fps = float(
        capture.get(
            cv2.CAP_PROP_FPS
        )
    )

    if not np.isfinite(
        raw_fps
    ) or raw_fps <= 0:
        raw_fps = 30.0

    frame_count = 0
    face_detected_frames = 0

    roi_history = [
        [],
        [],
        [],
    ]

    warnings: list[str] = []

    try:
        base_options = (
            mp.tasks.BaseOptions(
                model_asset_path=str(
                    model_path
                )
            )
        )

        options = (
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=(
                    mp.tasks.vision.RunningMode.VIDEO
                ),
                num_faces=1,
                min_face_detection_confidence=(
                    min_face_detection_confidence
                ),
                min_face_presence_confidence=(
                    min_face_presence_confidence
                ),
                min_tracking_confidence=(
                    min_tracking_confidence
                ),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
        )

        with (
            mp.tasks.vision.FaceLandmarker.create_from_options(
                options
            ) as landmarker
        ):

            last_valid = [
                None,
                None,
                None,
            ]

            while True:
                success, frame_bgr = (
                    capture.read()
                )

                if not success:
                    break

                frame_count += 1

                frame_rgb = cv2.cvtColor(
                    frame_bgr,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=(
                        mp.ImageFormat.SRGB
                    ),
                    data=frame_rgb,
                )

                timestamp_ms = int(
                    round(
                        (
                            frame_count - 1
                        )
                        * 1000.0
                        / raw_fps
                    )
                )

                result = (
                    landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms,
                    )
                )

                if (
                    result.face_landmarks
                    and len(
                        result.face_landmarks
                    ) > 0
                ):
                    face_detected_frames += 1

                    landmarks = (
                        result.face_landmarks[0]
                    )

                    current_rois = (
                        _extract_three_rois(
                            frame_rgb,
                            landmarks,
                        )
                    )

                    for index, rgb in enumerate(
                        current_rois
                    ):
                        if rgb is None:
                            if (
                                last_valid[index]
                                is not None
                            ):
                                rgb = (
                                    last_valid[index]
                                )

                            else:
                                rgb = np.array(
                                    [
                                        100.0,
                                        120.0,
                                        90.0,
                                    ],
                                    dtype=np.float64,
                                )

                        else:
                            last_valid[index] = (
                                rgb.copy()
                            )

                        roi_history[index].append(
                            rgb
                        )

                else:
                    # Keep the sequence length aligned
                    # with the original video frame count.
                    for index in range(3):
                        if (
                            last_valid[index]
                            is not None
                        ):
                            fallback = (
                                last_valid[index]
                            )

                        else:
                            fallback = np.array(
                                [
                                    100.0,
                                    120.0,
                                    90.0,
                                ],
                                dtype=np.float64,
                            )

                        roi_history[index].append(
                            fallback.copy()
                        )

    finally:
        capture.release()

    if frame_count == 0:
        raise RuntimeError(
            "Video contains no readable frames."
        )

    roi_arrays = [
        np.asarray(
            history,
            dtype=np.float64,
        )
        for history in roi_history
    ]

    for index, roi in enumerate(
        roi_arrays
    ):
        if roi.shape != (
            frame_count,
            3,
        ):
            raise RuntimeError(
                f"ROI {index} has unexpected "
                f"shape: {roi.shape}"
            )

        if not np.all(
            np.isfinite(roi)
        ):
            raise RuntimeError(
                f"ROI {index} contains invalid values."
            )

    face_rate = (
        face_detected_frames
        / frame_count
    )

    if face_rate < 0.5:
        warnings.append(
            "Face was detected in fewer than "
            "50% of video frames."
        )

    if face_rate < 0.8:
        warnings.append(
            "Face tracking quality is below "
            "the recommended 80% detection rate."
        )

    return VideoROIResult(
        roi_rgb_signals=roi_arrays,
        fps=raw_fps,
        frame_count=frame_count,
        face_detected_frames=face_detected_frames,
        face_detection_rate=float(
            face_rate
        ),
        warnings=warnings,
    )