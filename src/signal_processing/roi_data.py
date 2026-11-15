from __future__ import annotations

from pathlib import Path

import numpy as np


ROI_KEY_PREFIX = "roi_"


def save_roi_rgb_data(
    roi_rgb_signals: list[np.ndarray],
    fps: float,
    path: str | Path,
) -> None:
    """
    Save ROI RGB signals in a standard compressed NPZ file.

    Expected input:

        roi_rgb_signals = [
            array(N, 3),
            array(N, 3),
            array(N, 3),
        ]

    Each row represents one frame.

    Columns:

        R, G, B
    """
    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    if not roi_rgb_signals:
        raise ValueError(
            "At least one ROI is required."
        )

    arrays: list[np.ndarray] = []

    for index, roi in enumerate(
        roi_rgb_signals
    ):
        array = np.asarray(
            roi,
            dtype=np.float64,
        )

        if array.ndim != 2:
            raise ValueError(
                f"ROI {index} must be 2-dimensional."
            )

        if array.shape[1] != 3:
            raise ValueError(
                f"ROI {index} must have shape (N, 3)."
            )

        if len(array) < 30:
            raise ValueError(
                f"ROI {index} has too few frames."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ValueError(
                f"ROI {index} contains "
                "NaN or infinite values."
            )

        if np.any(array <= 0):
            raise ValueError(
                f"ROI {index} must contain "
                "positive RGB values."
            )

        arrays.append(
            array
        )

    lengths = {
        len(array)
        for array in arrays
    }

    if len(lengths) != 1:
        raise ValueError(
            "All ROIs must contain the same "
            "number of frames."
        )

    output_path = Path(path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        fps=np.asarray(
            fps,
            dtype=np.float64,
        ),
        roi_count=np.asarray(
            len(arrays),
            dtype=np.int64,
        ),
        **{
            f"{ROI_KEY_PREFIX}{index}": array
            for index, array in enumerate(
                arrays
            )
        },
    )


def load_roi_rgb_data(
    path: str | Path,
) -> tuple[list[np.ndarray], float]:
    """
    Load ROI RGB signals from a compressed NPZ file.
    """
    input_path = Path(path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"ROI data not found: {input_path}"
        )

    with np.load(
        input_path,
        allow_pickle=False,
    ) as data:

        if "fps" not in data:
            raise ValueError(
                "ROI file does not contain FPS."
            )

        fps_array = np.asarray(
            data["fps"]
        )

        if fps_array.size != 1:
            raise ValueError(
                "FPS must contain exactly one value."
            )

        fps = float(
            fps_array.item()
        )

        if fps <= 0:
            raise ValueError(
                "Stored FPS must be positive."
            )

        # Only accept keys matching roi_<integer>.
        #
        # This deliberately excludes:
        #
        #   roi_count
        #
        # because roi_count is metadata, not ROI data.
        roi_keys: list[tuple[int, str]] = []

        for key in data.files:
            if not key.startswith(
                ROI_KEY_PREFIX
            ):
                continue

            suffix = key[
                len(ROI_KEY_PREFIX):
            ]

            if not suffix.isdigit():
                continue

            roi_index = int(
                suffix
            )

            roi_keys.append(
                (
                    roi_index,
                    key,
                )
            )

        if not roi_keys:
            raise ValueError(
                "ROI file contains no ROI data."
            )

        roi_keys.sort(
            key=lambda item: item[0]
        )

        # Ensure ROI indices are consecutive.
        indices = [
            item[0]
            for item in roi_keys
        ]

        expected_indices = list(
            range(
                len(indices)
            )
        )

        if indices != expected_indices:
            raise ValueError(
                "ROI indices must start at 0 "
                "and be consecutive."
            )

        rois: list[np.ndarray] = []

        for _, key in roi_keys:
            roi = np.asarray(
                data[key],
                dtype=np.float64,
            )

            if roi.ndim != 2:
                raise ValueError(
                    f"{key} must be 2-dimensional."
                )

            if roi.shape[1] != 3:
                raise ValueError(
                    f"{key} must have shape (N, 3)."
                )

            if len(roi) < 30:
                raise ValueError(
                    f"{key} has too few frames."
                )

            if not np.all(
                np.isfinite(roi)
            ):
                raise ValueError(
                    f"{key} contains NaN "
                    "or infinite values."
                )

            if np.any(roi <= 0):
                raise ValueError(
                    f"{key} must contain "
                    "positive RGB values."
                )

            rois.append(
                roi
            )

        # If metadata exists, verify that it matches
        # the actual number of ROI arrays.
        if "roi_count" in data:
            stored_count = int(
                np.asarray(
                    data["roi_count"]
                ).item()
            )

            if stored_count != len(rois):
                raise ValueError(
                    "Stored roi_count does not "
                    "match the number of ROI arrays."
                )

        # All ROIs must have the same number of frames.
        lengths = {
            len(roi)
            for roi in rois
        }

        if len(lengths) != 1:
            raise ValueError(
                "All ROI signals must have "
                "the same number of frames."
            )

    return rois, fps