from __future__ import annotations

import numpy as np


def convert_roi_rgb_signals(
    rgb_signals: list[list[list[float]]]
    | list[np.ndarray],
) -> list[np.ndarray]:
    """
    Convert ROI RGB data into the format expected
    by the Member 2 signal-processing pipeline.

    Expected input:
        3 ROIs
        each ROI contains N frames
        each frame contains [R, G, B]

    Output:
        list of NumPy arrays with shape (N, 3)
    """
    if rgb_signals is None:
        raise ValueError(
            "rgb_signals cannot be None."
        )

    if len(rgb_signals) == 0:
        raise ValueError(
            "At least one ROI is required."
        )

    converted: list[np.ndarray] = []

    for index, roi in enumerate(rgb_signals):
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

        converted.append(
            array
        )

    return converted


def validate_roi_lengths(
    roi_rgb_signals: list[np.ndarray],
) -> int:
    """
    Verify that all ROI recordings contain
    the same number of frames.

    Returns:
        common frame count
    """
    if not roi_rgb_signals:
        raise ValueError(
            "No ROI signals supplied."
        )

    lengths = [
        len(roi)
        for roi in roi_rgb_signals
    ]

    if len(set(lengths)) != 1:
        raise ValueError(
            "All ROI signals must have "
            "the same number of frames."
        )

    return lengths[0]


def prepare_roi_input(
    rgb_signals: list[list[list[float]]]
    | list[np.ndarray],
) -> list[np.ndarray]:
    """
    Convert and validate ROI data before sending
    it into process_rgb_rois().
    """
    converted = convert_roi_rgb_signals(
        rgb_signals
    )

    validate_roi_lengths(
        converted
    )

    return converted