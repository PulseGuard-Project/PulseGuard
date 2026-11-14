import numpy as np
import pytest

from src.signal_processing.roi_adapter import (
    convert_roi_rgb_signals,
    prepare_roi_input,
    validate_roi_lengths,
)


def make_roi(frames=100):
    return np.column_stack(
        [
            np.full(frames, 100.0),
            np.full(frames, 120.0),
            np.full(frames, 90.0),
        ]
    )


def test_convert_roi_rgb_signals():
    rois = [
        make_roi(),
        make_roi(),
        make_roi(),
    ]

    result = convert_roi_rgb_signals(
        rois
    )

    assert len(result) == 3

    for roi in result:
        assert roi.shape == (100, 3)
        assert roi.dtype == np.float64


def test_prepare_roi_input():
    rois = [
        make_roi(),
        make_roi(),
        make_roi(),
    ]

    result = prepare_roi_input(
        rois
    )

    assert len(result) == 3
    assert len(result[0]) == 100


def test_validate_equal_lengths():
    rois = [
        make_roi(100),
        make_roi(100),
        make_roi(100),
    ]

    length = validate_roi_lengths(
        rois
    )

    assert length == 100


def test_reject_wrong_shape():
    rois = [
        np.ones(100),
        make_roi(),
        make_roi(),
    ]

    with pytest.raises(ValueError):
        convert_roi_rgb_signals(
            rois
        )


def test_reject_different_lengths():
    rois = [
        make_roi(100),
        make_roi(120),
        make_roi(100),
    ]

    with pytest.raises(ValueError):
        validate_roi_lengths(
            rois
        )


def test_reject_invalid_values():
    bad = make_roi()

    bad[20, 1] = np.nan

    with pytest.raises(ValueError):
        convert_roi_rgb_signals(
            [bad, make_roi(), make_roi()]
        )