import numpy as np

from src.signal_processing.roi_extractor import (
    _extract_polygon_rgb,
)


def test_extract_polygon_rgb():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    frame[:, :, 0] = 100
    frame[:, :, 1] = 120
    frame[:, :, 2] = 90

    polygon = np.array(
        [
            [
                [20, 20],
                [80, 20],
                [80, 80],
                [20, 80],
            ]
        ],
        dtype=np.int32,
    )

    rgb = _extract_polygon_rgb(
        frame,
        polygon,
    )

    assert rgb is not None
    assert rgb.shape == (3,)

    assert np.allclose(
        rgb,
        [100, 120, 90],
        atol=1.0,
    )


def test_dark_pixels_are_rejected():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    frame[:, :, 0] = 5
    frame[:, :, 1] = 5
    frame[:, :, 2] = 5

    polygon = np.array(
        [
            [
                [20, 20],
                [80, 20],
                [80, 80],
                [20, 80],
            ]
        ],
        dtype=np.int32,
    )

    rgb = _extract_polygon_rgb(
        frame,
        polygon,
    )

    assert rgb is None


def test_bright_clipped_pixels_are_rejected():
    frame = np.full(
        (100, 100, 3),
        255,
        dtype=np.uint8,
    )

    polygon = np.array(
        [
            [
                [20, 20],
                [80, 20],
                [80, 80],
                [20, 80],
            ]
        ],
        dtype=np.int32,
    )

    rgb = _extract_polygon_rgb(
        frame,
        polygon,
    )

    assert rgb is None