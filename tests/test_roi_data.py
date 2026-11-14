import numpy as np

from src.signal_processing.roi_data import (
    load_roi_rgb_data,
    save_roi_rgb_data,
)


def make_roi(
    frames=100,
):
    return np.column_stack(
        [
            np.full(
                frames,
                100.0,
            ),
            np.full(
                frames,
                120.0,
            ),
            np.full(
                frames,
                90.0,
            ),
        ]
    )


def test_save_and_load_roi_data(
    tmp_path,
):
    rois = [
        make_roi(),
        make_roi(),
        make_roi(),
    ]

    path = (
        tmp_path
        / "roi_data.npz"
    )

    save_roi_rgb_data(
        rois,
        fps=30.0,
        path=path,
    )

    loaded_rois, fps = (
        load_roi_rgb_data(
            path
        )
    )

    assert fps == 30.0
    assert len(loaded_rois) == 3

    for original, loaded in zip(
        rois,
        loaded_rois,
    ):
        assert np.allclose(
            original,
            loaded,
        )


def test_file_contains_three_rois(
    tmp_path,
):
    rois = [
        make_roi(),
        make_roi(),
        make_roi(),
    ]

    path = (
        tmp_path
        / "roi_data.npz"
    )

    save_roi_rgb_data(
        rois,
        fps=30.0,
        path=path,
    )

    with np.load(
        path,
        allow_pickle=False,
    ) as data:
        assert "roi_0" in data
        assert "roi_1" in data
        assert "roi_2" in data
        assert "fps" in data