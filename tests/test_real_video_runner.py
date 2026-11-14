import numpy as np

from src.signal_processing.evaluation import (
    create_synthetic_rgb,
)
from src.signal_processing.roi_data import (
    save_roi_rgb_data,
)
from src.signal_processing.real_video_runner import (
    run_roi_file,
)


def test_run_roi_file(
    tmp_path,
):
    rois = [
        create_synthetic_rgb(
            bpm=72,
            duration=20,
            seed=42,
        ),
        create_synthetic_rgb(
            bpm=72,
            duration=20,
            seed=43,
        ),
        create_synthetic_rgb(
            bpm=72,
            duration=20,
            seed=44,
        ),
    ]

    roi_file = (
        tmp_path
        / "test_rois.npz"
    )

    save_roi_rgb_data(
        rois,
        fps=30.0,
        path=roi_file,
    )

    result = run_roi_file(
        roi_file
    )

    assert result["fps"] == 30.0
    assert result["roi_count"] == 3
    assert result["frame_count"] == 600

    assert (
        result["final_bpm"]
        is not None
    )

    assert abs(
        result["final_bpm"] - 72.0
    ) < 5.0

    assert (
        result["peak_count"] > 10
    )

    assert (
        result["ibi_count"] > 10
    )

    assert (
        len(
            result["candidate_weights"]
        )
        == 6
    )