from src.signal_processing.evaluation import (
    create_synthetic_rgb,
)
from src.signal_processing.pipeline import (
    process_rgb_rois,
)


def make_rois(
    bpm: float,
    fps: float = 30.0,
    duration: float = 20.0,
):
    """
    Create three synthetic facial ROIs.
    """
    return [
        create_synthetic_rgb(
            bpm=bpm,
            fps=fps,
            duration=duration,
            noise_std=0.0,
            seed=42,
        ),
        create_synthetic_rgb(
            bpm=bpm,
            fps=fps,
            duration=duration,
            noise_std=0.0,
            seed=43,
        ),
        create_synthetic_rgb(
            bpm=bpm,
            fps=fps,
            duration=duration,
            noise_std=0.0,
            seed=44,
        ),
    ]


def test_full_pipeline():
    rois = make_rois(
        bpm=72.0
    )

    result = process_rgb_rois(
        rois,
        fps=30.0,
    )

    assert (
        len(result.bvp_signal)
        == len(rois[0])
    )

    assert (
        result.final_bpm
        is not None
    )

    assert abs(
        result.final_bpm - 72.0
    ) < 5.0

    assert (
        len(result.peak_indices)
        > 10
    )

    assert (
        len(result.ibi_ms)
        > 10
    )

    assert (
        len(result.candidate_weights)
        == 6
    )

    assert abs(
        sum(result.candidate_weights)
        - 1.0
    ) < 1e-10


def test_pipeline_detects_60_bpm():
    rois = make_rois(
        bpm=60.0
    )

    result = process_rgb_rois(
        rois,
        fps=30.0,
    )

    assert (
        result.final_bpm
        is not None
    )

    assert abs(
        result.final_bpm - 60.0
    ) < 5.0


def test_pipeline_detects_90_bpm():
    rois = make_rois(
        bpm=90.0
    )

    result = process_rgb_rois(
        rois,
        fps=30.0,
    )

    assert (
        result.final_bpm
        is not None
    )

    assert abs(
        result.final_bpm - 90.0
    ) < 5.0


def test_pipeline_detects_120_bpm():
    rois = make_rois(
        bpm=120.0
    )

    result = process_rgb_rois(
        rois,
        fps=30.0,
    )

    assert (
        result.final_bpm
        is not None
    )

    assert abs(
        result.final_bpm - 120.0
    ) < 5.0