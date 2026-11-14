import numpy as np

from src.signal_processing.fusion import adaptive_fuse


def make_sine(
    bpm=72,
    fps=30,
    duration=20,
):
    t = np.arange(
        int(fps * duration)
    ) / fps

    return np.sin(
        2 * np.pi * (bpm / 60.0) * t
    )


def test_fusion_output_length():
    candidates = [
        make_sine(72),
        make_sine(72),
        make_sine(72),
    ]

    fused, weights = adaptive_fuse(
        candidates,
        fps=30,
    )

    assert len(fused) == len(candidates[0])
    assert len(weights) == 3


def test_weights_sum_to_one():
    candidates = [
        make_sine(72),
        make_sine(72),
        make_sine(72),
    ]

    _, weights = adaptive_fuse(
        candidates,
        fps=30,
    )

    assert np.isclose(
        np.sum(weights),
        1.0,
    )


def test_matching_candidates_receive_similar_weights():
    candidates = [
        make_sine(72),
        make_sine(72),
        make_sine(72),
    ]

    _, weights = adaptive_fuse(
        candidates,
        fps=30,
    )

    assert np.max(weights) - np.min(weights) < 0.1


def test_wrong_frequency_is_downweighted():
    candidates = [
        make_sine(72),
        make_sine(72),
        make_sine(120),
    ]

    _, weights = adaptive_fuse(
        candidates,
        fps=30,
    )

    assert weights[2] < weights[0]
    assert weights[2] < weights[1]


def test_empty_candidates():
    try:
        adaptive_fuse([], fps=30)
        assert False
    except ValueError:
        assert True