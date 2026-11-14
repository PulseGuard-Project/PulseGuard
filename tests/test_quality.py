import numpy as np

from src.signal_processing.quality import (
    candidate_quality,
    dominant_bpm,
    spectral_quality,
    temporal_stability,
)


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


def test_dominant_bpm():
    signal = make_sine(bpm=72)

    bpm = dominant_bpm(signal, fps=30)

    assert bpm is not None
    assert abs(bpm - 72) < 2


def test_clean_signal_has_high_spectral_quality():
    clean = make_sine(bpm=72)

    score = spectral_quality(
        clean,
        fps=30,
    )

    assert 0 <= score <= 1
    assert score > 0.5


def test_noisy_signal_has_lower_quality():
    rng = np.random.default_rng(42)

    clean = make_sine(bpm=72)

    noisy = clean + 2.0 * rng.normal(
        size=len(clean)
    )

    clean_score = spectral_quality(
        clean,
        fps=30,
    )

    noisy_score = spectral_quality(
        noisy,
        fps=30,
    )

    assert clean_score > noisy_score


def test_stable_signal():
    signal = make_sine(bpm=72)

    score = temporal_stability(
        signal,
        fps=30,
    )

    assert 0 <= score <= 1
    assert score > 0.5


def test_candidate_quality_contains_all_fields():
    signal = make_sine(bpm=72)

    result = candidate_quality(
        signal,
        fps=30,
    )

    assert "spectral_quality" in result
    assert "temporal_stability" in result
    assert "dominant_bpm" in result
    assert "quality" in result

    assert 0 <= result["quality"] <= 1