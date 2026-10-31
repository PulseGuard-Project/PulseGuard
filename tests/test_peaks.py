import numpy as np

from src.signal_processing.peaks import (
    detect_peaks,
    peak_based_bpm,
    peaks_to_ibi_ms,
)


def make_signal(
    bpm=72,
    fps=30,
    duration=20,
):
    t = np.arange(
        int(fps * duration)
    ) / fps

    return np.sin(
        2 * np.pi
        * (bpm / 60.0)
        * t
    )


def test_peaks_are_sorted():
    signal = make_signal()

    peaks = detect_peaks(
        signal,
        fps=30,
    )

    assert np.all(
        np.diff(peaks) > 0
    )


def test_peak_count_is_reasonable():
    signal = make_signal(
        bpm=60
    )

    peaks = detect_peaks(
        signal,
        fps=30,
    )

    assert 15 <= len(peaks) <= 25


def test_short_signal():
    signal = np.ones(10)

    peaks = detect_peaks(
        signal,
        fps=30,
    )

    assert len(peaks) == 0


def test_ibi_from_one_second_intervals():
    peaks = np.array(
        [0, 30, 60, 90, 120]
    )

    ibi = peaks_to_ibi_ms(
        peaks,
        fps=30,
    )

    assert np.allclose(
        ibi,
        1000.0,
    )


def test_peak_based_bpm():
    peaks = np.arange(
        0,
        600,
        25,
    )

    bpm = peak_based_bpm(
        peaks,
        fps=30,
    )

    assert bpm is not None
    assert abs(
        bpm - 72.0
    ) < 0.1


def test_insufficient_peaks():
    peaks = np.array(
        [10]
    )

    assert (
        peak_based_bpm(
            peaks,
            30,
        )
        is None
    )