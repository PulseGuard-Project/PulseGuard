import numpy as np

from src.signal_processing.bpm import estimate_bpm


def make_signal(fps=30, duration=20, bpm=72):
    t = np.arange(int(fps * duration)) / fps

    return np.sin(
        2 * np.pi * (bpm / 60.0) * t
    )


def test_detect_72_bpm():
    signal = make_signal(bpm=72)

    bpm = estimate_bpm(signal, fps=30)

    assert bpm is not None
    assert abs(bpm - 72) < 2


def test_detect_60_bpm():
    signal = make_signal(bpm=60)

    bpm = estimate_bpm(signal, fps=30)

    assert bpm is not None
    assert abs(bpm - 60) < 2


def test_detect_120_bpm():
    signal = make_signal(bpm=120)

    bpm = estimate_bpm(signal, fps=30)

    assert bpm is not None
    assert abs(bpm - 120) < 2


def test_empty_signal():
    bpm = estimate_bpm(np.array([]), fps=30)

    assert bpm is None