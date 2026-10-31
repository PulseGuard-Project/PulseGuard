import numpy as np
import pytest

from src.signal_processing.preprocessing import (
    bandpass_filter,
    clean_signal,
    normalize_signal,
)


def test_clean_signal():
    t = np.linspace(0, 10, 300)
    signal = 2.0 + 0.5 * t + np.sin(2 * np.pi * 1.2 * t)

    result = clean_signal(signal)

    assert len(result) == len(signal)
    assert np.isfinite(result).all()


def test_bandpass_filter():
    fps = 30

    t = np.arange(300) / fps

    signal = (
        np.sin(2 * np.pi * 1.2 * t)
        + 0.3 * np.sin(2 * np.pi * 0.2 * t)
    )

    result = bandpass_filter(signal, fps)

    assert len(result) == len(signal)
    assert np.isfinite(result).all()


def test_normalize_signal():
    signal = np.array([1, 2, 3, 4, 5], dtype=float)

    result = normalize_signal(signal)

    assert abs(np.mean(result)) < 1e-10
    assert np.isclose(np.std(result), 1.0)


def test_empty_signal():
    with pytest.raises(ValueError):
        normalize_signal(np.array([]))


def test_invalid_fps():
    signal = np.ones(100)

    with pytest.raises(ValueError):
        bandpass_filter(signal, 0)