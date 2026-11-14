from __future__ import annotations

import numpy as np
from scipy.signal import butter, detrend, filtfilt


def clean_signal(signal: np.ndarray) -> np.ndarray:
    """
    Remove slow trend/DC component from a 1-D signal.
    """
    x = np.asarray(signal, dtype=np.float64)

    if x.ndim != 1:
        raise ValueError("Signal must be 1-dimensional.")

    if len(x) < 3:
        raise ValueError("Signal is too short.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains NaN or infinite values.")

    return detrend(x)


def bandpass_filter(
    signal: np.ndarray,
    fps: float,
    low_hz: float = 0.7,
    high_hz: float = 3.5,
    order: int = 4,
) -> np.ndarray:
    """
    Keep frequencies in the approximate heart-rate range.

    0.7 Hz = 42 BPM
    3.5 Hz = 210 BPM
    """
    x = np.asarray(signal, dtype=np.float64)

    if fps <= 0:
        raise ValueError("FPS must be positive.")

    if len(x) < 20:
        raise ValueError("Signal is too short for filtering.")

    nyquist = fps / 2.0

    if not (0 < low_hz < high_hz < nyquist):
        raise ValueError(
            "Require 0 < low_hz < high_hz < fps/2."
        )

    low = low_hz / nyquist
    high = high_hz / nyquist

    b, a = butter(
        order,
        [low, high],
        btype="bandpass",
    )

    return filtfilt(b, a, x)


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """
    Convert a signal to approximately zero mean and unit variance.
    """
    x = np.asarray(signal, dtype=np.float64)

    if len(x) == 0:
        raise ValueError("Signal is empty.")

    mean = np.mean(x)
    std = np.std(x)

    if std < 1e-12:
        return np.zeros_like(x)

    return (x - mean) / std