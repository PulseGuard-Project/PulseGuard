from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def detect_peaks(
    signal: np.ndarray,
    fps: float,
    min_bpm: float = 42.0,
    max_bpm: float = 200.0,
) -> np.ndarray:
    """
    Detect likely pulse peaks from a BVP signal.
    """
    x = np.asarray(signal, dtype=np.float64)

    if fps <= 0:
        raise ValueError("FPS must be positive.")

    if x.ndim != 1:
        raise ValueError("Signal must be 1-dimensional.")

    if len(x) < 30:
        return np.array([], dtype=int)

    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains NaN or infinite values.")

    minimum_distance_seconds = 60.0 / max_bpm
    distance = max(int(round(fps * minimum_distance_seconds)), 1)

    std = np.std(x)

    if std < 1e-12:
        return np.array([], dtype=int)

    prominence = 0.2 * std

    peaks, _ = find_peaks(
        x,
        distance=distance,
        prominence=prominence,
    )

    return peaks.astype(int)
def peaks_to_ibi_ms(
    peaks: np.ndarray,
    fps: float,
) -> np.ndarray:
    """
    Convert pulse peak indices into inter-beat intervals (IBI).

    Output is in milliseconds.
    """
    peaks = np.asarray(peaks, dtype=np.int64)

    if fps <= 0:
        raise ValueError("FPS must be positive.")

    if peaks.ndim != 1:
        raise ValueError("Peaks must be 1-dimensional.")

    if len(peaks) < 2:
        return np.array([], dtype=np.float64)

    intervals = np.diff(peaks) / fps

    return intervals.astype(np.float64) * 1000.0


def peak_based_bpm(
    peaks: np.ndarray,
    fps: float,
) -> float | None:
    """
    Estimate BPM from median inter-beat interval.
    """
    ibi_ms = peaks_to_ibi_ms(peaks, fps)

    if len(ibi_ms) == 0:
        return None

    median_ibi = float(np.median(ibi_ms))

    if median_ibi <= 0:
        return None

    bpm = 60000.0 / median_ibi

    return float(bpm)