from __future__ import annotations

import numpy as np
from scipy.signal import periodogram


def _validate_signal(
    signal: np.ndarray,
) -> np.ndarray:
    """
    Validate a 1-D signal.

    Low-variation signals are allowed here because
    they are valid examples of poor-quality candidates.
    The quality functions will assign them a score of 0.
    """
    x = np.asarray(
        signal,
        dtype=np.float64,
    )

    if x.ndim != 1:
        raise ValueError(
            "Signal must be 1-dimensional."
        )

    if len(x) < 30:
        raise ValueError(
            "Signal is too short."
        )

    if not np.all(
        np.isfinite(x)
    ):
        raise ValueError(
            "Signal contains NaN or infinite values."
        )

    return x


def dominant_bpm(
    signal: np.ndarray,
    fps: float,
    low_bpm: float = 42.0,
    high_bpm: float = 180.0,
) -> float | None:
    """
    Find the dominant frequency inside the
    expected heart-rate band.
    """
    x = _validate_signal(
        signal
    )

    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    if np.std(x) < 1e-12:
        return None

    frequencies, power = periodogram(
        x,
        fs=fps,
        detrend="constant",
    )

    low_hz = (
        low_bpm / 60.0
    )

    high_hz = (
        high_bpm / 60.0
    )

    mask = (
        (frequencies >= low_hz)
        & (frequencies <= high_hz)
    )

    if not np.any(mask):
        return None

    band_power = power[mask]
    band_frequencies = frequencies[mask]

    if np.sum(band_power) <= 1e-12:
        return None

    index = int(
        np.argmax(band_power)
    )

    return float(
        band_frequencies[index]
        * 60.0
    )


def spectral_quality(
    signal: np.ndarray,
    fps: float,
    low_bpm: float = 42.0,
    high_bpm: float = 180.0,
) -> float:
    """
    Measure spectral concentration in the
    expected heart-rate band.

    Returns a value in [0, 1].

    A flat/low-variation signal receives 0
    instead of causing the pipeline to crash.
    """
    x = _validate_signal(
        signal
    )

    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    if np.std(x) < 1e-12:
        return 0.0

    frequencies, power = periodogram(
        x,
        fs=fps,
        detrend="constant",
    )

    low_hz = (
        low_bpm / 60.0
    )

    high_hz = (
        high_bpm / 60.0
    )

    mask = (
        (frequencies >= low_hz)
        & (frequencies <= high_hz)
    )

    if not np.any(mask):
        return 0.0

    band_power = power[mask]

    total_power = float(
        np.sum(band_power)
    )

    if total_power <= 1e-12:
        return 0.0

    peak_power = float(
        np.max(band_power)
    )

    purity = (
        peak_power
        / total_power
    )

    return float(
        np.clip(
            purity,
            0.0,
            1.0,
        )
    )


def temporal_stability(
    signal: np.ndarray,
    fps: float,
    segments: int = 4,
) -> float:
    """
    Measure stability of the dominant BPM
    across different time segments.

    Returns a value in [0, 1].
    """
    x = _validate_signal(
        signal
    )

    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    segments = max(
        int(segments),
        2,
    )

    pieces = np.array_split(
        x,
        segments,
    )

    bpms = []

    for piece in pieces:
        if len(piece) < 30:
            continue

        bpm = dominant_bpm(
            piece,
            fps,
        )

        if bpm is not None:
            bpms.append(
                bpm
            )

    if len(bpms) < 2:
        return 0.0

    bpms = np.asarray(
        bpms,
        dtype=np.float64,
    )

    median_bpm = np.median(
        bpms
    )

    deviation = np.median(
        np.abs(
            bpms
            - median_bpm
        )
    )

    score = np.exp(
        -deviation / 15.0
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0,
        )
    )


def candidate_quality(
    signal: np.ndarray,
    fps: float,
) -> dict[str, float | None]:
    """
    Calculate all quality measurements needed
    by adaptive fusion.

    A poor candidate receives a low quality score
    instead of terminating the complete pipeline.
    """
    spectral = spectral_quality(
        signal,
        fps,
    )

    stability = temporal_stability(
        signal,
        fps,
    )

    bpm = dominant_bpm(
        signal,
        fps,
    )

    overall = np.sqrt(
        spectral
        * stability
    )

    return {
        "spectral_quality": float(
            spectral
        ),
        "temporal_stability": float(
            stability
        ),
        "dominant_bpm": bpm,
        "quality": float(
            np.clip(
                overall,
                0.0,
                1.0,
            )
        ),
    }