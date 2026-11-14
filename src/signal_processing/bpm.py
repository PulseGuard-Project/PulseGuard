
from __future__ import annotations

import numpy as np
from scipy.signal import welch


def estimate_bpm(
    signal: np.ndarray,
    fps: float,
    low_bpm: float = 42.0,
    high_bpm: float = 200.0,
) -> float | None:
    """
    Estimate BPM using a robust, window-averaged power spectrum.

    Compared with a single full-recording FFT, Welch's method:
      - Applies a Hann window to reduce spectral leakage.
      - Averages overlapping segments to reduce sensitivity to
        short-lived disturbances.
      - Uses median averaging to reduce the influence of outlier
        segments.
      - Uses logarithmic parabolic interpolation near the peak.

    This remains an independent spectral estimate. It does not use
    the candidate consensus as a prior, so estimator agreement is
    not artificially increased.

    Note:
        This function is experimental and must be evaluated against
        reference recordings before claiming improved accuracy.
    """
    x = np.asarray(signal, dtype=np.float64)

    try:
        fps = float(fps)
        low_bpm = float(low_bpm)
        high_bpm = float(high_bpm)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "FPS and BPM limits must be numeric."
        ) from exc

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite.")

    if (
        not np.isfinite(low_bpm)
        or not np.isfinite(high_bpm)
        or low_bpm <= 0
        or high_bpm <= low_bpm
    ):
        raise ValueError(
            "Require finite BPM limits with 0 < low_bpm < high_bpm."
        )

    if x.ndim != 1:
        raise ValueError("Signal must be 1-dimensional.")

    if len(x) < 30:
        return None

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Signal contains NaN or infinite values."
        )

    x = x - np.mean(x)

    if np.std(x) < 1e-12:
        return None

    nyquist_bpm = (fps / 2.0) * 60.0
    effective_high_bpm = min(
        high_bpm,
        nyquist_bpm * (1.0 - 1e-9),
    )

    if low_bpm >= effective_high_bpm:
        return None

    # Use roughly 8-second segments when enough samples are available.
    # Overlap lets adjacent segments contribute to the averaged spectrum.
    desired_segment_length = max(64, int(round(fps * 8.0)))
    nperseg = min(len(x), desired_segment_length)
    noverlap = nperseg // 2

    # Zero-padding gives a smoother frequency grid for interpolation;
    # it does not create new physiological information.
    required_fft_length = max(4 * nperseg, 1024)
    nfft = 1 << (required_fft_length - 1).bit_length()

    frequencies, power = welch(
        x,
        fs=fps,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend="linear",
        scaling="spectrum",
        average="median",
    )

    bpm_values = frequencies * 60.0

    valid = (
        (bpm_values >= low_bpm)
        & (bpm_values <= effective_high_bpm)
    )

    if not np.any(valid):
        return None

    valid_indices = np.flatnonzero(valid)
    best_index = int(
        valid_indices[np.argmax(power[valid_indices])]
    )

    estimated_frequency = float(frequencies[best_index])

    # Refine the selected peak using a parabola fitted to log power.
    # Clamp the offset to keep interpolation local to this peak.
    if 0 < best_index < len(power) - 1:
        tiny = np.finfo(np.float64).tiny
        log_power = np.log(np.maximum(power, tiny))

        left = log_power[best_index - 1]
        center = log_power[best_index]
        right = log_power[best_index + 1]

        denominator = left - 2.0 * center + right

        if abs(denominator) > 1e-12:
            offset = 0.5 * (left - right) / denominator
            offset = float(np.clip(offset, -0.5, 0.5))

            frequency_step = frequencies[1] - frequencies[0]
            estimated_frequency += offset * frequency_step

    bpm = estimated_frequency * 60.0

    if not np.isfinite(bpm):
        return None

    if not low_bpm <= bpm <= effective_high_bpm:
        return None

    return float(bpm)
