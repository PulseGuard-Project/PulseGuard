"""
Signal Quality Index (SQI) Engine

Computes a composite quality score for a candidate BVP signal using
three metrics: spectral SNR, kurtosis, and spectral purity. Returns
a confidence level ("HIGH", "MEDIUM", "LOW") and a colour, so the rest
of the pipeline can suppress output when quality is insufficient.

Public interface (unchanged, other modules depend on it):
    compute_sqi(signal, fps) -> (score, level, color)

Changes compared with the original version:
    * Input validation: empty, too short, constant, NaN/inf or invalid-fps
      input now returns a LOW score instead of crashing or giving a
      misleading value.
    * Kurtosis scoring is now a smooth function that penalises spiky
      (motion-artifact) signals. The old lookup table gave a clean,
      sinusoid-like pulse (excess kurtosis about -1.5) a score of only
      0.1, which was lower than the score for Gaussian noise.
    * SNR noise baseline is derived from the frame rate instead of the
      hard-coded 0.15 (the old comment assumed the cardiac band was 40 %
      of the spectrum; at 30 fps it is about 19 %).
    * Spectrum uses a Hann window and zero-padding, so the width of the
      spectral peak is measured with finer resolution and less leakage.
    * Spectral purity walks outwards from the peak and interpolates the
      half-maximum crossings, which also handles peaks near the band edge.
      It now also requires the peak to stand out from the band's noise
      floor: peak width alone gives white noise a perfect score, because a
      random noise spike is also narrow. (Found by testing: without this,
      the relaxed kurtosis scoring let almost all white noise reach MEDIUM.)
    * SNR gate: if the heart-rate band holds essentially no signal power the
      result is capped at LOW, so a clean-looking narrow peak elsewhere in
      the spectrum cannot lift an unusable signal to MEDIUM.
    * compute_sqi_details() exposes the individual metric scores so the
      dashboard / report can explain *why* a signal got its score.
    * All thresholds and weights are named constants so they can be tuned
      on the team's own recordings.

See docs/modules/03_sqi_engine.md for implementation details.
"""

import logging
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.stats import kurtosis

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunable constants (heuristics: validate / tune on your own recordings)
# ---------------------------------------------------------------------------

HR_LOW_HZ = 0.7     # 42 BPM
HR_HIGH_HZ = 3.5    # 210 BPM

# Composite weights (must sum to 1.0)
WEIGHT_SNR = 0.50
WEIGHT_KURTOSIS = 0.25
WEIGHT_PURITY = 0.25

# Level boundaries on the composite score
LEVEL_HIGH_MIN = 0.60
LEVEL_MEDIUM_MIN = 0.35

# If the SNR score is below this, the cardiac band holds no more power than
# noise would, so the composite is capped at LOW whatever the other metrics say.
SNR_GATE = 0.05

# Signals shorter than this cannot be assessed reliably
MIN_SIGNAL_SECONDS = 3.0

# SNR: ratio of cardiac-band power to total power that counts as "clean"
SNR_GOOD_RATIO = 0.60

# Kurtosis: excess (Fisher) kurtosis up to this value is considered normal.
# A pure sinusoid is -1.5, a smooth BVP is roughly -1 to +3; isolated
# spikes (motion artifacts) push it much higher.
KURT_OK_MAX = 3.0
KURT_BAD = 12.0         # score reaches KURT_FLOOR at this value
KURT_FLOOR = 0.1
KURT_FLAT_MIN = -1.8    # flatter than this suggests clipping / saturation
KURT_FLAT_SCORE = 0.6

# Spectral purity: FWHM (Hz) of the dominant peak
FWHM_EXCELLENT_HZ = 0.10
FWHM_RANGE_HZ = 0.50    # score hits 0 at FWHM_EXCELLENT_HZ + FWHM_RANGE_HZ
EDGE_PEAK_MAX_SCORE = 0.30

# Peak-based SNR (de Haan style): power within +/- this many Hz of the
# dominant peak and of its 2nd harmonic is "signal"; the rest of the cardiac
# band is "noise". The half-width widens for short signals (Hann main lobe).
SNR_PEAK_HALF_WIDTH_HZ = 0.10
SNR_NOISE_MARGIN_DB = 3.0   # score 0 at (SNR expected from pure noise + this)
SNR_SPAN_DB = 10.0          # score 1 at SNR_NOISE_MARGIN_DB + this above that

# Spectral purity: ratio of peak power to the median power in the cardiac
# band. White noise gives about 7; a clean pulse gives hundreds. The factor
# rises on a log scale from 0 at PROMINENCE_ZERO to 1 at PROMINENCE_FULL.
PROMINENCE_ZERO = 10.0
PROMINENCE_FULL = 100.0

ZERO_PAD_FACTOR = 4

# Beat-to-beat timing (needed for HRV) is far more noise-sensitive than the
# dominant frequency (needed for BPM). In synthetic tests RMSSD error stayed
# under ~3 ms at a peak SNR of 16.6 dB or more but reached ~17 ms at 15 dB.
# The SQI score saturates near 5 dB, so HRV needs this separate check.
HRV_MIN_PEAK_SNR_DB = 15.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_array(signal) -> Optional[np.ndarray]:
    """Convert to a finite 1-D float array, or None if that is impossible."""
    try:
        x = np.asarray(signal, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if x.size == 0 or not np.all(np.isfinite(x)):
        return None
    if np.ptp(x) < 1e-12:  # constant signal carries no information
        return None
    return x


def _prepare(signal, fps: float) -> Optional[np.ndarray]:
    """Validate input and return a zero-mean array, or None if unusable."""
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fps) or fps <= 0:
        return None
    x = _as_array(signal)
    if x is None or x.size < MIN_SIGNAL_SECONDS * fps:
        return None
    return x - np.mean(x)


def _spectrum(x: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Hann-windowed, zero-padded amplitude spectrum.

    Returns (freqs_hz, amplitude).
    """
    n = len(x)
    n_fft = int(2 ** np.ceil(np.log2(n * ZERO_PAD_FACTOR)))
    windowed = x * np.hanning(n)
    amplitude = np.abs(np.fft.rfft(windowed, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fps)
    return freqs, amplitude



def _peak_snr_db(x: np.ndarray, fps: float, hr_low: float, hr_high: float):
    """Peak-based SNR in dB, plus the SNR expected from pure noise.

    The dominant cardiac peak and its 2nd harmonic count as signal; the
    rest of the cardiac band counts as noise. This still discriminates on
    signals that were already band-pass filtered, where the plain in-band
    power ratio is close to 1 for anything, even noise.

    The noise expectation depends on the recording length, because the
    peak window (>= the Hann main lobe, 2 / duration) covers a larger share
    of the band for short recordings: expected_noise_db is
    10*log10(f / (1 - f)), f = share of the band covered by the windows.

    Returns (snr_db, expected_noise_db).
    """
    freqs, amplitude = _spectrum(x, fps)
    power = amplitude ** 2
    band = (freqs >= hr_low) & (freqs <= hr_high)
    duration = len(x) / fps
    half = max(SNR_PEAK_HALF_WIDTH_HZ, 2.0 / duration)

    covered = min(4.0 * half / max(hr_high - hr_low, 1e-9), 0.95)
    expected_noise_db = 10.0 * np.log10(covered / (1.0 - covered))

    if not np.any(band) or np.sum(power[band]) <= 0:
        return -np.inf, expected_noise_db

    f0 = freqs[band][int(np.argmax(power[band]))]
    near = (np.abs(freqs - f0) <= half) | (np.abs(freqs - 2.0 * f0) <= half)
    signal_power = float(np.sum(power[band & near]))
    noise_power = float(np.sum(power[band & ~near]))
    if noise_power <= 0:
        return np.inf, expected_noise_db
    snr_db = 10.0 * np.log10(max(signal_power, 1e-300) / noise_power)
    return snr_db, expected_noise_db


# ---------------------------------------------------------------------------
# Individual metrics (each returns a score in [0, 1])
# ---------------------------------------------------------------------------

def compute_spectral_snr(signal, fps, hr_low=HR_LOW_HZ, hr_high=HR_HIGH_HZ):
    """Spectral signal-to-noise score, the product of two parts.

    1. In-band ratio: share of total power (DC excluded) inside the
       cardiac band. Catches strong out-of-band energy (drift, flicker) in
       unfiltered signals. The zero point is the ratio expected from white
       noise, (hr_high - hr_low) / (fps / 2); SNR_GOOD_RATIO is full score.
    2. Peak SNR: power at the dominant peak (+ 2nd harmonic) versus the
       rest of the band, in dB. Catches noise inside the band, which part 1
       cannot see once the signal has been band-pass filtered.

    Both must be good for a high score.
    """
    x = _prepare(signal, fps)
    if x is None:
        return 0.0

    freqs, amplitude = _spectrum(x, fps)
    power = amplitude ** 2
    total_power = np.sum(power[1:])  # exclude DC
    if not np.isfinite(total_power) or total_power <= 0:
        return 0.0

    mask = (freqs >= hr_low) & (freqs <= hr_high)
    ratio = np.sum(power[mask]) / total_power
    noise_ratio = float(np.clip((hr_high - hr_low) / (float(fps) / 2.0), 0.0, 0.9))
    denom = max(SNR_GOOD_RATIO - noise_ratio, 0.05)
    band_score = float(np.clip((ratio - noise_ratio) / denom, 0.0, 1.0))

    snr_db, noise_db = _peak_snr_db(x, fps, hr_low, hr_high)
    zero_db = noise_db + SNR_NOISE_MARGIN_DB
    peak_score = float(np.clip((snr_db - zero_db) / SNR_SPAN_DB, 0.0, 1.0))

    return band_score * peak_score


def compute_kurtosis_score(signal):
    """Score based on the excess (Fisher) kurtosis of the signal.

    Kurtosis cannot tell noise from signal (the SNR metric does that), but
    it is good at spotting impulsive motion artifacts, which have very
    high kurtosis. So: full score up to KURT_OK_MAX, then a linear drop to
    KURT_FLOOR at KURT_BAD. Very flat signals (clipped / saturated) get a
    reduced score.
    """
    x = _as_array(signal)
    if x is None or x.size < 8:
        return 0.0

    k = float(kurtosis(x, fisher=True))
    if not np.isfinite(k):
        return 0.0

    if k < KURT_FLAT_MIN:
        return KURT_FLAT_SCORE
    if k <= KURT_OK_MAX:
        return 1.0

    frac = (k - KURT_OK_MAX) / (KURT_BAD - KURT_OK_MAX)
    return float(np.clip(1.0 - (1.0 - KURT_FLOOR) * frac, KURT_FLOOR, 1.0))


def _half_max_crossing(freqs, spectrum, start, half, step):
    """Walk from `start` in direction `step` (+1/-1) until the spectrum
    drops below `half`. Returns (frequency_hz, reached_band_edge)."""
    i = start
    last = len(spectrum) - 1
    while 0 <= i + step <= last and spectrum[i + step] >= half:
        i += step
    j = i + step
    if not (0 <= j <= last):
        return float(freqs[i]), True  # still above half-max at the band edge
    # linear interpolation between i (above) and j (below)
    y_i, y_j = spectrum[i], spectrum[j]
    frac = (y_i - half) / (y_i - y_j) if y_i != y_j else 0.0
    return float(freqs[i] + frac * (freqs[j] - freqs[i])), False


def compute_spectral_purity(signal, fps, hr_low=HR_LOW_HZ, hr_high=HR_HIGH_HZ):
    """Score based on the width of the dominant spectral peak.

    Uses the full width at half maximum (FWHM) of the highest peak in the
    cardiac band; narrower peaks mean cleaner signals. The score is
    multiplied by a prominence factor (peak power vs median band power) so
    that a narrow but unremarkable noise spike scores near zero. A peak
    sitting on the very edge of the band is suspicious (often out-of-band
    noise), so its score is capped.
    """
    x = _prepare(signal, fps)
    if x is None:
        return 0.0

    freqs, amplitude = _spectrum(x, fps)
    mask = (freqs >= hr_low) & (freqs <= hr_high)
    band_freqs = freqs[mask]
    band_amp = amplitude[mask]
    if band_amp.size < 3 or np.max(band_amp) <= 0:
        return 0.0

    peak_idx = int(np.argmax(band_amp))
    half = band_amp[peak_idx] / 2.0

    left_hz, _ = _half_max_crossing(band_freqs, band_amp, peak_idx, half, -1)
    right_hz, _ = _half_max_crossing(band_freqs, band_amp, peak_idx, half, +1)
    fwhm_hz = max(right_hz - left_hz, 0.0)

    score = 1.0 - (fwhm_hz - FWHM_EXCELLENT_HZ) / FWHM_RANGE_HZ
    score = float(np.clip(score, 0.0, 1.0))

    # The peak must also stand out from the rest of the cardiac band.
    floor = float(np.median(band_amp ** 2))
    if floor > 0:
        ratio = float(band_amp[peak_idx] ** 2) / floor
        prominence = np.log10(max(ratio, 1e-12) / PROMINENCE_ZERO) / np.log10(
            PROMINENCE_FULL / PROMINENCE_ZERO)
        score *= float(np.clip(prominence, 0.0, 1.0))

    if peak_idx == 0 or peak_idx == band_amp.size - 1:
        score = min(score, EDGE_PEAK_MAX_SCORE)
    return score


# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------

def level_from_score(score: float) -> Tuple[str, str]:
    """Map a composite score to (level, colour)."""
    if score > LEVEL_HIGH_MIN:
        return "HIGH", "green"
    if score > LEVEL_MEDIUM_MIN:
        return "MEDIUM", "yellow"
    return "LOW", "red"


def is_reliable(level: str) -> bool:
    """True if a signal of this level may be used for BPM output."""
    return level in ("HIGH", "MEDIUM")


def is_hrv_reliable(signal, fps) -> bool:
    """True if beat timing is likely accurate enough for HRV metrics.

    Stricter than is_reliable(): requires the peak SNR to reach
    HRV_MIN_PEAK_SNR_DB. Calibrated on synthetic 30 s signals; re-tune it
    on real recordings.
    """
    return compute_sqi_details(signal, fps)["peak_snr_db"] >= HRV_MIN_PEAK_SNR_DB


def compute_sqi_details(signal, fps) -> Dict[str, Union[float, str]]:
    """Composite SQI plus the individual metric scores.

    Returns a dict with: score, level, color, snr, kurtosis, purity,
    peak_snr_db (compare with HRV_MIN_PEAK_SNR_DB before trusting HRV), and
    note (non-empty when the input was unusable or capped).
    """
    if _prepare(signal, fps) is None:
        logger.debug("SQI: unusable input (empty/short/constant/non-finite)")
        return {
            "score": 0.0, "level": "LOW", "color": "red",
            "snr": 0.0, "kurtosis": 0.0, "purity": 0.0,
            "peak_snr_db": -30.0,
            "note": "Signal too short, constant, or invalid.",
        }

    x = _prepare(signal, fps)
    peak_snr_db = float(np.clip(_peak_snr_db(x, fps, HR_LOW_HZ, HR_HIGH_HZ)[0], -30.0, 40.0))

    snr = compute_spectral_snr(signal, fps)
    kurt = compute_kurtosis_score(signal)
    purity = compute_spectral_purity(signal, fps)

    score = WEIGHT_SNR * snr + WEIGHT_KURTOSIS * kurt + WEIGHT_PURITY * purity
    score = float(np.clip(score, 0.0, 1.0))

    note = ""
    if snr < SNR_GATE:
        score = min(score, LEVEL_MEDIUM_MIN)
        note = "Almost no signal power in the heart-rate band."

    level, color = level_from_score(score)

    return {
        "score": score, "level": level, "color": color,
        "snr": snr, "kurtosis": kurt, "purity": purity,
        "peak_snr_db": peak_snr_db, "note": note,
    }


def compute_sqi(signal, fps):
    """Compute composite signal quality index.

    Returns:
        score: float in [0.0, 1.0]
        level: "HIGH", "MEDIUM", or "LOW"
        color: "green", "yellow", or "red"
    """
    d = compute_sqi_details(signal, fps)
    return d["score"], d["level"], d["color"]