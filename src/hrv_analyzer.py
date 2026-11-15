"""
HRV Analysis Module

Computes heart rate variability metrics from detected pulse peaks.
Produces both time-domain (RMSSD, SDNN, pNN50) and frequency-domain
(LF/HF ratio) features.

Pipeline:
    peak_indices + fps
        → refine_peaks()           : (optional) sub-sample peak positions
        → compute_ibi()            : convert peak positions to IBI in ms
        → clean_ibi()              : reject physiologically impossible values
        → compute_time_domain()    : RMSSD, SDNN, pNN50, mean HR
        → compute_band_powers()    : LF, HF, total power, LF/HF (Lomb-Scargle)
        → HRVResult

Public interface (backward compatible):
    compute_hrv(peak_indices, fps) -> Optional[HRVResult]
Three new OPTIONAL keyword arguments were added to compute_hrv:
    bvp_signal  : enables sub-sample peak interpolation
    sqi_level   : "LOW" suppresses HRV output (unreliable signal)
    peak_snr_db : below ~15 dB suppresses HRV (beat timing too noisy)

Changes compared with the original version:
    * Peak interpolation. At 30 fps one sample is 33 ms, which is as large
      as the real beat-to-beat variation. Fitting a parabola through each
      peak recovers sub-sample timing and greatly reduces RMSSD error.
    * Artifact rejection compares each IBI with the median of its
      neighbours instead of only the previous accepted value, so one bad
      value can no longer cause a chain of wrong rejections.
    * Frequency analysis no longer fails silently on NumPy < 2.0
      (np.trapezoid was added in NumPy 2.0), and the IBI series is linearly
      detrended before the periodogram.
    * compute_band_powers() also returns LF, HF and total power (ms²,
      approximate) so the ML stress model can be given the same features it
      was trained on, instead of zeros.
    * HRV is suppressed when the caller reports LOW signal quality.

See docs/modules/04_hrv_analysis.md for implementation details.
"""

import logging
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import lombscargle

from src.models import HRVResult

logger = logging.getLogger(__name__)

# NumPy 2.0 renamed trapz -> trapezoid; support both.
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

MIN_IBI_MS = 300.0          # 200 BPM
MAX_IBI_MS = 1500.0         # 40 BPM
MAX_CHANGE_PCT = 0.45       # max deviation from the local median IBI
MEDIAN_WINDOW = 5           # IBIs used for the local reference (incl. itself)

MIN_RAW_IBIS = 5
MIN_CLEAN_IBIS = 5
MIN_IBIS_FREQ = 10          # minimum IBIs for frequency-domain analysis

LF_BAND = (0.04, 0.15)      # Hz
HF_BAND = (0.15, 0.40)      # Hz
FREQ_GRID = (0.01, 0.50, 500)   # start, stop, number of points
SHORT_RECORDING_SEC = 60.0  # below this, LF/HF is only approximate

# Minimum peak SNR (dB, from sqi_engine.compute_sqi_details) for HRV. Beat
# timing is much more noise-sensitive than BPM: in synthetic tests RMSSD
# error was < 3 ms at >= 16.6 dB but ~17 ms at 15 dB. Re-tune on real data.
MIN_PEAK_SNR_DB_FOR_HRV = 15.0


# ---------------------------------------------------------------------------
# Step 0 (optional): sub-sample peak refinement
# ---------------------------------------------------------------------------

def refine_peaks(bvp_signal: Sequence[float],
                 peak_indices: Sequence[int]) -> List[float]:
    """Refine integer peak positions to sub-sample precision.

    Fits a parabola through the peak sample and its two neighbours and
    returns the position of the parabola's vertex. The correction is at
    most +/- 0.5 samples. Peaks at the signal edges, or where the three
    points do not form a local maximum, are returned unchanged.

    Args:
        bvp_signal: The pulse waveform the peaks were detected on.
        peak_indices: Integer peak indices.

    Returns:
        List of (possibly fractional) peak positions in samples.
    """
    x = np.asarray(bvp_signal, dtype=np.float64)
    refined: List[float] = []
    for p in peak_indices:
        p = int(p)
        if p <= 0 or p >= len(x) - 1:
            refined.append(float(p))
            continue
        y0, y1, y2 = x[p - 1], x[p], x[p + 1]
        denom = y0 - 2.0 * y1 + y2
        if not np.isfinite(denom) or denom >= 0:   # not a local maximum
            refined.append(float(p))
            continue
        offset = 0.5 * (y0 - y2) / denom
        refined.append(float(p + np.clip(offset, -0.5, 0.5)))
    return refined


# ---------------------------------------------------------------------------
# Step 1: Convert peak indices → IBI in milliseconds
# ---------------------------------------------------------------------------

def compute_ibi(peak_indices: Sequence[float], fps: float) -> List[float]:
    """Convert peak sample positions to inter-beat intervals in milliseconds.

    Example:
        peaks = [0, 25, 50]  at fps=30
        intervals_in_samples = [25, 25]
        intervals_in_ms      = [833.3, 833.3]

    Args:
        peak_indices: Sample positions of peaks (integers or, after
                      refine_peaks(), floats).
        fps: Sampling rate of the BVP signal (frames per second).

    Returns:
        List of IBI values in milliseconds. Length = len(peak_indices) - 1.
        Empty list if fewer than 2 peaks or an invalid fps.
    """
    if len(peak_indices) < 2:
        logger.warning("Need at least 2 peaks to compute IBI, got %d", len(peak_indices))
        return []
    if not fps or fps <= 0:
        logger.warning("Invalid fps (%s), cannot compute IBI", fps)
        return []

    peaks = np.sort(np.asarray(peak_indices, dtype=np.float64))
    intervals_ms = (np.diff(peaks) / fps) * 1000.0

    logger.debug("Computed %d IBIs from %d peaks (mean=%.1f ms)",
                 len(intervals_ms), len(peak_indices), np.mean(intervals_ms))
    return intervals_ms.tolist()


# ---------------------------------------------------------------------------
# Step 2: Artifact rejection — remove bad IBI values
# ---------------------------------------------------------------------------

def clean_ibi(
    ibi_ms: List[float],
    min_ibi: float = MIN_IBI_MS,
    max_ibi: float = MAX_IBI_MS,
    max_change_pct: float = MAX_CHANGE_PCT,
) -> List[float]:
    """Remove physiologically impossible or outlying IBI values.

    1. **Absolute bounds**: IBIs outside [min_ibi, max_ibi] are rejected
       (300 ms = 200 BPM, 1500 ms = 40 BPM).

    2. **Local-median check**: an IBI that deviates by more than
       max_change_pct from the median of its neighbours (up to two on each
       side, excluding itself) is rejected. A missed beat gives roughly
       +100 %, an extra beat roughly -50 %; genuine variability in rPPG
       data is typically 5-15 %. The 45 % default keeps the original,
       deliberately permissive setting (rPPG peak detection is jittery).

       Compared with checking only the previous accepted value, the median
       reference cannot be dragged off by a single bad value, and a real
       step change in heart rate does not cause every later beat to be
       rejected.

    Args:
        ibi_ms: Raw IBI values in milliseconds.
        min_ibi: Minimum plausible IBI.
        max_ibi: Maximum plausible IBI.
        max_change_pct: Maximum allowed fractional deviation from the
                        local median.

    Returns:
        Cleaned list of IBI values (original order). May be shorter.
    """
    if len(ibi_ms) < 2:
        return list(ibi_ms)

    vals = np.asarray(ibi_ms, dtype=np.float64)
    vals = vals[np.isfinite(vals) & (vals >= min_ibi) & (vals <= max_ibi)]
    n = len(vals)

    if n < 3:
        cleaned = vals
    else:
        half = MEDIAN_WINDOW // 2
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            neighbours = np.concatenate((vals[lo:i], vals[i + 1:hi]))
            ref = np.median(neighbours)
            if ref > 0 and abs(vals[i] - ref) / ref > max_change_pct:
                keep[i] = False
        cleaned = vals[keep]

    removed = len(ibi_ms) - len(cleaned)
    if removed > 0:
        logger.info("Artifact rejection removed %d of %d IBIs (%.0f%%)",
                    removed, len(ibi_ms), removed / len(ibi_ms) * 100)
    return cleaned.tolist()


# ---------------------------------------------------------------------------
# Step 3: Time-domain HRV metrics
# ---------------------------------------------------------------------------

def compute_time_domain(ibi_ms: List[float]) -> dict:
    """Compute time-domain HRV metrics from cleaned IBI data.

    Returns a dict with:
        - rmssd:   Root Mean Square of Successive Differences (ms)
        - sdnn:    Standard deviation of all IBI values (ms)
        - pnn50:   % of consecutive IBI pairs differing by more than 50 ms
        - mean_hr: Average heart rate in BPM

    Note: successive differences are taken between neighbouring *kept*
    IBIs, so a rejected IBI in the middle joins its two neighbours.
    """
    ibi = np.asarray(ibi_ms, dtype=np.float64)
    if len(ibi) < 2:
        mean_hr = float(60000.0 / ibi[0]) if len(ibi) == 1 and ibi[0] > 0 else 0.0
        return {"rmssd": 0.0, "sdnn": 0.0, "pnn50": 0.0, "mean_hr": round(mean_hr, 1)}

    diffs = np.diff(ibi)

    rmssd = float(np.sqrt(np.mean(diffs ** 2)))
    sdnn = float(np.std(ibi, ddof=1))
    pnn50 = float(np.sum(np.abs(diffs) > 50) / len(diffs) * 100)

    mean_ibi = np.mean(ibi)
    mean_hr = float(60000.0 / mean_ibi) if mean_ibi > 0 else 0.0

    result = {
        "rmssd": round(rmssd, 2),
        "sdnn": round(sdnn, 2),
        "pnn50": round(pnn50, 2),
        "mean_hr": round(mean_hr, 1),
    }
    logger.debug("Time-domain metrics: %s", result)
    return result


# ---------------------------------------------------------------------------
# Step 4: Frequency-domain HRV metrics (Lomb-Scargle periodogram)
# ---------------------------------------------------------------------------

def compute_band_powers(ibi_ms: List[float]) -> Optional[Dict[str, float]]:
    """Compute LF, HF, total power and LF/HF with a Lomb-Scargle periodogram.

    Why Lomb-Scargle? IBI data is unevenly sampled (the time between data
    points varies); a standard FFT assumes even sampling.

    Bands:
        LF 0.04-0.15 Hz (mixed sympathetic / parasympathetic)
        HF 0.15-0.40 Hz (parasympathetic)

    Units: the periodogram gives the *shape* of the spectrum. Absolute
    power is obtained by scaling each band's share of the total by the
    variance of the (detrended) IBI series in ms², so lf, hf and tp are
    approximate ms² values (tp = variance). Check that these units match
    the data any ML model was trained on.

    Frequency-domain analysis ideally needs 2-5 minutes of data. With a
    30-second recording (only one or two LF cycles) the values are
    approximate and best used for relative comparison.

    Returns:
        dict(lf, hf, tp, lf_hf) or None if the input is too short or the
        computation fails.
    """
    if len(ibi_ms) < MIN_IBIS_FREQ:
        logger.warning("Too few IBIs (%d) for frequency analysis, need ≥%d",
                       len(ibi_ms), MIN_IBIS_FREQ)
        return None

    try:
        ibi_s = np.asarray(ibi_ms, dtype=np.float64) / 1000.0

        # Time axis: when each beat occurred
        times = np.cumsum(ibi_s)
        times -= times[0]

        if times[-1] < SHORT_RECORDING_SEC:
            logger.debug("Recording is %.0f s; LF/HF is approximate below %.0f s",
                         times[-1], SHORT_RECORDING_SEC)

        # Remove the linear trend (slow drift is not HRV), which also centres the data
        coeffs = np.polyfit(times, ibi_s, 1)
        resid = ibi_s - np.polyval(coeffs, times)

        freqs = np.linspace(*FREQ_GRID)
        angular = 2 * np.pi * freqs
        pgram = lombscargle(times, resid, angular, normalize=True)

        total = _trapezoid(pgram, freqs)
        if not np.isfinite(total) or total <= 0:
            return None

        lf_mask = (freqs >= LF_BAND[0]) & (freqs < LF_BAND[1])
        hf_mask = (freqs >= HF_BAND[0]) & (freqs < HF_BAND[1])
        lf_share = _trapezoid(pgram[lf_mask], freqs[lf_mask]) / total
        hf_share = _trapezoid(pgram[hf_mask], freqs[hf_mask]) / total

        if hf_share < 1e-6:
            logger.warning("HF power near zero, cannot compute LF/HF ratio")
            return None

        variance_ms2 = float(np.var(resid, ddof=1)) * 1e6
        result = {
            "lf": round(float(lf_share * variance_ms2), 2),
            "hf": round(float(hf_share * variance_ms2), 2),
            "tp": round(variance_ms2, 2),
            "lf_hf": round(float(lf_share / hf_share), 2),
        }
        logger.debug("Frequency-domain: %s", result)
        return result

    except Exception as e:  # keep the pipeline alive; caller treats None as "unavailable"
        logger.error("Frequency-domain analysis failed: %s", e)
        return None


def compute_frequency_domain(ibi_ms: List[float]) -> Optional[float]:
    """Return the LF/HF ratio, or None if it cannot be computed.

    Thin wrapper over compute_band_powers() kept for compatibility.
    LF/HF > 2 is generally read as sympathetic dominance, but it is a
    weak indicator on short recordings.
    """
    bands = compute_band_powers(ibi_ms)
    return bands["lf_hf"] if bands else None


# ---------------------------------------------------------------------------
# Step 5: Main pipeline — chains everything together
# ---------------------------------------------------------------------------

def compute_hrv(
    peak_indices: List[int],
    fps: float,
    bvp_signal: Optional[Sequence[float]] = None,
    sqi_level: Optional[str] = None,
    peak_snr_db: Optional[float] = None,
) -> Optional[HRVResult]:
    """Full HRV computation pipeline.

        peaks → (refine) → IBI → clean → time-domain + frequency-domain → HRVResult

    Args:
        peak_indices: Peak sample indices from the BVP signal
                      (SignalResult.peak_indices).
        fps: Sampling rate of the video (frames per second).
        bvp_signal: OPTIONAL. The BVP waveform (SignalResult.bvp_signal).
                    When given, peak positions are refined to sub-sample
                    precision, which gives much more accurate RMSSD/pNN50.
        sqi_level: OPTIONAL. "HIGH", "MEDIUM" or "LOW" (SignalResult.sqi_level).
                   If "LOW", HRV is suppressed because beat timing from an
                   unreliable signal would produce misleading metrics.

        peak_snr_db: OPTIONAL. compute_sqi_details(bvp)["peak_snr_db"]. If
                     below MIN_PEAK_SNR_DB_FOR_HRV, HRV is suppressed: the
                     signal may be good enough for BPM but beat timing is
                     too noisy, and noise inflates RMSSD (making a person
                     look more relaxed than they are).

    Returns:
        HRVResult, or None if the signal quality is too low or there are
        fewer than 5 clean IBIs.
    """
    if sqi_level == "LOW":
        logger.warning("Signal quality LOW: HRV analysis suppressed")
        return None
    if peak_snr_db is not None and peak_snr_db < MIN_PEAK_SNR_DB_FOR_HRV:
        logger.warning("Peak SNR %.1f dB below %.1f dB: HRV analysis suppressed",
                       peak_snr_db, MIN_PEAK_SNR_DB_FOR_HRV)
        return None

    peaks: Sequence[float] = list(peak_indices)
    if bvp_signal is not None and len(bvp_signal) > 0:
        peaks = refine_peaks(bvp_signal, peaks)

    ibi_raw = compute_ibi(peaks, fps)
    if len(ibi_raw) < MIN_RAW_IBIS:
        logger.warning("Insufficient raw IBIs (%d), need at least %d",
                       len(ibi_raw), MIN_RAW_IBIS)
        return None

    logger.debug("Raw IBIs (ms): %s", [round(x, 1) for x in ibi_raw])

    ibi_clean = clean_ibi(ibi_raw)
    if len(ibi_clean) < MIN_CLEAN_IBIS:
        logger.warning("Insufficient clean IBIs (%d) after artifact rejection",
                       len(ibi_clean))
        return None

    td = compute_time_domain(ibi_clean)
    lf_hf = compute_frequency_domain(ibi_clean)

    result = HRVResult(
        rmssd=td["rmssd"],
        sdnn=td["sdnn"],
        pnn50=td["pnn50"],
        lf_hf_ratio=lf_hf,
        mean_hr=td["mean_hr"],
        ibi_ms=ibi_clean,
    )

    logger.info(
        "HRV analysis complete: HR=%.1f BPM, RMSSD=%.1f ms, SDNN=%.1f ms, "
        "pNN50=%.1f%%, LF/HF=%s",
        result.mean_hr, result.rmssd, result.sdnn, result.pnn50,
        f"{result.lf_hf_ratio:.2f}" if result.lf_hf_ratio is not None else "N/A",
    )
    return result