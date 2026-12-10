import numpy as np

from src.signal_processing.member2_service import (
    _hrv_and_stress,
    quality_label_from_confidence,
)


def _regular_peaks(n=30, fps=30.0, ibi_s=0.8):
    step = int(round(ibi_s * fps))
    return [i * step for i in range(n)]


def test_good_signal_gives_hrv_and_stress():
    hrv, stress = _hrv_and_stress(_regular_peaks(), None, 30.0, 0.9)
    assert hrv is not None
    assert hrv["rmssd"] is not None
    assert stress["level"] in {"low", "moderate", "high"}


def test_too_few_peaks_gives_nothing():
    assert _hrv_and_stress([0, 24, 48], None, 30.0, 0.9) == (None, None)


def test_quality_label_thresholds():
    assert quality_label_from_confidence(0.7) == "good"
    assert quality_label_from_confidence(0.4) == "fair"
    assert quality_label_from_confidence(0.1) == "poor"
    assert quality_label_from_confidence(None) == "poor"


def test_clean_waveform_uses_member3_sqi_level():
    fps = 30.0
    t = np.arange(0, 30, 1 / fps)
    bvp = np.sin(2 * np.pi * 1.2 * t)
    peaks = [
        i for i in range(1, len(t) - 1)
        if bvp[i] > bvp[i - 1] and bvp[i] >= bvp[i + 1] and bvp[i] > 0.5
    ]
    hrv, stress = _hrv_and_stress(peaks, bvp, fps, 0.1)
    assert hrv is not None
    assert stress is not None


def test_low_quality_suppresses_hrv_and_stress():
    hrv, stress = _hrv_and_stress(_regular_peaks(), None, 30.0, 0.1)
    assert hrv is None
    assert stress is None
