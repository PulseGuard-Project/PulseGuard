
from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from math import isfinite
from types import SimpleNamespace
from typing import Any, Iterable

from src.signal_processing.pipeline import (
    process_rgb_rois,
    _find_frequency_consensus,
)
from src.signal_processing.adaptive_integration import (
    recommend_for_pipeline_result,
)

from src.hrv_analyzer import compute_hrv
from src.stress_classifier import classify_stress
from src.sqi_engine import compute_sqi_details

def _to_native(value: Any) -> Any:
    """Convert NumPy/Python values into JSON-friendly values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if isfinite(value) else None

    if is_dataclass(value) and not isinstance(value, type):
        return _to_native(asdict(value))

    if hasattr(value, "tolist"):
        try:
            return _to_native(value.tolist())
        except (TypeError, ValueError):
            pass

    if hasattr(value, "item"):
        try:
            return _to_native(value.item())
        except (TypeError, ValueError):
            pass

    if isinstance(value, dict):
        return {
            str(key): _to_native(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_native(item) for item in value]

    return str(value)


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if isfinite(number) else None


def _valid_bpm(value: Any) -> float | None:
    bpm = _finite_float(value)

    if bpm is None or not 35.0 <= bpm <= 220.0:
        return None

    return round(bpm, 2)


def _get_attribute(result: Any, *names: str) -> Any:
    for name in names:
        value = getattr(result, name, None)
        if value is not None:
            return value
    return None


def _valid_candidate_features(raw: Any) -> list[dict]:
    """Extract usable candidate features for consensus estimation."""
    if raw is None:
        return []

    if isinstance(raw, dict):
        items = [raw]
    else:
        try:
            items = list(raw)
        except TypeError:
            return []

    features = []

    for item in items:
        if not isinstance(item, dict):
            continue

        bpm = _finite_float(item.get("dominant_bpm"))
        quality = _finite_float(item.get("quality"))
        stability = _finite_float(item.get("temporal_stability"))

        if bpm is None or not 35.0 <= bpm <= 220.0:
            continue

        if quality is None or stability is None:
            continue

        if not 0.0 <= quality <= 1.0:
            continue

        if not 0.0 <= stability <= 1.0:
            continue

        feature = dict(item)
        feature["dominant_bpm"] = bpm
        feature["quality"] = quality
        feature["temporal_stability"] = stability
        features.append(feature)

    return features


def _candidate_consensus(
    candidate_features: list[dict],
) -> float | None:
    """
    Use the pipeline's existing candidate-consensus calculation.

    Require at least two usable candidates. If consensus cannot be
    calculated, the service retains the pipeline's original final BPM.
    """
    if len(candidate_features) < 2:
        return None

    try:
        bpm, _ = _find_frequency_consensus(candidate_features)
    except (ValueError, TypeError, ArithmeticError):
        return None

    return _valid_bpm(bpm)


def _copy_result_with_final_bpm(result: Any, bpm: float | None) -> Any:
    """Give adaptive logic the selected BPM without mutating the pipeline result."""
    if is_dataclass(result) and not isinstance(result, type):
        try:
            return replace(result, final_bpm=bpm)
        except (TypeError, ValueError):
            pass

    try:
        attributes = vars(result).copy()
        attributes["final_bpm"] = bpm
        return SimpleNamespace(**attributes)
    except TypeError:
        return result

def quality_label_from_confidence(confidence: float | None) -> str:
    """Map the pipeline confidence to good, fair or poor."""
    if confidence is None:
        return "poor"
    if confidence >= 0.6:
        return "good"
    if confidence >= 0.3:
        return "fair"
    return "poor"


def _hrv_and_stress(peak_indices, bvp_signal, fps, confidence):
    """Compute HRV and stress from the live peaks, gated by Member 3's SQI.

    Returns (hrv, stress). Either is None when there are too few beats, or
    when Member 3's signal-quality check says beat timing cannot be trusted.
    """
    if peak_indices is None or len(peak_indices) < 4:
        return None, None

    bvp = list(bvp_signal) if bvp_signal is not None and len(bvp_signal) else None
    if bvp is not None:
        details = compute_sqi_details(bvp, fps)
        sqi_level = str(details["level"])
        peak_snr_db = _finite_float(details.get("peak_snr_db"))
    else:
        # Fallback when the waveform is not available: use the pipeline confidence
        label = quality_label_from_confidence(confidence)
        sqi_level = {"good": "HIGH", "fair": "MEDIUM"}.get(label, "LOW")
        peak_snr_db = None

    hrv = compute_hrv(
        [int(p) for p in peak_indices],
        fps,
        bvp_signal=bvp,
        sqi_level=sqi_level,
        peak_snr_db=peak_snr_db,
    )
    if hrv is None:
        return None, None

    level, stress_confidence, stress_warnings = classify_stress(
        hrv, sqi_level=sqi_level
    )
    hrv_dict = {
        "rmssd": _finite_float(hrv.rmssd),
        "sdnn": _finite_float(hrv.sdnn),
        "pnn50": _finite_float(hrv.pnn50),
        "lf_hf": _finite_float(hrv.lf_hf_ratio),
        "mean_hr": _finite_float(hrv.mean_hr),
        "ibi_ms": _to_native(hrv.ibi_ms),
    }
    stress_dict = {
        "level": str(level).lower(),
        "confidence": _finite_float(stress_confidence),
        "warnings": list(stress_warnings),
    }
    return hrv_dict, stress_dict

def process_member2_measurement(
    roi_rgb_signals: Iterable,
    *,
    fps: float,
    face_detection_rate: float,
    duration_seconds: float,
    include_adaptive_recommendation: bool = True,
) -> dict[str, Any]:
    """
    Public service interface for Member 2's signal-processing module.

    Selection policy:
      1. Use candidate consensus when at least two valid candidate
         features are available.
      2. Fall back to the original pipeline final BPM otherwise.
      3. Preserve the original final BPM separately for comparison.

    This is an experimental selection change, not a guarantee of
    better accuracy on new recordings.
    """
    try:
        fps = float(fps)
        face_detection_rate = float(face_detection_rate)
        duration_seconds = float(duration_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "FPS, face-detection rate, and duration must be numeric."
        ) from exc

    if not isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite.")

    if (
        not isfinite(face_detection_rate)
        or not 0.0 <= face_detection_rate <= 1.0
    ):
        raise ValueError(
            "Face-detection rate must be between 0 and 1."
        )

    if not isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError(
            "Duration must be finite and non-negative."
        )

    result = process_rgb_rois(roi_rgb_signals, fps)

    original_final_bpm = _valid_bpm(
        getattr(result, "final_bpm", None)
    )
    fft_bpm = _valid_bpm(getattr(result, "fft_bpm", None))
    peak_bpm = _valid_bpm(getattr(result, "peak_bpm", None))
    confidence = _finite_float(
        getattr(result, "confidence", None)
    )

    candidate_quality = _get_attribute(
        result, "candidate_quality", "quality_scores"
    )
    candidate_features = _valid_candidate_features(candidate_quality)
    consensus_bpm = _candidate_consensus(candidate_features)

    if consensus_bpm is not None:
        selected_bpm = consensus_bpm
        selection_method = "candidate_consensus"
    else:
        selected_bpm = original_final_bpm
        selection_method = "pipeline_final_fallback"

    # Keep the original pipeline result available for comparison.
    adaptive_result = _copy_result_with_final_bpm(
        result, selected_bpm
    )

    candidate_weights = _get_attribute(
        result, "candidate_weights", "weights"
    )
    bvp_signal = _get_attribute(result, "bvp", "bvp_signal")
    ibi_ms = _get_attribute(result, "ibi_ms", "ibi")
    peak_indices = _get_attribute(result, "peak_indices", "peaks")
    hrv_result, stress_result = _hrv_and_stress(
        peak_indices, bvp_signal, fps, confidence
    )
    if include_adaptive_recommendation:
        decision = recommend_for_pipeline_result(
            adaptive_result,
            face_detection_rate=face_detection_rate,
            current_duration_seconds=duration_seconds,
        )

        recommendation = decision.recommendation

        adaptive_payload = {
            "mode": "enabled",
            "action": recommendation.action,
            "reason": recommendation.reason,
            "should_display_estimate": (
                recommendation.should_display_estimate
            ),
            "displayed_bpm": decision.displayed_bpm,
            "additional_seconds": recommendation.additional_seconds,
            "recommended_duration_seconds": (
                recommendation.recommended_duration_seconds
            ),
            "confidence": recommendation.confidence,
            "quality_score": recommendation.quality_score,
            "face_detection_rate": recommendation.face_detection_rate,
            "candidate_bpm_spread": recommendation.candidate_bpm_spread,
        }
    else:
        adaptive_payload = {
            "mode": "disabled",
            "action": "not_applied",
            "reason": "Adaptive recommendations were disabled.",
            "should_display_estimate": selected_bpm is not None,
            "displayed_bpm": selected_bpm,
            "additional_seconds": 0.0,
            "recommended_duration_seconds": duration_seconds,
        }

    return {
        "heart_rate_bpm": selected_bpm,
        "selection_method": selection_method,
        "candidate_consensus_bpm": consensus_bpm,
        "pipeline_final_bpm": original_final_bpm,
        "fft_bpm": fft_bpm,
        "peak_bpm": peak_bpm,
        "confidence": confidence,
        "face_detection_rate": round(face_detection_rate, 4),
        "fps": round(fps, 4),
        "duration_seconds": round(duration_seconds, 2),
        "candidate_weights": _to_native(candidate_weights),
        "signal_quality": _to_native(candidate_quality),
        "bvp_signal": _to_native(bvp_signal) or [],
        "ibi_ms": _to_native(ibi_ms) or [],
        "peak_indices": _to_native(peak_indices) or [],
        "hrv": hrv_result,
        "stress": stress_result,
        "adaptive": adaptive_payload,
        "limitations": [
            "The candidate-consensus selection rule is experimental.",
            "Confidence is an internal quality score, not a probability of correctness.",
            "Heart-rate estimates are for research, not medical diagnosis.",
        ],
    }
