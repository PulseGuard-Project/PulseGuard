
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from src.signal_processing.adaptive_mode import (
    MeasurementRecommendation,
    recommend_measurement,
)


@dataclass(frozen=True)
class AdaptivePipelineDecision:
    """Adaptive recommendation alongside the pipeline's BPM estimates."""

    estimated_bpm: float | None
    displayed_bpm: float | None
    fft_bpm: float | None
    peak_bpm: float | None
    recommendation: MeasurementRecommendation


def _number(value) -> float | None:
    """Convert a value to a finite float, if possible."""
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result if isfinite(result) else None


def _read_attribute(result, names):
    """Return the first non-None attribute in a list of possible names."""
    for name in names:
        value = getattr(result, name, None)
        if value is not None:
            return value
    return None


def _quality_from_item(item) -> float | None:
    """Read a quality score from a number, dictionary, or result object."""
    if isinstance(item, dict):
        for key in ("quality", "score", "candidate_quality"):
            if key in item:
                return _number(item[key])
        return None

    value = _number(item)
    if value is not None:
        return value

    for name in ("quality", "score", "candidate_quality"):
        value = _number(getattr(item, name, None))
        if value is not None:
            return value

    return None


def _extract_quality_scores(result) -> list[float]:
    raw = _read_attribute(
        result,
        ("candidate_quality", "quality_scores", "quality"),
    )

    if raw is None:
        return []

    if isinstance(raw, dict):
        # A single quality summary or a dictionary of candidates.
        if any(
            key in raw
            for key in ("quality", "score", "candidate_quality")
        ):
            items = [raw]
        else:
            items = list(raw.values())
    elif isinstance(raw, (int, float)):
        items = [raw]
    else:
        try:
            items = list(raw)
        except TypeError:
            items = [raw]

    scores = []

    for item in items:
        score = _quality_from_item(item)

        # Invalid or out-of-range values are not treated as good quality.
        if score is not None and 0.0 <= score <= 1.0:
            scores.append(score)

    return scores


def _extract_candidate_bpms(result) -> list[float]:
    """Extract per-candidate BPM estimates where the result exposes them."""
    raw = _read_attribute(
        result,
        ("candidate_bpms", "candidate_bpm_estimates"),
    )

    bpms = []

    if raw is not None:
        if isinstance(raw, (int, float)):
            items = [raw]
        else:
            try:
                items = list(raw)
            except TypeError:
                items = [raw]

        for item in items:
            if isinstance(item, dict):
                value = next(
                    (
                        item[key]
                        for key in (
                            "bpm",
                            "dominant_bpm",
                            "estimated_bpm",
                        )
                        if key in item
                    ),
                    None,
                )
            else:
                value = item

            bpm = _number(value)
            if bpm is not None and 35.0 <= bpm <= 220.0:
                bpms.append(bpm)

    if len(bpms) >= 2:
        return bpms

    # Fallback: compare the pipeline's FFT and peak estimators.
    # This is estimator agreement, not independent ROI agreement.
    fft_bpm = _number(getattr(result, "fft_bpm", None))
    peak_bpm = _number(getattr(result, "peak_bpm", None))

    if (
        fft_bpm is not None
        and peak_bpm is not None
        and 35.0 <= fft_bpm <= 220.0
        and 35.0 <= peak_bpm <= 220.0
    ):
        return [fft_bpm, peak_bpm]

    return bpms


def recommend_for_pipeline_result(
    processing_result,
    *,
    face_detection_rate: float,
    current_duration_seconds: float,
    quality_scores: Iterable[float] | None = None,
    candidate_bpms: Iterable[float | None] | None = None,
    **thresholds,
) -> AdaptivePipelineDecision:
    """
    Apply Adaptive Measurement Mode to a signal-processing result.

    The existing BPM pipeline is not modified. Optional quality and
    candidate estimates can be supplied explicitly or extracted from
    the result when its attributes are available.
    """
    confidence = _number(
        getattr(processing_result, "confidence", None)
    )

    if confidence is None:
        raise ValueError(
            "The pipeline result must expose a finite confidence score."
        )

    estimated_bpm = _number(
        getattr(processing_result, "final_bpm", None)
    )
    fft_bpm = _number(
        getattr(processing_result, "fft_bpm", None)
    )
    peak_bpm = _number(
        getattr(processing_result, "peak_bpm", None)
    )

    if quality_scores is None:
        effective_quality_scores = _extract_quality_scores(
            processing_result
        )
    else:
        effective_quality_scores = list(quality_scores)

    if candidate_bpms is None:
        effective_candidate_bpms = _extract_candidate_bpms(
            processing_result
        )
    else:
        effective_candidate_bpms = list(candidate_bpms)

    recommendation = recommend_measurement(
        confidence=confidence,
        quality_scores=effective_quality_scores,
        face_detection_rate=face_detection_rate,
        candidate_bpms=effective_candidate_bpms,
        current_duration_seconds=current_duration_seconds,
        **thresholds,
    )

    return AdaptivePipelineDecision(
        estimated_bpm=estimated_bpm,
        displayed_bpm=(
            estimated_bpm
            if recommendation.should_display_estimate
            else None
        ),
        fft_bpm=fft_bpm,
        peak_bpm=peak_bpm,
        recommendation=recommendation,
    )
