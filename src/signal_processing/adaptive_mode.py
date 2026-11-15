
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


@dataclass(frozen=True)
class MeasurementRecommendation:
    action: str
    reason: str
    current_duration_seconds: float
    recommended_duration_seconds: float
    additional_seconds: float
    confidence: float
    quality_score: float
    face_detection_rate: float
    candidate_bpm_spread: float | None
    should_display_estimate: bool


def _validate_probability(name: str, value: float) -> float:
    """Validate a score or rate that should lie between zero and one."""
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc

    if not isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

    return result


def recommend_measurement(
    *,
    confidence: float,
    quality_scores: Iterable[float] = (),
    face_detection_rate: float,
    candidate_bpms: Iterable[float | None] = (),
    current_duration_seconds: float,
    min_duration_seconds: float = 20.0,
    max_duration_seconds: float = 60.0,
    extension_seconds: float = 15.0,
    confidence_threshold: float = 0.65,
    quality_threshold: float = 0.45,
    face_detection_threshold: float = 0.80,
    minimum_face_detection_rate: float = 0.50,
    bpm_agreement_tolerance: float = 10.0,
) -> MeasurementRecommendation:
    """
    Decide whether to accept, extend, or retry a measurement.

    The thresholds are configurable starting heuristics.
    They are not clinically validated and do not guarantee accuracy.

    Actions:
        accept: current result meets the configured quality rules.
        continue: collect more video before deciding.
        retry: ask the user to reposition or start a new measurement.

    Candidate BPM estimates should come from independent POS/CHROM
    and/or ROI candidates produced for the same measurement window.
    """

    confidence = _validate_probability("confidence", confidence)
    face_detection_rate = _validate_probability(
        "face_detection_rate", face_detection_rate
    )
    confidence_threshold = _validate_probability(
        "confidence_threshold", confidence_threshold
    )
    quality_threshold = _validate_probability(
        "quality_threshold", quality_threshold
    )
    face_detection_threshold = _validate_probability(
        "face_detection_threshold", face_detection_threshold
    )
    minimum_face_detection_rate = _validate_probability(
        "minimum_face_detection_rate", minimum_face_detection_rate
    )

    current = float(current_duration_seconds)
    minimum = float(min_duration_seconds)
    maximum = float(max_duration_seconds)
    extension = float(extension_seconds)
    tolerance = float(bpm_agreement_tolerance)

    if not all(isfinite(x) for x in (current, minimum, maximum, extension, tolerance)):
        raise ValueError("Durations and BPM tolerance must be finite numbers.")

    if current < 0:
        raise ValueError("Current duration cannot be negative.")
    if minimum <= 0:
        raise ValueError("Minimum duration must be positive.")
    if maximum < minimum:
        raise ValueError("Maximum duration must be at least the minimum duration.")
    if current > maximum:
        raise ValueError("Current duration cannot exceed the configured maximum.")
    if extension <= 0:
        raise ValueError("Extension duration must be positive.")
    if tolerance <= 0:
        raise ValueError("BPM agreement tolerance must be positive.")
    if minimum_face_detection_rate > face_detection_threshold:
        raise ValueError(
            "Minimum face-detection rate cannot exceed its acceptance threshold."
        )

    quality_values = []
    for value in quality_scores:
        quality_values.append(
            _validate_probability("quality score", value)
        )

    quality_score = (
        sum(quality_values) / len(quality_values)
        if quality_values
        else 0.0
    )

    valid_bpms = []
    for value in candidate_bpms:
        if value is None:
            continue

        try:
            bpm = float(value)
        except (TypeError, ValueError):
            continue

        if isfinite(bpm) and 35.0 <= bpm <= 220.0:
            valid_bpms.append(bpm)

    candidate_spread = (
        max(valid_bpms) - min(valid_bpms)
        if len(valid_bpms) >= 2
        else None
    )

    def make_recommendation(
        action: str,
        reason: str,
        recommended_duration: float,
    ) -> MeasurementRecommendation:
        recommended_duration = min(maximum, recommended_duration)
        recommended_duration = max(current, recommended_duration)

        return MeasurementRecommendation(
            action=action,
            reason=reason,
            current_duration_seconds=round(current, 2),
            recommended_duration_seconds=round(recommended_duration, 2),
            additional_seconds=round(
                max(0.0, recommended_duration - current), 2
            ),
            confidence=round(confidence, 4),
            quality_score=round(quality_score, 4),
            face_detection_rate=round(face_detection_rate, 4),
            candidate_bpm_spread=(
                round(candidate_spread, 2)
                if candidate_spread is not None
                else None
            ),
            should_display_estimate=(action == "accept"),
        )

    # Very poor face detection is more likely to need repositioning
    # than simply recording the same view for longer.
    if face_detection_rate < minimum_face_detection_rate:
        return make_recommendation(
            "retry",
            "Face detection is too low. Improve framing and lighting, "
            "then start a new measurement.",
            current,
        )

    # Always collect the minimum required measurement duration first.
    if current < minimum:
        return make_recommendation(
            "continue",
            "Collect more video to reach the minimum measurement duration.",
            minimum,
        )

    problems = []

    if confidence < confidence_threshold:
        problems.append("pipeline confidence is below threshold")

    if quality_score < quality_threshold:
        problems.append("mean candidate signal quality is below threshold")

    if face_detection_rate < face_detection_threshold:
        problems.append("face detection is inconsistent")

    if candidate_spread is None:
        problems.append("at least two valid candidate BPM estimates are needed")
    elif candidate_spread > tolerance:
        problems.append("candidate BPM estimates disagree")

    if not problems:
        return make_recommendation(
            "accept",
            "Duration, confidence, signal quality, face detection, "
            "and candidate agreement meet configured thresholds.",
            current,
        )

    if current < maximum:
        return make_recommendation(
            "continue",
            "Collect more video because " + "; ".join(problems) + ".",
            min(maximum, current + extension),
        )

    return make_recommendation(
        "retry",
        "Measurement remains below configured quality requirements at "
        "the maximum duration: " + "; ".join(problems) + ".",
        current,
    )
