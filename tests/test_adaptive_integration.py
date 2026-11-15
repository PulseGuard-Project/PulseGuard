
from types import SimpleNamespace

import pytest

from src.signal_processing.adaptive_integration import (
    recommend_for_pipeline_result,
)


def good_result(**overrides):
    values = {
        "confidence": 0.90,
        "final_bpm": 72.0,
        "fft_bpm": 72.0,
        "peak_bpm": 72.5,
        "candidate_quality": [0.80, 0.85, 0.90],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_good_pipeline_result_can_be_accepted():
    decision = recommend_for_pipeline_result(
        good_result(),
        face_detection_rate=0.95,
        current_duration_seconds=30.0,
    )

    assert decision.recommendation.action == "accept"
    assert decision.estimated_bpm == 72.0
    assert decision.displayed_bpm == 72.0


def test_low_confidence_hides_estimate_until_measurement_improves():
    decision = recommend_for_pipeline_result(
        good_result(confidence=0.30),
        face_detection_rate=0.95,
        current_duration_seconds=30.0,
    )

    assert decision.recommendation.action == "continue"
    assert decision.displayed_bpm is None
    assert decision.estimated_bpm == 72.0


def test_low_face_detection_requests_retry():
    decision = recommend_for_pipeline_result(
        good_result(),
        face_detection_rate=0.30,
        current_duration_seconds=30.0,
    )

    assert decision.recommendation.action == "retry"
    assert decision.displayed_bpm is None


def test_explicit_candidate_disagreement_requests_more_video():
    decision = recommend_for_pipeline_result(
        good_result(),
        face_detection_rate=0.95,
        current_duration_seconds=30.0,
        candidate_bpms=[60.0, 85.0, 72.0],
    )

    assert decision.recommendation.action == "continue"


def test_missing_quality_scores_are_not_assumed_good():
    decision = recommend_for_pipeline_result(
        good_result(candidate_quality=None),
        face_detection_rate=0.95,
        current_duration_seconds=30.0,
    )

    assert decision.recommendation.action == "continue"
    assert decision.recommendation.quality_score == 0.0


def test_missing_confidence_is_reported():
    result = SimpleNamespace(
        final_bpm=72.0,
        fft_bpm=72.0,
        peak_bpm=72.5,
    )

    with pytest.raises(ValueError, match="confidence"):
        recommend_for_pipeline_result(
            result,
            face_detection_rate=0.95,
            current_duration_seconds=30.0,
        )
