
import pytest

from src.signal_processing.adaptive_mode import recommend_measurement


def good_measurement(**overrides):
    arguments = {
        "confidence": 0.90,
        "quality_scores": [0.80, 0.85, 0.90],
        "face_detection_rate": 0.95,
        "candidate_bpms": [70.0, 72.0, 71.0],
        "current_duration_seconds": 30.0,
    }
    arguments.update(overrides)
    return recommend_measurement(**arguments)


def test_good_measurement_is_accepted():
    result = good_measurement()

    assert result.action == "accept"
    assert result.should_display_estimate is True
    assert result.additional_seconds == 0.0


def test_short_measurement_is_extended_to_minimum():
    result = good_measurement(current_duration_seconds=10.0)

    assert result.action == "continue"
    assert result.recommended_duration_seconds == 20.0
    assert result.additional_seconds == 10.0


def test_low_confidence_recommends_more_video():
    result = good_measurement(
        confidence=0.40,
        current_duration_seconds=30.0,
    )

    assert result.action == "continue"
    assert result.recommended_duration_seconds == 45.0
    assert result.should_display_estimate is False


def test_very_low_face_detection_recommends_retry():
    result = good_measurement(face_detection_rate=0.35)

    assert result.action == "retry"
    assert "framing" in result.reason.lower()


def test_poor_quality_at_maximum_duration_recommends_retry():
    result = good_measurement(
        confidence=0.30,
        quality_scores=[0.10, 0.15],
        current_duration_seconds=60.0,
    )

    assert result.action == "retry"
    assert result.recommended_duration_seconds == 60.0


def test_disagreeing_candidates_recommend_more_video():
    result = good_measurement(
        candidate_bpms=[60.0, 85.0, 72.0],
    )

    assert result.action == "continue"
    assert "disagree" in result.reason.lower()


def test_no_candidate_consensus_at_maximum_recommends_retry():
    result = good_measurement(
        candidate_bpms=[None],
        current_duration_seconds=60.0,
    )

    assert result.action == "retry"
    assert "two valid candidate" in result.reason.lower()


def test_quality_scores_must_be_between_zero_and_one():
    with pytest.raises(ValueError):
        good_measurement(quality_scores=[0.8, 1.2])


def test_confidence_must_be_between_zero_and_one():
    with pytest.raises(ValueError):
        good_measurement(confidence=1.5)


def test_maximum_duration_cannot_be_less_than_minimum():
    with pytest.raises(ValueError):
        good_measurement(
            min_duration_seconds=30.0,
            max_duration_seconds=20.0,
        )


def test_duration_extension_never_exceeds_maximum():
    result = good_measurement(
        confidence=0.30,
        current_duration_seconds=55.0,
        max_duration_seconds=60.0,
    )

    assert result.action == "continue"
    assert result.recommended_duration_seconds == 60.0
    assert result.additional_seconds == 5.0
