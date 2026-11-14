
from types import SimpleNamespace

import numpy as np

from src.signal_processing import member2_service


def build_result(candidate_quality):
    return SimpleNamespace(
        final_bpm=77.1,
        fft_bpm=78.2,
        peak_bpm=78.2,
        confidence=0.90,
        candidate_quality=candidate_quality,
        candidate_weights=[1 / 6] * 6,
        bvp_signal=np.array([0.1, 0.2, -0.1]),
        ibi_ms=np.array([800.0, 810.0]),
        peak_indices=np.array([10, 35, 60]),
    )


def good_candidate(bpm):
    return {
        "dominant_bpm": bpm,
        "quality": 0.80,
        "temporal_stability": 0.90,
        "spectral_quality": 0.75,
    }


def test_consensus_is_selected_when_enough_candidates_exist(monkeypatch):
    candidates = [
        good_candidate(74.5),
        good_candidate(75.0),
        good_candidate(75.0),
        good_candidate(75.5),
        good_candidate(76.0),
        good_candidate(110.0),
    ]

    result = build_result(candidates)

    monkeypatch.setattr(
        member2_service,
        "process_rgb_rois",
        lambda rois, fps: result,
    )

    output = member2_service.process_member2_measurement(
        [np.zeros((100, 3))] * 3,
        fps=30,
        face_detection_rate=0.95,
        duration_seconds=30,
    )

    assert output["selection_method"] == "candidate_consensus"
    assert output["candidate_consensus_bpm"] is not None
    assert output["heart_rate_bpm"] == output["candidate_consensus_bpm"]
    assert output["pipeline_final_bpm"] == 77.1


def test_original_final_is_preserved_in_response(monkeypatch):
    result = build_result([good_candidate(bpm) for bpm in [74, 75, 76]])

    monkeypatch.setattr(
        member2_service,
        "process_rgb_rois",
        lambda rois, fps: result,
    )

    output = member2_service.process_member2_measurement(
        [np.zeros((100, 3))] * 3,
        fps=30,
        face_detection_rate=0.95,
        duration_seconds=30,
    )

    assert output["pipeline_final_bpm"] == 77.1
    assert output["candidate_consensus_bpm"] is not None
    assert output["heart_rate_bpm"] != 77.1


def test_pipeline_final_is_fallback_without_candidate_features(monkeypatch):
    result = build_result([0.80, 0.85, 0.90])

    monkeypatch.setattr(
        member2_service,
        "process_rgb_rois",
        lambda rois, fps: result,
    )

    output = member2_service.process_member2_measurement(
        [np.zeros((100, 3))] * 3,
        fps=30,
        face_detection_rate=0.95,
        duration_seconds=30,
    )

    assert output["selection_method"] == "pipeline_final_fallback"
    assert output["candidate_consensus_bpm"] is None
    assert output["heart_rate_bpm"] == 77.1
