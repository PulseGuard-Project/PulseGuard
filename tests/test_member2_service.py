
from types import SimpleNamespace

import numpy as np
import pytest

from src.signal_processing import member2_service


def fake_pipeline_result(**overrides):
    values = {
        "final_bpm": 72.0,
        "fft_bpm": 72.0,
        "peak_bpm": 72.5,
        "confidence": 0.90,
        "candidate_quality": [0.80, 0.85, 0.90],
        "candidate_bpms": [72.0, 72.5, 71.8],
        "candidate_weights": [0.30, 0.35, 0.35],
        "bvp": np.array([0.1, 0.2, 0.1]),
        "ibi_ms": np.array([830.0, 845.0]),
        "peak_indices": np.array([10, 35, 60]),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def patch_pipeline(monkeypatch, result):
    monkeypatch.setattr(
        member2_service,
        "process_rgb_rois",
        lambda roi_rgb_signals, fps: result,
    )


def test_service_returns_standard_measurement_dictionary(monkeypatch):
    patch_pipeline(monkeypatch, fake_pipeline_result())

    output = member2_service.process_member2_measurement(
        [np.zeros((100, 3))] * 3,
        fps=30.0,
        face_detection_rate=0.95,
        duration_seconds=30.0,
    )

    assert output["heart_rate_bpm"] == 72.0
    assert output["fft_bpm"] == 72.0
    assert output["peak_bpm"] == 72.5
    assert output["adaptive"]["action"] == "accept"
    assert output["adaptive"]["displayed_bpm"] == 72.0


def test_low_confidence_does_not_display_estimate(monkeypatch):
    patch_pipeline(
        monkeypatch,
        fake_pipeline_result(confidence=0.30),
    )

    output = member2_service.process_member2_measurement(
        [np.zeros((100, 3))] * 3,
        fps=30.0,
        face_detection_rate=0.95,
        duration_seconds=30.0,
    )

    assert output["heart_rate_bpm"] == 72.0
    assert output["adaptive"]["action"] == "continue"
    assert output["adaptive"]["should_display_estimate"] is False
    assert output["adaptive"]["displayed_bpm"] is None


def test_disabling_adaptive_mode_preserves_bpm(monkeypatch):
    patch_pipeline(monkeypatch, fake_pipeline_result())

    output = member2_service.process_member2_measurement(
        [np.zeros((100, 3))] * 3,
        fps=30.0,
        face_detection_rate=0.95,
        duration_seconds=30.0,
        include_adaptive_recommendation=False,
    )

    assert output["heart_rate_bpm"] == 72.0
    assert output["adaptive"]["mode"] == "disabled"
    assert output["adaptive"]["displayed_bpm"] == 72.0


def test_output_vectors_are_json_friendly(monkeypatch):
    patch_pipeline(monkeypatch, fake_pipeline_result())

    output = member2_service.process_member2_measurement(
        [np.zeros((100, 3))] * 3,
        fps=30.0,
        face_detection_rate=0.95,
        duration_seconds=30.0,
    )

    assert output["bvp_signal"] == [0.1, 0.2, 0.1]
    assert output["ibi_ms"] == [830.0, 845.0]
    assert output["peak_indices"] == [10, 35, 60]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": 0},
        {"fps": -1},
        {"face_detection_rate": 1.5},
        {"face_detection_rate": -0.1},
        {"duration_seconds": -5},
    ],
)
def test_invalid_parameters_are_rejected(monkeypatch, kwargs):
    patch_pipeline(monkeypatch, fake_pipeline_result())

    parameters = {
        "fps": 30.0,
        "face_detection_rate": 0.95,
        "duration_seconds": 30.0,
    }
    parameters.update(kwargs)

    with pytest.raises(ValueError):
        member2_service.process_member2_measurement(
            [np.zeros((100, 3))] * 3,
            **parameters,
        )
