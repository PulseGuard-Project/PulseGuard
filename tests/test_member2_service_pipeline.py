
import json

import numpy as np

from src.signal_processing.member2_service import (
    process_member2_measurement,
)


def make_synthetic_rgb_roi(
    fps=30.0,
    duration_seconds=30.0,
    bpm=72.0,
    phase_shift=0.0,
    seed=42,
):
    """
    Generate a deterministic RGB time series with a synthetic
    pulse-like signal. This exercises the actual processing pipeline;
    it is not a replacement for real-person validation.
    """
    rng = np.random.default_rng(seed)

    frame_count = int(fps * duration_seconds)
    time = np.arange(frame_count, dtype=np.float64) / fps
    frequency = bpm / 60.0

    pulse = (
        np.sin(2.0 * np.pi * frequency * time + phase_shift)
        + 0.12 * np.sin(
            4.0 * np.pi * frequency * time + phase_shift
        )
    )

    # Relative RGB modulation: green is strongest, as commonly
    # expected for a simulated facial rPPG signal.
    baseline = np.array([140.0, 115.0, 95.0])
    modulation = np.array([0.0010, 0.0025, 0.0015])

    rgb = baseline[None, :] * (
        1.0 + pulse[:, None] * modulation[None, :]
    )

    # Small independent sensor noise and a slow illumination change.
    rgb += rng.normal(0.0, 0.025, size=rgb.shape)
    illumination = 0.002 * np.sin(
        2.0 * np.pi * 0.10 * time + phase_shift
    )
    rgb += baseline[None, :] * illumination[:, None]

    return rgb.astype(np.float64)


def test_service_runs_actual_signal_processing_pipeline():
    fps = 30.0
    duration = 30.0

    roi_signals = [
        make_synthetic_rgb_roi(
            fps=fps,
            duration_seconds=duration,
            bpm=72.0,
            phase_shift=phase,
            seed=seed,
        )
        for phase, seed in [
            (0.0, 42),
            (0.08, 43),
            (-0.06, 44),
        ]
    ]

    result = process_member2_measurement(
        roi_signals,
        fps=fps,
        face_detection_rate=0.95,
        duration_seconds=duration,
    )

    # Confirm that the expected public output fields exist.
    assert "heart_rate_bpm" in result
    assert "confidence" in result
    assert "signal_quality" in result
    assert "adaptive" in result
    assert "limitations" in result

    # Confidence should be finite when the pipeline returns it.
    if result["confidence"] is not None:
        assert np.isfinite(result["confidence"])

    # BPM may be None if the pipeline cannot obtain a valid estimate.
    bpm = result["heart_rate_bpm"]
    if bpm is not None:
        assert 35.0 <= bpm <= 220.0

    # Ensure the returned structure can be serialized for an API.
    encoded = json.dumps(result, allow_nan=False)
    assert isinstance(encoded, str)
    assert len(encoded) > 0
