import numpy as np

from src.signal_processing.evaluation import (
    create_synthetic_rgb,
    evaluate_single_condition,
    run_benchmark,
    summarize_results,
)


def test_synthetic_rgb_shape():
    signal = create_synthetic_rgb(
        bpm=72,
        duration=10,
    )

    assert signal.ndim == 2
    assert signal.shape[1] == 3
    assert len(signal) == 300


def test_clean_condition():
    result = evaluate_single_condition(
        target_bpm=72,
        noise_std=0.0,
    )

    assert result.success
    assert result.estimated_bpm is not None
    assert result.absolute_error is not None
    assert result.absolute_error < 5.0


def test_benchmark_returns_results():
    results = run_benchmark(
        target_bpms=[60.0, 72.0],
        noise_levels=[0.0],
    )

    assert len(results) == 2

    for result in results:
        assert result.target_bpm in [
            60.0,
            72.0,
        ]


def test_summary_contains_metrics():
    results = run_benchmark(
        target_bpms=[60.0, 72.0],
        noise_levels=[0.0],
    )

    summary = summarize_results(
        results
    )

    assert "mae_bpm" in summary
    assert "rmse_bpm" in summary
    assert "valid_rate" in summary
    assert "mean_confidence" in summary

    assert 0.0 <= summary["valid_rate"] <= 1.0