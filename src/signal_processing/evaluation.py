from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pipeline import process_rgb_rois


@dataclass
class EvaluationResult:
    target_bpm: float
    estimated_bpm: float | None
    absolute_error: float | None
    confidence: float
    success: bool


def create_synthetic_rgb(
    bpm: float,
    fps: float = 30.0,
    duration: float = 20.0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Create a synthetic RGB time-series for algorithm testing.

    Each colour channel has a slightly different pulsatile
    response and phase. This is more suitable for testing
    POS/CHROM than using exactly the same waveform in all
    channels.

    This function is for software evaluation only.
    It is not physiological ground truth.
    """
    if bpm <= 0:
        raise ValueError(
            "BPM must be positive."
        )

    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    if duration <= 0:
        raise ValueError(
            "Duration must be positive."
        )

    if noise_std < 0:
        raise ValueError(
            "noise_std cannot be negative."
        )

    rng = np.random.default_rng(seed)

    sample_count = int(
        round(fps * duration)
    )

    t = (
        np.arange(sample_count)
        / fps
    )

    heart_frequency = bpm / 60.0

    # Slightly different phase responses for R/G/B.
    phase_r = 0.00
    phase_g = 0.08
    phase_b = -0.05

    # Different pulsatile amplitudes.
    amplitude_r = 0.006
    amplitude_g = 0.012
    amplitude_b = 0.004

    # Weak harmonic gives the synthetic waveform
    # a slightly more realistic shape without
    # overwhelming the fundamental.
    harmonic_strength = 0.12

    heart_r = amplitude_r * (
        np.sin(
            2.0
            * np.pi
            * heart_frequency
            * t
            + phase_r
        )
        + harmonic_strength
        * np.sin(
            4.0
            * np.pi
            * heart_frequency
            * t
            + phase_r
            + 0.20
        )
    )

    heart_g = amplitude_g * (
        np.sin(
            2.0
            * np.pi
            * heart_frequency
            * t
            + phase_g
        )
        + harmonic_strength
        * np.sin(
            4.0
            * np.pi
            * heart_frequency
            * t
            + phase_g
            + 0.20
        )
    )

    heart_b = amplitude_b * (
        np.sin(
            2.0
            * np.pi
            * heart_frequency
            * t
            + phase_b
        )
        + harmonic_strength
        * np.sin(
            4.0
            * np.pi
            * heart_frequency
            * t
            + phase_b
            + 0.20
        )
    )

    # Small common illumination variation.
    illumination = (
        1.0
        + 0.002
        * np.sin(
            2.0
            * np.pi
            * 0.25
            * t
        )
    )

    red = (
        100.0
        * (1.0 + heart_r)
    )

    green = (
        120.0
        * (1.0 + heart_g)
    )

    blue = (
        90.0
        * (1.0 + heart_b)
    )

    rgb = np.column_stack(
        [
            red,
            green,
            blue,
        ]
    )

    rgb *= illumination[:, None]

    if noise_std > 0.0:
        noise = rng.normal(
            loc=0.0,
            scale=noise_std,
            size=rgb.shape,
        )

        rgb = rgb + noise

    return rgb


def evaluate_single_condition(
    target_bpm: float,
    noise_std: float = 0.0,
    fps: float = 30.0,
    duration: float = 20.0,
) -> EvaluationResult:
    """
    Evaluate one known BPM under one noise condition.
    """
    roi_1 = create_synthetic_rgb(
        bpm=target_bpm,
        fps=fps,
        duration=duration,
        noise_std=noise_std,
        seed=42,
    )

    roi_2 = create_synthetic_rgb(
        bpm=target_bpm,
        fps=fps,
        duration=duration,
        noise_std=noise_std,
        seed=43,
    )

    roi_3 = create_synthetic_rgb(
        bpm=target_bpm,
        fps=fps,
        duration=duration,
        noise_std=noise_std,
        seed=44,
    )

    result = process_rgb_rois(
        [
            roi_1,
            roi_2,
            roi_3,
        ],
        fps=fps,
    )

    estimated = result.final_bpm

    if estimated is None:
        return EvaluationResult(
            target_bpm=float(
                target_bpm
            ),
            estimated_bpm=None,
            absolute_error=None,
            confidence=float(
                result.confidence
            ),
            success=False,
        )

    absolute_error = abs(
        float(estimated)
        - float(target_bpm)
    )

    return EvaluationResult(
        target_bpm=float(
            target_bpm
        ),
        estimated_bpm=float(
            estimated
        ),
        absolute_error=float(
            absolute_error
        ),
        confidence=float(
            result.confidence
        ),
        success=True,
    )


def run_benchmark(
    target_bpms: list[float] | None = None,
    noise_levels: list[float] | None = None,
) -> list[EvaluationResult]:
    """
    Run the synthetic robustness benchmark.
    """
    if target_bpms is None:
        target_bpms = [
            60.0,
            72.0,
            90.0,
            120.0,
        ]

    if noise_levels is None:
        noise_levels = [
            0.0,
            0.002,
            0.005,
            0.01,
        ]

    results: list[
        EvaluationResult
    ] = []

    for noise in noise_levels:
        for bpm in target_bpms:
            result = evaluate_single_condition(
                target_bpm=bpm,
                noise_std=noise,
            )

            results.append(
                result
            )

    return results


def summarize_results(
    results: list[EvaluationResult],
) -> dict[str, float]:
    """
    Calculate benchmark statistics.
    """
    if not results:
        raise ValueError(
            "No evaluation results supplied."
        )

    successful = [
        result
        for result in results
        if result.success
        and result.absolute_error
        is not None
    ]

    successful_count = len(
        successful
    )

    total_count = len(
        results
    )

    valid_rate = (
        successful_count
        / total_count
    )

    if successful:
        errors = np.asarray(
            [
                result.absolute_error
                for result in successful
            ],
            dtype=np.float64,
        )

        mae = float(
            np.mean(errors)
        )

        rmse = float(
            np.sqrt(
                np.mean(
                    errors ** 2
                )
            )
        )

        mean_confidence = float(
            np.mean(
                [
                    result.confidence
                    for result in successful
                ]
            )
        )
    else:
        mae = float("nan")
        rmse = float("nan")
        mean_confidence = 0.0

    return {
        "total_tests": float(
            total_count
        ),
        "successful_tests": float(
            successful_count
        ),
        "valid_rate": float(
            valid_rate
        ),
        "mae_bpm": float(
            mae
        ),
        "rmse_bpm": float(
            rmse
        ),
        "mean_confidence": float(
            mean_confidence
        ),
    }