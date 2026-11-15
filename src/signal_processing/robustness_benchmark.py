from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pipeline import process_rgb_rois
from .robustness import (
    RobustnessCondition,
    create_robust_rgb,
    default_conditions,
)


@dataclass
class RobustnessResult:
    condition: str
    target_bpm: float
    estimated_bpm: float | None
    absolute_error: float | None
    confidence: float
    success: bool
    error_message: str | None = None


def evaluate_condition(
    target_bpm: float,
    condition: RobustnessCondition,
    fps: float = 30.0,
    duration: float = 20.0,
) -> RobustnessResult:
    """
    Run the complete rPPG pipeline for one
    robustness condition.

    Pipeline failures are recorded as unsuccessful
    measurements instead of stopping the entire benchmark.
    """
    rois = [
        create_robust_rgb(
            bpm=target_bpm,
            fps=fps,
            duration=duration,
            condition=condition,
            seed=42,
        ),
        create_robust_rgb(
            bpm=target_bpm,
            fps=fps,
            duration=duration,
            condition=condition,
            seed=43,
        ),
        create_robust_rgb(
            bpm=target_bpm,
            fps=fps,
            duration=duration,
            condition=condition,
            seed=44,
        ),
    ]

    try:
        result = process_rgb_rois(
            rois,
            fps=fps,
        )

    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return RobustnessResult(
            condition=condition.name,
            target_bpm=float(target_bpm),
            estimated_bpm=None,
            absolute_error=None,
            confidence=0.0,
            success=False,
            error_message=str(exc),
        )

    estimated = result.final_bpm

    if estimated is None:
        return RobustnessResult(
            condition=condition.name,
            target_bpm=float(target_bpm),
            estimated_bpm=None,
            absolute_error=None,
            confidence=float(result.confidence),
            success=False,
            error_message=(
                "Pipeline completed but no BPM "
                "estimate was available."
            ),
        )

    error = abs(
        float(estimated)
        - float(target_bpm)
    )

    return RobustnessResult(
        condition=condition.name,
        target_bpm=float(target_bpm),
        estimated_bpm=float(estimated),
        absolute_error=float(error),
        confidence=float(result.confidence),
        success=True,
        error_message=None,
    )


def run_robustness_benchmark(
    target_bpms: list[float] | None = None,
) -> list[RobustnessResult]:
    """
    Test multiple heart rates under multiple
    acquisition conditions.
    """
    if target_bpms is None:
        target_bpms = [
            60.0,
            72.0,
            90.0,
            120.0,
        ]

    results: list[RobustnessResult] = []

    for condition in default_conditions():
        for bpm in target_bpms:
            result = evaluate_condition(
                target_bpm=bpm,
                condition=condition,
            )

            results.append(result)

    return results


def summarize_by_condition(
    results: list[RobustnessResult],
) -> dict[str, dict[str, float]]:
    """
    Calculate metrics separately for every condition.

    Failed measurements are included in valid-rate
    calculations but excluded from MAE/RMSE because
    they have no BPM estimate.
    """
    if not results:
        raise ValueError(
            "No robustness results supplied."
        )

    grouped: dict[
        str,
        list[RobustnessResult],
    ] = {}

    for result in results:
        grouped.setdefault(
            result.condition,
            [],
        ).append(result)

    summary: dict[
        str,
        dict[str, float],
    ] = {}

    for condition, values in grouped.items():
        successful = [
            value
            for value in values
            if value.success
            and value.absolute_error is not None
        ]

        total = len(values)
        successful_count = len(successful)

        valid_rate = (
            successful_count / total
            if total > 0
            else 0.0
        )

        if successful:
            errors = np.asarray(
                [
                    value.absolute_error
                    for value in successful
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

            confidence = float(
                np.mean(
                    [
                        value.confidence
                        for value in successful
                    ]
                )
            )

        else:
            mae = float("nan")
            rmse = float("nan")
            confidence = 0.0

        summary[condition] = {
            "mae_bpm": mae,
            "rmse_bpm": rmse,
            "valid_rate": float(
                valid_rate
            ),
            "mean_confidence": confidence,
        }

    return summary


def print_detailed_results(
    results: list[RobustnessResult],
) -> None:
    """
    Print every individual robustness measurement.
    """
    for result in results:
        if result.success:
            print(
                f"{result.condition:20s} "
                f"target={result.target_bpm:6.1f} "
                f"estimated={result.estimated_bpm:6.1f} "
                f"error={result.absolute_error:6.1f} "
                f"confidence={result.confidence:.3f}"
            )
        else:
            print(
                f"{result.condition:20s} "
                f"target={result.target_bpm:6.1f} "
                f"FAILED "
                f"confidence={result.confidence:.3f} "
                f"reason={result.error_message}"
            )

 
if __name__ == "__main__":
    results = run_robustness_benchmark()

    print("\n" + "=" * 65)
    print("PULSEGUARD ROBUSTNESS BENCHMARK")
    print("=" * 65)

    summary = summarize_by_condition(results)

    for condition, metrics in summary.items():
        print(f"\nCondition: {condition}")
        print(f"  MAE:              {metrics['mae_bpm']:.2f} BPM")
        print(f"  RMSE:             {metrics['rmse_bpm']:.2f} BPM")
        print(f"  Valid rate:       {metrics['valid_rate'] * 100:.2f}%")
        print(f"  Mean confidence:  {metrics['mean_confidence']:.3f}")

    print("\nDetailed results:")
    print_detailed_results(results)           