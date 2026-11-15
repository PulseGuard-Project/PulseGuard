
from __future__ import annotations

import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "datasets" / "UBFC"

INPUT_FILES = {
    "5-gt": DATA_DIR / "ubfc_evaluation_results.csv",
    "11-gt": DATA_DIR / "ubfc_evaluation_11-gt.csv",
}

# Initial confidence thresholds to evaluate.
THRESHOLDS = [0.00, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

SUMMARY_CSV = DATA_DIR / "adaptive_confidence_benchmark_summary.csv"
DETAIL_CSV = DATA_DIR / "adaptive_confidence_benchmark_windows.csv"


def to_float(value):
    """Convert a value to a finite float, otherwise return None."""
    if value is None or not str(value).strip():
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result if math.isfinite(result) else None


def load_results():
    """Load valid estimates from both saved evaluation CSVs."""
    rows = []

    for recording, path in INPUT_FILES.items():
        if not path.is_file():
            print(f"WARNING: Missing results file: {path}")
            continue

        with path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            reader = csv.DictReader(file)

            required = {
                "reference_bpm",
                "estimated_bpm",
                "status",
                "confidence",
            }

            if not reader.fieldnames or not required.issubset(
                set(reader.fieldnames)
            ):
                raise ValueError(
                    f"{path.name} must contain these columns: "
                    f"{', '.join(sorted(required))}"
                )

            for row in reader:
                if (row.get("status") or "").strip().lower() != "valid":
                    continue

                reference = to_float(row.get("reference_bpm"))
                estimate = to_float(row.get("estimated_bpm"))
                confidence = to_float(row.get("confidence"))

                if reference is None or estimate is None:
                    continue

                if not 35 <= reference <= 220:
                    continue

                rows.append({
                    "recording": recording,
                    "start_seconds": row.get("start_seconds", ""),
                    "end_seconds": row.get("end_seconds", ""),
                    "reference_bpm": reference,
                    "estimated_bpm": estimate,
                    "confidence": confidence,
                    "absolute_error_bpm": abs(estimate - reference),
                })

        print(f"Loaded results for {recording}: {path.name}")

    if not rows:
        raise RuntimeError(
            "No valid evaluation results were loaded. "
            "Check the CSV paths and their contents."
        )

    return rows


def calculate_metrics(rows):
    """Calculate error metrics on the rows passed to this function."""
    if not rows:
        return {
            "count": 0,
            "mae_bpm": None,
            "rmse_bpm": None,
            "mape_percent": None,
        }

    errors = [
        row["estimated_bpm"] - row["reference_bpm"]
        for row in rows
    ]

    absolute_errors = [abs(error) for error in errors]

    mae = sum(absolute_errors) / len(absolute_errors)
    rmse = math.sqrt(
        sum(error * error for error in errors) / len(errors)
    )

    percentage_errors = [
        absolute_error / row["reference_bpm"] * 100.0
        for absolute_error, row in zip(absolute_errors, rows)
        if row["reference_bpm"] > 0
    ]

    mape = (
        sum(percentage_errors) / len(percentage_errors)
        if percentage_errors
        else None
    )

    return {
        "count": len(rows),
        "mae_bpm": mae,
        "rmse_bpm": rmse,
        "mape_percent": mape,
    }


def build_benchmark(rows):
    """Compare an unfiltered baseline with confidence-gated estimates."""
    baseline = calculate_metrics(rows)
    summary_rows = []
    detail_rows = []

    print("\n" + "=" * 78)
    print("PULSEGUARD ADAPTIVE CONFIDENCE BENCHMARK")
    print("=" * 78)
    print(f"Total valid baseline estimates: {baseline['count']}")
    print(f"Baseline MAE:  {baseline['mae_bpm']:.2f} BPM")
    print(f"Baseline RMSE: {baseline['rmse_bpm']:.2f} BPM")

    for threshold in THRESHOLDS:
        accepted = [
            row for row in rows
            if row["confidence"] is not None
            and row["confidence"] >= threshold
        ]

        metrics = calculate_metrics(accepted)
        coverage = (
            100.0 * len(accepted) / len(rows)
            if rows
            else 0.0
        )

        summary_rows.append({
            "confidence_threshold": threshold,
            "total_baseline_windows": len(rows),
            "accepted_windows": metrics["count"],
            "coverage_percent": round(coverage, 2),
            "mae_bpm": (
                round(metrics["mae_bpm"], 4)
                if metrics["mae_bpm"] is not None
                else ""
            ),
            "rmse_bpm": (
                round(metrics["rmse_bpm"], 4)
                if metrics["rmse_bpm"] is not None
                else ""
            ),
            "mape_percent": (
                round(metrics["mape_percent"], 4)
                if metrics["mape_percent"] is not None
                else ""
            ),
        })

        print(
            f"\nThreshold {threshold:.2f} | "
            f"accepted {metrics['count']}/{len(rows)} "
            f"({coverage:.1f}% coverage)"
        )

        if metrics["count"]:
            print(
                f"  MAE: {metrics['mae_bpm']:.2f} BPM | "
                f"RMSE: {metrics['rmse_bpm']:.2f} BPM | "
                f"MAPE: {metrics['mape_percent']:.2f}%"
            )
        else:
            print("  No estimates accepted; error metrics unavailable.")

        for row in rows:
            confidence = row["confidence"]
            accepted_flag = (
                confidence is not None and confidence >= threshold
            )

            detail_rows.append({
                "confidence_threshold": threshold,
                "recording": row["recording"],
                "start_seconds": row["start_seconds"],
                "end_seconds": row["end_seconds"],
                "reference_bpm": round(row["reference_bpm"], 4),
                "estimated_bpm": round(row["estimated_bpm"], 4),
                "absolute_error_bpm": round(
                    row["absolute_error_bpm"], 4
                ),
                "confidence": (
                    round(confidence, 4)
                    if confidence is not None
                    else ""
                ),
                "accepted_by_confidence": accepted_flag,
            })

    return summary_rows, detail_rows


def save_csv(path, rows, columns):
    """Save dictionaries to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = load_results()
    summary_rows, detail_rows = build_benchmark(rows)

    save_csv(
        SUMMARY_CSV,
        summary_rows,
        [
            "confidence_threshold",
            "total_baseline_windows",
            "accepted_windows",
            "coverage_percent",
            "mae_bpm",
            "rmse_bpm",
            "mape_percent",
        ],
    )

    save_csv(
        DETAIL_CSV,
        detail_rows,
        [
            "confidence_threshold",
            "recording",
            "start_seconds",
            "end_seconds",
            "reference_bpm",
            "estimated_bpm",
            "absolute_error_bpm",
            "confidence",
            "accepted_by_confidence",
        ],
    )

    print("\nBenchmark files saved:")
    print(SUMMARY_CSV)
    print(DETAIL_CSV)

    print(
        "\nInterpretation: higher thresholds may reduce error by "
        "rejecting more measurements, but this reduces coverage. "
        "Compare both metrics rather than choosing a threshold "
        "from MAE alone."
    )

    print(
        "\nLimitation: this is a confidence-only offline benchmark. "
        "It does not independently validate the full adaptive policy, "
        "and six windows are too few to select a reliable production "
        "threshold."
    )


if __name__ == "__main__":
    main()


