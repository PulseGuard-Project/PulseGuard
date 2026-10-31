
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.signal_processing.roi_extractor import extract_video_rois
from src.signal_processing.pipeline import process_rgb_rois


# =========================================================
# CONFIGURATION: evaluate UBFC Dataset 1 recording 11-gt
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUBJECT_FOLDER = "11-gt"
DATA_FOLDER = PROJECT_ROOT / "datasets" / "UBFC" / SUBJECT_FOLDER

VIDEO_PATH = DATA_FOLDER / "vid.avi"
GROUND_TRUTH_PATH = DATA_FOLDER / "gtdump.xmp"
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

OUTPUT_CSV = (
    PROJECT_ROOT
    / "datasets"
    / "UBFC"
    / f"ubfc_evaluation_{SUBJECT_FOLDER}.csv"
)

WINDOW_SECONDS = 30.0
MIN_WINDOW_SECONDS = 20.0


def load_ground_truth(path: Path):
    """
    Read numeric rows from the UBFC Dataset 1 XMP file.

    Expected columns:
        timestamp_ms, heart_rate_bpm, SpO2, pulse_wave

    Times are converted to seconds relative to the first sample.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Ground-truth file not found: {path}"
        )

    records = []

    with path.open(
        "r", encoding="utf-8", errors="replace"
    ) as file:
        for line in file:
            parts = line.strip().split(",")

            if len(parts) < 4:
                continue

            try:
                values = [
                    float(value.strip())
                    for value in parts[:4]
                ]
            except ValueError:
                continue

            if np.all(np.isfinite(values)):
                records.append(values)

    if not records:
        raise ValueError(
            "No numeric rows were found in gtdump.xmp."
        )

    data = np.asarray(records, dtype=np.float64)
    data = data[np.argsort(data[:, 0])]

    times_seconds = (
        data[:, 0] - data[0, 0]
    ) / 1000.0

    # The second column is treated as the reference HR.
    reference_bpm = data[:, 1]

    valid = (
        np.isfinite(times_seconds)
        & np.isfinite(reference_bpm)
        & (reference_bpm >= 35)
        & (reference_bpm <= 220)
    )

    times_seconds = times_seconds[valid]
    reference_bpm = reference_bpm[valid]

    if len(reference_bpm) == 0:
        raise ValueError(
            "No plausible reference heart-rate values were found."
        )

    return times_seconds, reference_bpm


def optional_float(value):
    """Return a finite float, or None when unavailable."""
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result if np.isfinite(result) else None


def evaluate_windows(
    roi_signals,
    fps,
    reference_times,
    reference_bpm,
):
    """Evaluate the existing PulseGuard pipeline in time windows."""
    if fps <= 0:
        raise ValueError("Video FPS must be positive.")

    signals = [
        np.asarray(signal, dtype=np.float64)
        for signal in roi_signals
    ]

    if not signals:
        raise ValueError("No facial ROI signals were extracted.")

    for index, signal in enumerate(signals):
        if signal.ndim != 2 or signal.shape[1] != 3:
            raise ValueError(
                f"ROI {index} must have shape (frames, 3)."
            )

    frame_count = min(len(signal) for signal in signals)
    duration = frame_count / fps

    print(f"\nVideo duration: {duration:.2f} seconds")
    print(f"Video FPS: {fps:.3f}")
    print(f"ROI count: {len(signals)}")
    print(f"Window length: {WINDOW_SECONDS:.0f} seconds")

    results = []
    start = 0.0

    while start < duration:
        end = min(start + WINDOW_SECONDS, duration)

        if end - start < MIN_WINDOW_SECONDS:
            break

        frame_start = int(round(start * fps))
        frame_end = min(
            int(round(end * fps)),
            frame_count,
        )

        gt_mask = (
            (reference_times >= start)
            & (reference_times < end)
        )

        reference_values = reference_bpm[gt_mask]

        row = {
            "subject": SUBJECT_FOLDER,
            "start_seconds": round(start, 2),
            "end_seconds": round(end, 2),
            "reference_bpm": "",
            "estimated_bpm": "",
            "absolute_error_bpm": "",
            "confidence": "",
            "status": "",
            "details": "",
        }

        if len(reference_values) < 10:
            row["status"] = "skipped"
            row["details"] = (
                "Fewer than 10 reference HR samples in window"
            )
            results.append(row)
            start += WINDOW_SECONDS
            continue

        # Median makes the window reference less sensitive
        # to occasional abnormal samples.
        reference_value = float(np.median(reference_values))
        row["reference_bpm"] = round(reference_value, 2)

        window_signals = [
            signal[frame_start:frame_end]
            for signal in signals
        ]

        if any(len(signal) < 30 for signal in window_signals):
            row["status"] = "skipped"
            row["details"] = "Insufficient ROI frames"
            results.append(row)
            start += WINDOW_SECONDS
            continue

        print(f"Processing {start:.0f}-{end:.0f} seconds...")

        try:
            output = process_rgb_rois(window_signals, fps)

            estimated = optional_float(
                getattr(output, "final_bpm", None)
            )
            confidence = optional_float(
                getattr(output, "confidence", None)
            )

            if confidence is not None:
                row["confidence"] = round(confidence, 4)

            if estimated is None:
                row["status"] = "invalid_estimate"
                row["details"] = "Pipeline returned no usable BPM"
            else:
                row["estimated_bpm"] = round(estimated, 2)
                row["absolute_error_bpm"] = round(
                    abs(estimated - reference_value), 2
                )
                row["status"] = "valid"

        except Exception as exc:
            row["status"] = "error"
            row["details"] = str(exc)

        results.append(row)
        start += WINDOW_SECONDS

    return results


def save_results(path: Path, results):
    """Save evaluation results to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "subject",
        "start_seconds",
        "end_seconds",
        "reference_bpm",
        "estimated_bpm",
        "absolute_error_bpm",
        "confidence",
        "status",
        "details",
    ]

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


def print_summary(results):
    """Report errors calculated from valid estimates."""
    eligible = [
        row for row in results
        if row["reference_bpm"] != ""
    ]

    valid = [
        row for row in eligible
        if row["status"] == "valid"
        and row["estimated_bpm"] != ""
    ]

    print("\n" + "=" * 58)
    print(f"PULSEGUARD UBFC EVALUATION: {SUBJECT_FOLDER}")
    print("=" * 58)

    print(f"Windows with reference HR: {len(eligible)}")
    print(f"Valid BPM estimates:       {len(valid)}")

    if eligible:
        rate = 100.0 * len(valid) / len(eligible)
        print(f"Valid measurement rate:     {rate:.2f}%")

    if not valid:
        print("\nNo valid estimates available for calculating errors.")
    else:
        reference = np.array(
            [float(row["reference_bpm"]) for row in valid]
        )
        predicted = np.array(
            [float(row["estimated_bpm"]) for row in valid]
        )

        errors = predicted - reference
        absolute_errors = np.abs(errors)

        mae = float(np.mean(absolute_errors))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mape = float(
            np.mean(absolute_errors / reference) * 100.0
        )

        print(f"MAE:                       {mae:.2f} BPM")
        print(f"RMSE:                      {rmse:.2f} BPM")
        print(f"MAPE:                      {mape:.2f}%")

        confidence_values = [
            float(row["confidence"])
            for row in valid
            if row["confidence"] != ""
        ]

        if confidence_values:
            print(
                "Mean pipeline confidence:  "
                f"{np.mean(confidence_values):.3f}"
            )

    print("\nWindow details:")
    for row in results:
        if row["status"] == "valid":
            print(
                f"{row['start_seconds']:>5.0f}-"
                f"{row['end_seconds']:>5.0f}s | "
                f"Reference {float(row['reference_bpm']):6.2f} | "
                f"Estimate {float(row['estimated_bpm']):6.2f} | "
                f"Error {float(row['absolute_error_bpm']):5.2f} BPM"
            )
        else:
            print(
                f"{row['start_seconds']:>5.0f}-"
                f"{row['end_seconds']:>5.0f}s | "
                f"{row['status']} | {row['details']}"
            )


def main():
    print("PulseGuard UBFC-rPPG evaluation")
    print(f"Selected recording: {SUBJECT_FOLDER}")

    for path in (
        VIDEO_PATH,
        GROUND_TRUTH_PATH,
        MODEL_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found:\n{path}"
            )

    reference_times, reference_bpm = load_ground_truth(
        GROUND_TRUTH_PATH
    )

    print(f"Video: {VIDEO_PATH}")
    print(f"Ground truth: {GROUND_TRUTH_PATH}")
    print(f"Reference HR samples: {len(reference_bpm)}")
    print(
        "Median reference HR: "
        f"{np.median(reference_bpm):.2f} BPM"
    )

    print(
        "\nExtracting facial ROIs. "
        "Please wait; processing may take several minutes."
    )

    video_result = extract_video_rois(
        str(VIDEO_PATH),
        str(MODEL_PATH),
    )

    print(
        f"Face-detection rate: "
        f"{video_result.face_detection_rate * 100:.2f}%"
    )

    for warning in video_result.warnings:
        print("Warning:", warning)

    results = evaluate_windows(
        video_result.roi_rgb_signals,
        float(video_result.fps),
        reference_times,
        reference_bpm,
    )

    save_results(OUTPUT_CSV, results)
    print_summary(results)

    print(f"\nResults saved to:\n{OUTPUT_CSV}")
    print(
        "\nImportant: this result covers one recording. "
        "It is not a general accuracy claim."
    )


if __name__ == "__main__":
    main()
