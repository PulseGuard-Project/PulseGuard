
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from src.signal_processing.pipeline import (
    process_rgb_rois,
    _find_frequency_consensus,
)
from src.signal_processing.roi_extractor import extract_video_rois


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "UBFC"
MODEL_PATH = ROOT / "models" / "face_landmarker.task"

RECORDINGS = [
    {
        "name": "5-gt",
        "video": DATA_DIR / "5-gt" / "vid.avi",
        "ground_truth": DATA_DIR / "5-gt" / "gtdump.xmp",
    },
    {
        "name": "11-gt",
        "video": DATA_DIR / "11-gt" / "vid.avi",
        "ground_truth": DATA_DIR / "11-gt" / "gtdump.xmp",
    },
]

WINDOW_SECONDS = 30.0
MIN_WINDOW_SECONDS = 20.0

OUTPUT_CSV = DATA_DIR / "estimator_comparison_windows.csv"


def load_ground_truth(path: Path):
    """
    Read the same timestamp and HR columns used by our existing
    UBFC evaluation script, preserving the existing reference method.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth file not found: {path}")

    rows = []

    with path.open(
        "r", encoding="utf-8", errors="replace"
    ) as file:
        for line in file:
            parts = line.strip().split(",")

            if len(parts) < 2:
                continue

            try:
                timestamp = float(parts[0])
                bpm = float(parts[1])
            except ValueError:
                continue

            if (
                math.isfinite(timestamp)
                and math.isfinite(bpm)
                and 35.0 <= bpm <= 220.0
            ):
                rows.append((timestamp, bpm))

    if not rows:
        raise ValueError(f"No valid HR reference rows found in {path}")

    data = np.asarray(rows, dtype=np.float64)
    data = data[np.argsort(data[:, 0])]

    times_seconds = (data[:, 0] - data[0, 0]) / 1000.0
    reference_bpm = data[:, 1]

    return times_seconds, reference_bpm


def finite_value(value):
    if value is None:
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def process_recording(recording):
    name = recording["name"]
    video_path = recording["video"]
    gt_path = recording["ground_truth"]

    print("\n" + "=" * 68)
    print(f"Recording: {name}")
    print("=" * 68)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    reference_times, reference_bpm = load_ground_truth(gt_path)

    print("Extracting facial ROI signals; this may take several minutes.")

    video = extract_video_rois(
        str(video_path),
        str(MODEL_PATH),
    )

    fps = float(video.fps)

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{name}: invalid video FPS.")

    if not video.roi_rgb_signals:
        raise ValueError(f"{name}: no ROI signals extracted.")

    roi_signals = [
        np.asarray(signal, dtype=np.float64)
        for signal in video.roi_rgb_signals
    ]

    frame_count = min(len(signal) for signal in roi_signals)
    duration = frame_count / fps

    print(f"FPS: {fps:.3f}")
    print(f"Duration: {duration:.2f} seconds")
    print(
        f"Face detection: "
        f"{float(video.face_detection_rate) * 100:.1f}%"
    )

    if video.warnings:
        for warning in video.warnings:
            print(f"Warning: {warning}")

    recording_rows = []
    start = 0.0

    while start < duration:
        end = min(start + WINDOW_SECONDS, duration)

        if end - start < MIN_WINDOW_SECONDS:
            break

        first_frame = int(round(start * fps))
        last_frame = min(int(round(end * fps)), frame_count)

        reference_mask = (
            (reference_times >= start)
            & (reference_times < end)
        )
        reference_values = reference_bpm[reference_mask]

        row = {
            "recording": name,
            "start_seconds": round(start, 2),
            "end_seconds": round(end, 2),
            "reference_bpm": "",
            "consensus_bpm": "",
            "final_bpm": "",
            "fft_bpm": "",
            "peak_bpm": "",
            "confidence": "",
            "consensus_absolute_error_bpm": "",
            "final_absolute_error_bpm": "",
            "fft_absolute_error_bpm": "",
            "peak_absolute_error_bpm": "",
            "status": "",
            "details": "",
        }

        if len(reference_values) < 10:
            row["status"] = "skipped"
            row["details"] = "Insufficient reference samples"
            recording_rows.append(row)
            start += WINDOW_SECONDS
            continue

        reference = float(np.median(reference_values))
        row["reference_bpm"] = round(reference, 2)

        window_rois = [
            signal[first_frame:last_frame]
            for signal in roi_signals
        ]

        if any(len(signal) < 30 for signal in window_rois):
            row["status"] = "skipped"
            row["details"] = "Insufficient ROI frames"
            recording_rows.append(row)
            start += WINDOW_SECONDS
            continue

        print(f"Processing window {start:.0f}-{end:.0f} seconds...")

        try:
            result = process_rgb_rois(window_rois, fps)

            consensus, _ = _find_frequency_consensus(
                result.candidate_quality
            )

            estimates = {
                "consensus": finite_value(consensus),
                "final": finite_value(result.final_bpm),
                "fft": finite_value(result.fft_bpm),
                "peak": finite_value(result.peak_bpm),
            }

            row["status"] = "processed"
            row["confidence"] = round(float(result.confidence), 4)

            for key, estimate in estimates.items():
                if estimate is None:
                    continue

                row[f"{key}_bpm"] = round(estimate, 2)
                row[f"{key}_absolute_error_bpm"] = round(
                    abs(estimate - reference), 2
                )

        except Exception as exc:
            row["status"] = "error"
            row["details"] = str(exc)

        recording_rows.append(row)
        start += WINDOW_SECONDS

    return recording_rows


def summarize(rows):
    print("\n" + "=" * 68)
    print("ESTIMATOR ACCURACY COMPARISON")
    print("=" * 68)

    estimators = [
        ("consensus", "Candidate consensus"),
        ("final", "Final BPM"),
        ("fft", "FFT"),
        ("peak", "Peak-based"),
    ]

    successful_windows = [
        row for row in rows
        if row["status"] == "processed"
        and row["reference_bpm"] != ""
    ]

    print(f"Windows processed: {len(successful_windows)}")

    for key, label in estimators:
        valid = [
            row for row in successful_windows
            if row[f"{key}_bpm"] != ""
        ]

        if not valid:
            print(f"{label:24s}: no valid estimates")
            continue

        errors = np.asarray([
            float(row[f"{key}_bpm"]) - float(row["reference_bpm"])
            for row in valid
        ])

        references = np.asarray([
            float(row["reference_bpm"])
            for row in valid
        ])

        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mape = float(np.mean(np.abs(errors) / references) * 100.0)

        print(
            f"{label:24s}: "
            f"n={len(valid)}, "
            f"MAE={mae:.2f} BPM, "
            f"RMSE={rmse:.2f} BPM, "
            f"MAPE={mape:.2f}%"
        )

    paired = [
        row for row in successful_windows
        if row["consensus_absolute_error_bpm"] != ""
        and row["final_absolute_error_bpm"] != ""
    ]

    if paired:
        consensus_mae = np.mean([
            float(row["consensus_absolute_error_bpm"])
            for row in paired
        ])
        final_mae = np.mean([
            float(row["final_absolute_error_bpm"])
            for row in paired
        ])

        print("\nDirect comparison:")
        print(f"Consensus MAE: {consensus_mae:.2f} BPM")
        print(f"Final BPM MAE: {final_mae:.2f} BPM")

        if consensus_mae < final_mae:
            print(
                "Candidate consensus is better on these windows. "
                "We can test a revised final-selection rule next."
            )
        elif final_mae < consensus_mae:
            print(
                "The current final estimate is better on these windows. "
                "Do not replace it with consensus based on this benchmark."
            )
        else:
            print(
                "Both methods have equal MAE on these windows. "
                "Additional validation is needed."
            )

    print(
        "\nCaution: the sample is small, and these recordings share "
        "the same dataset setup. This comparison is a development "
        "diagnostic, not a general accuracy guarantee."
    )


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Face model not found: {MODEL_PATH}")

    all_rows = []

    for recording in RECORDINGS:
        all_rows.extend(process_recording(recording))

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    columns = list(all_rows[0].keys()) if all_rows else []

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)

    summarize(all_rows)

    print(f"\nDetailed comparison saved to:\n{OUTPUT_CSV}")


if __name__ == "__main__":
    main()

