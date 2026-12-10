
from pathlib import Path

import numpy as np

from src.signal_processing.pipeline import (
    process_rgb_rois,
    _find_frequency_consensus,
)
from src.signal_processing.roi_extractor import extract_video_rois


ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    ROOT / "datasets" / "UBFC" / "api_test_5gt_30sec_lossless.avi"
)
GT_PATH = ROOT / "datasets" / "UBFC" / "5-gt" / "gtdump.xmp"
MODEL_PATH = ROOT / "models" / "face_landmarker.task"


def load_reference(path, duration_seconds):
    if not path.is_file():
        raise FileNotFoundError(f"Reference file not found: {path}")

    timestamps = []
    heart_rates = []

    with path.open("r", encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = line.strip().split(",")

            if len(parts) < 2:
                continue

            try:
                timestamp = float(parts[0])
                bpm = float(parts[1])
            except ValueError:
                continue

            if np.isfinite(timestamp) and np.isfinite(bpm):
                if 35 <= bpm <= 220:
                    timestamps.append(timestamp)
                    heart_rates.append(bpm)

    if not timestamps:
        raise ValueError("No valid reference HR rows were found.")

    timestamps = np.asarray(timestamps, dtype=np.float64)
    heart_rates = np.asarray(heart_rates, dtype=np.float64)

    relative_seconds = (timestamps - timestamps[0]) / 1000.0
    selected = (
        (relative_seconds >= 0)
        & (relative_seconds < duration_seconds)
    )

    reference_values = heart_rates[selected]

    if len(reference_values) < 10:
        raise ValueError(
            "Insufficient reference HR samples for this video window."
        )

    return float(np.median(reference_values)), len(reference_values)


def main():
    for path in (VIDEO_PATH, GT_PATH, MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Extracting facial signals from the test clip...")

    video = extract_video_rois(
        str(VIDEO_PATH),
        str(MODEL_PATH),
    )

    fps = float(video.fps)

    if fps <= 0 or not video.roi_rgb_signals:
        raise ValueError("Could not obtain valid video/ROI signals.")

    usable_frames = min(len(signal) for signal in video.roi_rgb_signals)
    duration = usable_frames / fps

    reference_bpm, sample_count = load_reference(GT_PATH, duration)

    print(f"Duration: {duration:.2f} seconds")
    print(f"FPS: {fps:.3f}")
    print(f"Face detection: {video.face_detection_rate * 100:.1f}%")
    print(f"Reference median: {reference_bpm:.2f} BPM")
    print(f"Reference samples: {sample_count}")
    print("\nRunning the existing signal-processing pipeline...")

    result = process_rgb_rois(video.roi_rgb_signals, fps)

    consensus_bpm, _ = _find_frequency_consensus(
        result.candidate_quality
    )

    estimates = {
        "Candidate consensus": consensus_bpm,
        "Final BPM": result.final_bpm,
        "FFT BPM": result.fft_bpm,
        "Peak BPM": result.peak_bpm,
    }

    print("\n" + "=" * 60)
    print("ESTIMATOR COMPARISON")
    print("=" * 60)
    print(f"Reference: {reference_bpm:.2f} BPM")

    errors = {}

    for name, value in estimates.items():
        if value is None or not np.isfinite(float(value)):
            print(f"{name:22s}: unavailable")
            continue

        value = float(value)
        error = abs(value - reference_bpm)
        errors[name] = error

        print(
            f"{name:22s}: {value:7.2f} BPM"
            f" | absolute error: {error:.2f} BPM"
        )

    print(f"\nPipeline confidence: {result.confidence:.3f}")

    if errors:
        best_name = min(errors, key=errors.get)
        print(
            f"Lowest error for this window: {best_name} "
            f"({errors[best_name]:.2f} BPM)"
        )

    print(
        "\nThis is one recording window, not enough evidence "
        "to select new production weights."
    )


if __name__ == "__main__":
    main()
