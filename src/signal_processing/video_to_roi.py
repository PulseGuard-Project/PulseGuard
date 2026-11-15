from __future__ import annotations

import argparse
from pathlib import Path

from .roi_data import save_roi_rgb_data
from .roi_extractor import extract_video_rois


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract facial ROI RGB signals "
            "from a video."
        )
    )

    parser.add_argument(
        "video",
        type=str,
        help="Path to input face video.",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="models/face_landmarker.task",
        help=(
            "Path to the MediaPipe face "
            "landmarker model."
        ),
    )

    parser.add_argument(
        "--output",
        type=str,
        default="real_video_rois.npz",
        help=(
            "Output NPZ file containing ROI "
            "RGB signals."
        ),
    )

    args = parser.parse_args()

    video_path = Path(
        args.video
    )

    model_path = Path(
        args.model
    )

    output_path = Path(
        args.output
    )

    print(
        f"Video: {video_path}"
    )

    print(
        f"Model: {model_path}"
    )

    print(
        "Extracting face landmarks and ROI RGB..."
    )

    result = extract_video_rois(
        video_path=video_path,
        model_path=model_path,
    )

    save_roi_rgb_data(
        result.roi_rgb_signals,
        fps=result.fps,
        path=output_path,
    )

    print()
    print(
        "ROI extraction complete."
    )

    print(
        f"Frames: {result.frame_count}"
    )

    print(
        f"FPS: {result.fps:.2f}"
    )

    print(
        "Face detection rate: "
        f"{result.face_detection_rate * 100.0:.1f}%"
    )

    print(
        f"Saved: {output_path}"
    )

    if result.warnings:
        print()
        print(
            "Warnings:"
        )

        for warning in result.warnings:
            print(
                f"- {warning}"
            )


if __name__ == "__main__":
    main()