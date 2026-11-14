from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .pipeline import process_rgb_rois
from .roi_data import load_roi_rgb_data


def run_roi_file(
    path: str | Path,
) -> dict:
    """
    Load ROI RGB data and run the complete
    Member 2 signal-processing pipeline.
    """
    rois, fps = load_roi_rgb_data(
        path
    )

    result = process_rgb_rois(
        rois,
        fps=fps,
    )

    output = {
        "fps": fps,
        "roi_count": len(rois),
        "frame_count": len(rois[0]),
        "fft_bpm": result.fft_bpm,
        "peak_bpm": result.peak_bpm,
        "final_bpm": result.final_bpm,
        "ibi_count": len(
            result.ibi_ms
        ),
        "ibi_ms": [
            round(
                float(value),
                2,
            )
            for value in result.ibi_ms
        ],
        "peak_count": len(
            result.peak_indices
        ),
        "candidate_weights": [
            round(
                float(value),
                4,
            )
            for value
            in result.candidate_weights
        ],
        "candidate_quality": result.candidate_quality,
        "confidence": round(
            float(
                result.confidence
            ),
            4,
        ),
    }

    return output


def main() -> None:
    """
    Command-line entry point.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the PulseGuard Member 2 "
            "signal-processing pipeline "
            "on saved ROI RGB data."
        )
    )

    parser.add_argument(
        "roi_file",
        type=str,
        help=(
            "Path to ROI .npz file."
        ),
    )

    args = parser.parse_args()

    path = Path(
        args.roi_file
    )

    if not path.exists():
        raise SystemExit(
            f"ROI file not found: {path}"
        )

    try:
        output = run_roi_file(
            path
        )

    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        FloatingPointError,
    ) as exc:
        raise SystemExit(
            f"Signal processing failed: {exc}"
        ) from exc

    print(
        json.dumps(
            output,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()