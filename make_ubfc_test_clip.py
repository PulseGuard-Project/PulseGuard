
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "datasets" / "UBFC" / "5-gt" / "vid.avi"
OUTPUT = ROOT / "datasets" / "UBFC" / "api_test_5gt_30sec_lossless.avi"

MAX_SECONDS = 30
MAX_WIDTH = 480
MAX_HEIGHT = 360
MAX_UPLOAD_BYTES = 490 * 1024 * 1024


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Source video not found: {SOURCE}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(SOURCE))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {SOURCE}")

    writer = None

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not fps > 0:
            raise RuntimeError("Source video has an invalid FPS.")

        ok, first_frame = cap.read()

        if not ok or first_frame is None:
            raise RuntimeError("Could not read the first frame.")

        source_height, source_width = first_frame.shape[:2]

        scale = min(
            1.0,
            MAX_WIDTH / source_width,
            MAX_HEIGHT / source_height,
        )

        width = max(2, int(source_width * scale))
        height = max(2, int(source_height * scale))

        # Video encoders commonly require even dimensions.
        width -= width % 2
        height -= height % 2

        target_frames = round(fps * MAX_SECONDS)

        if total_frames > 0:
            target_frames = min(target_frames, total_frames)

        # Use lossless FFV1 only. Do not silently fall back to XVID.
        OUTPUT.unlink(missing_ok=True)

        writer = cv2.VideoWriter(
            str(OUTPUT),
            cv2.VideoWriter_fourcc(*"FFV1"),
            fps,
            (width, height),
        )

        if not writer.isOpened():
            writer.release()
            writer = None

            raise RuntimeError(
                "Your OpenCV video writer could not open FFV1. "
                "No lossless clip was created. Do not use XVID as a "
                "replacement for this accuracy test."
            )

        frames_written = 0

        while frames_written < target_frames:
            if frames_written == 0:
                frame = first_frame
            else:
                ok, frame = cap.read()

                if not ok or frame is None:
                    break

            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(
                    frame,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )

            writer.write(frame)
            frames_written += 1

    finally:
        if writer is not None:
            writer.release()

        cap.release()

    if not OUTPUT.is_file():
        raise RuntimeError("Output clip was not created.")

    size_bytes = OUTPUT.stat().st_size

    if size_bytes > MAX_UPLOAD_BYTES:
        raise RuntimeError(
            f"Output clip is {size_bytes / (1024 * 1024):.2f} MiB, "
            "above the safe upload limit. Do not upload this file yet."
        )

    # Verify that OpenCV can read the generated clip.
    check = cv2.VideoCapture(str(OUTPUT))

    try:
        if not check.isOpened():
            raise RuntimeError("Could not reopen the generated video.")

        output_fps = float(check.get(cv2.CAP_PROP_FPS))
        output_frames = int(check.get(cv2.CAP_PROP_FRAME_COUNT))

        ok, _ = check.read()

        if not ok:
            raise RuntimeError("Generated video contains no readable frames.")

    finally:
        check.release()

    print("High-fidelity test clip created and verified.")
    print(f"Output: {OUTPUT}")
    print(f"Encoding: FFV1 (lossless)")
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {output_fps:.3f}")
    print(f"Frames: {output_frames}")
    print(f"Duration: {output_frames / output_fps:.2f} seconds")
    print(f"Size: {size_bytes / (1024 * 1024):.2f} MiB")
    print("Reference median HR for the original first 30 seconds: 75 BPM")


if __name__ == "__main__":
    main()
