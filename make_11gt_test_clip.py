
from pathlib import Path
import cv2

# Input video and output test clip
source = Path("datasets/UBFC/11-gt/vid.avi")
output = Path("datasets/UBFC/api_test_11gt_30sec.avi")

if not source.exists():
    raise FileNotFoundError(
        f"Video not found: {source.resolve()}\n"
        "Check that the UBFC 11-gt folder exists."
    )

output.parent.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(source))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {source}")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0 or width <= 0 or height <= 0:
    cap.release()
    raise RuntimeError("Could not read the video's FPS or dimensions.")

# Use up to the first 30 seconds.
frames_to_copy = min(total_frames, round(fps * 30))

# Keep the original aspect ratio and reduce large frames if needed.
scale = min(1.0, 640 / width, 480 / height)
new_width = max(2, round(width * scale / 2) * 2)
new_height = max(2, round(height * scale / 2) * 2)

fourcc = cv2.VideoWriter_fourcc(*"XVID")
writer = cv2.VideoWriter(
    str(output),
    fourcc,
    fps,
    (new_width, new_height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError(
        "Could not create the output video. "
        "Check that OpenCV video encoding is available."
    )

written = 0

try:
    for _ in range(frames_to_copy):
        success, frame = cap.read()

        if not success:
            break

        if frame.shape[1] != new_width or frame.shape[0] != new_height:
            frame = cv2.resize(frame, (new_width, new_height))

        writer.write(frame)
        written += 1
finally:
    cap.release()
    writer.release()

if written == 0:
    raise RuntimeError("No video frames were written.")

size_mb = output.stat().st_size / (1024 * 1024)

print("Test video created successfully!")
print(f"Output: {output.resolve()}")
print(f"Frames: {written}")
print(f"Duration: {written / fps:.2f} seconds")
print(f"FPS: {fps:.2f}")
print(f"File size: {size_mb:.2f} MiB")
