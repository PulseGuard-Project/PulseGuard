import cv2
import numpy as np
import pytest

from roi_extractor import (FrameROI, MIN_USABLE_FRAMES, build_roi_signals,
                           extract_video)


def make_rgb(n=100):
    """Smooth positive data, shape (N, 3, 3): frame, region, R/G/B."""
    base = np.linspace(100, 200, n)
    return (base[:, None, None]
            + np.arange(3)[None, :, None] * 10
            + np.arange(3)[None, None, :])


def all_found(n=100):
    return np.ones(n, dtype=bool)


def test_clean_data_is_returned_unchanged():
    rgb = make_rgb()
    result = build_roi_signals(rgb, all_found(), fps=30)
    assert len(result.roi_rgb_signals) == 3
    for r in range(3):
        assert np.allclose(result.roi_rgb_signals[r], rgb[:, r, :])
    assert result.face_detection_rate == 1.0
    assert result.valid_frame_rate == 1.0
    assert result.warnings == []
    assert result.used_frames == 100
    assert result.duration_seconds == pytest.approx(100 / 30)


def test_short_gap_is_filled_by_straight_line():
    rgb = make_rgb()
    broken = rgb.copy()
    broken[40:43, 0, :] = np.nan          # 3 frames missing in region 0
    result = build_roi_signals(broken, all_found(), fps=30)
    assert np.allclose(result.roi_rgb_signals[0], rgb[:, 0, :])  # ramp is recovered
    assert result.filled_frames == 3
    assert any("Filled" in w for w in result.warnings)


def test_long_gap_is_rejected():
    broken = make_rgb()
    broken[40:50, 1, :] = np.nan          # 10 frames; limit at 30 fps is 6
    with pytest.raises(ValueError, match="gap"):
        build_roi_signals(broken, all_found(), fps=30)


def test_missing_frames_at_the_ends_are_trimmed():
    rgb = make_rgb()
    rgb[:5] = np.nan
    rgb[-7:] = np.nan
    found = all_found()
    found[:5] = False
    found[-7:] = False
    result = build_roi_signals(rgb, found, fps=30)
    assert result.trimmed_start == 5 and result.trimmed_end == 7
    assert result.used_frames == 88
    assert result.roi_rgb_signals[0].shape == (88, 3)
    assert result.face_detection_rate == pytest.approx(0.88)
    assert any("Trimmed" in w for w in result.warnings)


def test_all_missing_is_rejected():
    rgb = np.full((100, 3, 3), np.nan)
    with pytest.raises(ValueError, match="all three"):
        build_roi_signals(rgb, np.zeros(100, dtype=bool), fps=30)


def test_too_few_usable_frames_is_rejected():
    n = MIN_USABLE_FRAMES - 10
    with pytest.raises(ValueError, match="usable"):
        build_roi_signals(make_rgb(n), all_found(n), fps=30)


def test_output_satisfies_member2_input_rules():
    # Rules copied from Member 2's roi_adapter.py; replace with the real adapter after merging.
    rgb = make_rgb()
    rgb[40:43, 2, :] = np.nan
    result = build_roi_signals(rgb, all_found(), fps=30)
    lengths = set()
    for signal in result.roi_rgb_signals:
        assert signal.ndim == 2 and signal.shape[1] == 3
        assert len(signal) >= 30
        assert np.all(np.isfinite(signal))
        assert np.all(signal > 0)
        lengths.add(len(signal))
    assert len(lengths) == 1


def test_the_two_rates_can_differ():
    rgb = make_rgb()
    rgb[10:13, 1, :] = np.nan             # face found, but one region failed
    result = build_roi_signals(rgb, all_found(), fps=30)
    assert result.face_detection_rate == 1.0
    assert result.valid_frame_rate == pytest.approx(0.97)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        build_roi_signals(np.ones((10, 3)), np.ones(10, dtype=bool), fps=30)
    with pytest.raises(ValueError):
        build_roi_signals(make_rgb(), np.ones(5, dtype=bool), fps=30)
    with pytest.raises(ValueError):
        build_roi_signals(make_rgb(), all_found(), fps=0)

class FakeExtractor:
    """Pretends to be ROIExtractor: returns the frame's mean colour for every region."""
    def extract(self, frame_bgr):
        b, g, r = frame_bgr.reshape(-1, 3).mean(axis=0)
        return FrameROI(True, np.tile([r, g, b], (3, 1)), {}, [])


def write_video(path, n=40, fps=30, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        writer.write(np.full((size[1], size[0], 3), 60 + i * 3, dtype=np.uint8))
    writer.release()


def test_extract_video_reads_frames_and_fps(tmp_path):
    path = tmp_path / "clip.mp4"
    write_video(path)
    result = extract_video(path, extractor=FakeExtractor())
    assert result.frame_count == 40
    assert result.fps == pytest.approx(30, abs=0.5)
    assert [s.shape for s in result.roi_rgb_signals] == [(40, 3)] * 3
    assert result.roi_rgb_signals[0][0, 0] < result.roi_rgb_signals[0][-1, 0]


def test_extract_video_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_video("no_such_file.mp4", extractor=FakeExtractor())


def test_extract_video_unreadable_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_text("this is not a video")
    with pytest.raises(RuntimeError):
        extract_video(bad, extractor=FakeExtractor())