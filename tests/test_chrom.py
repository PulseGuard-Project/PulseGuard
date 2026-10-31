import numpy as np
import pytest

from src.signal_processing.chrom import extract_chrom


def make_rgb_signal(fps=30, duration=10, bpm=72):
    t = np.arange(int(fps * duration)) / fps
    heart = 0.01 * np.sin(2 * np.pi * (bpm / 60.0) * t)

    rgb = np.column_stack([
        100 + 1.2 * heart,
        120 + 2.0 * heart,
        90 + 0.8 * heart,
    ])

    return rgb


def test_chrom_output_length():
    rgb = make_rgb_signal()

    result = extract_chrom(rgb, fps=30)

    assert len(result) == len(rgb)


def test_chrom_output_is_1d():
    rgb = make_rgb_signal()

    result = extract_chrom(rgb, fps=30)

    assert result.ndim == 1


def test_chrom_not_all_zero():
    rgb = make_rgb_signal()

    result = extract_chrom(rgb, fps=30)

    assert np.std(result) > 0


def test_chrom_invalid_shape():
    with pytest.raises(ValueError):
        extract_chrom(np.ones(100), fps=30)