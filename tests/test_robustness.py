import numpy as np

from src.signal_processing.robustness import (
    default_conditions,
    create_robust_rgb,
)


def test_default_conditions_exist():
    conditions = default_conditions()

    assert len(conditions) == 6

    names = [
        condition.name
        for condition in conditions
    ]

    assert "clean" in names
    assert "motion" in names
    assert "lighting_variation" in names
    assert "mixed" in names


def test_clean_signal_shape():
    condition = default_conditions()[0]

    rgb = create_robust_rgb(
        bpm=72,
        condition=condition,
    )

    assert rgb.shape == (
        600,
        3,
    )

    assert np.isfinite(rgb).all()


def test_noise_changes_signal():
    clean = create_robust_rgb(
        bpm=72,
        condition=default_conditions()[0],
        seed=42,
    )

    noisy = create_robust_rgb(
        bpm=72,
        condition=default_conditions()[2],
        seed=42,
    )

    assert not np.allclose(
        clean,
        noisy,
    )


def test_motion_changes_signal():
    clean = create_robust_rgb(
        bpm=72,
        condition=default_conditions()[0],
        seed=42,
    )

    motion = create_robust_rgb(
        bpm=72,
        condition=default_conditions()[4],
        seed=42,
    )

    assert not np.allclose(
        clean,
        motion,
    )


def test_different_seed_changes_noise():
    condition = default_conditions()[2]

    first = create_robust_rgb(
        bpm=72,
        condition=condition,
        seed=42,
    )

    second = create_robust_rgb(
        bpm=72,
        condition=condition,
        seed=99,
    )

    assert not np.allclose(
        first,
        second,
    )