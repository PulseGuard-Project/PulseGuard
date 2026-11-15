from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RobustnessCondition:
    name: str
    noise_std: float
    illumination_strength: float
    motion_strength: float
    channel_distortion: float


def create_robust_rgb(
    bpm: float,
    fps: float = 30.0,
    duration: float = 20.0,
    condition: RobustnessCondition | None = None,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a controlled RGB signal for robustness testing.

    The clean signal contains a dominant known cardiac
    frequency. Disturbances are added afterward so that
    the clean condition remains a reliable reference.

    This is a software benchmark, not physiological
    ground truth.
    """
    if bpm <= 0:
        raise ValueError(
            "BPM must be positive."
        )

    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    if duration <= 0:
        raise ValueError(
            "Duration must be positive."
        )

    if condition is None:
        condition = RobustnessCondition(
            name="clean",
            noise_std=0.0,
            illumination_strength=0.0,
            motion_strength=0.0,
            channel_distortion=0.0,
        )

    rng = np.random.default_rng(seed)

    sample_count = int(
        round(fps * duration)
    )

    t = (
        np.arange(sample_count)
        / fps
    )

    heart_hz = bpm / 60.0

    # Dominant cardiac component.
    pulse = np.sin(
        2.0
        * np.pi
        * heart_hz
        * t
    )

    # Small second harmonic. It is intentionally
    # much weaker than the fundamental.
    harmonic = 0.03 * np.sin(
        4.0
        * np.pi
        * heart_hz
        * t
        + 0.25
    )

    cardiac = (
        pulse
        + harmonic
    )

    # Keep RGB responses different enough for
    # chrominance methods while retaining the
    # same dominant cardiac frequency.
    red = 100.0 * (
        1.0
        + 0.0055 * cardiac
    )

    green = 120.0 * (
        1.0
        + 0.0110 * cardiac
    )

    blue = 90.0 * (
        1.0
        + 0.0040 * cardiac
    )

    rgb = np.column_stack(
        [
            red,
            green,
            blue,
        ]
    )

    # --------------------------------------------
    # Illumination variation
    # --------------------------------------------
    if (
        condition.illumination_strength
        > 0.0
    ):
        illumination = (
            1.0
            + condition.illumination_strength
            * np.sin(
                2.0
                * np.pi
                * 0.18
                * t
            )
            + 0.35
            * condition.illumination_strength
            * np.sin(
                2.0
                * np.pi
                * 0.37
                * t
                + 0.7
            )
        )

        rgb *= illumination[:, None]

    # --------------------------------------------
    # Motion-like contamination
    # --------------------------------------------
    if (
        condition.motion_strength
        > 0.0
    ):
        motion = (
            np.sin(
                2.0
                * np.pi
                * 1.10
                * t
                + 0.2
            )
            + 0.6
            * np.sin(
                2.0
                * np.pi
                * 1.65
                * t
                + 0.5
            )
        )

        motion *= (
            condition.motion_strength
        )

        rgb[:, 0] += (
            1.2 * motion
        )

        rgb[:, 1] += (
            2.0 * motion
        )

        rgb[:, 2] += (
            0.9 * motion
        )

    # --------------------------------------------
    # Channel-specific distortion
    # --------------------------------------------
    if (
        condition.channel_distortion
        > 0.0
    ):
        distortion = rng.normal(
            loc=0.0,
            scale=condition.channel_distortion,
            size=rgb.shape,
        )

        distortion[:, 0] *= 1.3
        distortion[:, 1] *= 0.8
        distortion[:, 2] *= 1.6

        rgb += distortion

    # --------------------------------------------
    # General camera noise
    # --------------------------------------------
    if (
        condition.noise_std
        > 0.0
    ):
        noise = rng.normal(
            loc=0.0,
            scale=condition.noise_std,
            size=rgb.shape,
        )

        rgb += noise

    return rgb


def default_conditions() -> list[
    RobustnessCondition
]:
    """
    Standard robustness test conditions.
    """
    return [
        RobustnessCondition(
            name="clean",
            noise_std=0.0,
            illumination_strength=0.0,
            motion_strength=0.0,
            channel_distortion=0.0,
        ),
        RobustnessCondition(
            name="low_noise",
            noise_std=0.2,
            illumination_strength=0.0,
            motion_strength=0.0,
            channel_distortion=0.0,
        ),
        RobustnessCondition(
            name="medium_noise",
            noise_std=0.5,
            illumination_strength=0.0,
            motion_strength=0.0,
            channel_distortion=0.0,
        ),
        RobustnessCondition(
            name="lighting_variation",
            noise_std=0.2,
            illumination_strength=0.08,
            motion_strength=0.0,
            channel_distortion=0.0,
        ),
        RobustnessCondition(
            name="motion",
            noise_std=0.2,
            illumination_strength=0.0,
            motion_strength=1.0,
            channel_distortion=0.0,
        ),
        RobustnessCondition(
            name="mixed",
            noise_std=0.5,
            illumination_strength=0.08,
            motion_strength=0.8,
            channel_distortion=0.25,
        ),
    ]