from __future__ import annotations

import numpy as np

from .quality import candidate_quality


def _normalize_candidate(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64)

    if x.ndim != 1:
        raise ValueError("Candidate must be 1-dimensional.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Candidate contains NaN or infinite values.")

    std = np.std(x)

    if std < 1e-12:
        raise ValueError("Candidate has almost no variation.")

    return (x - np.mean(x)) / std


def adaptive_fuse(
    candidates: list[np.ndarray],
    fps: float,
) -> tuple[np.ndarray, list[float]]:
    """
    Fuse multiple BVP candidates using:

        quality
        × temporal stability
        × frequency agreement

    Returns:
        fused BVP
        final candidate weights
    """
    if not candidates:
        raise ValueError("No candidates supplied.")

    if fps <= 0:
        raise ValueError("FPS must be positive.")

    arrays = [_normalize_candidate(c) for c in candidates]

    lengths = {len(x) for x in arrays}

    if len(lengths) != 1:
        raise ValueError("All candidates must have the same length.")

    features = [
        candidate_quality(signal, fps)
        for signal in arrays
    ]

    valid_bpms = [
        item["dominant_bpm"]
        for item in features
        if item["dominant_bpm"] is not None
    ]

    if not valid_bpms:
        raise ValueError("No candidate has a valid dominant BPM.")

    reference_bpm = float(np.median(valid_bpms))

    weights = []

    for item in features:
        bpm = item["dominant_bpm"]

        quality = float(item["quality"])
        stability = float(item["temporal_stability"])

        if bpm is None:
            frequency_agreement = 0.0
        else:
            difference = abs(float(bpm) - reference_bpm)

            # Exact agreement = 1.
            # Increasing frequency difference lowers the weight.
            frequency_agreement = float(
                np.exp(-difference / 20.0)
            )

        weight = (
            quality
            * stability
            * frequency_agreement
        )

        weights.append(weight)

    total_weight = float(np.sum(weights))

    if total_weight < 1e-12:
        # Fallback: equal weighting.
        normalized_weights = np.ones(
            len(arrays),
            dtype=np.float64,
        ) / len(arrays)
    else:
        normalized_weights = (
            np.asarray(weights, dtype=np.float64)
            / total_weight
        )

    fused = np.zeros_like(arrays[0])

    for signal, weight in zip(
        arrays,
        normalized_weights,
    ):
        fused += weight * signal

    return fused, normalized_weights.tolist()