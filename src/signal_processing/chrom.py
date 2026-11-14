from __future__ import annotations

import numpy as np


def _validate_rgb(rgb_signal: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb_signal, dtype=np.float64)

    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("RGB signal must have shape (N, 3).")

    if len(rgb) < 10:
        raise ValueError("RGB signal is too short.")

    if not np.all(np.isfinite(rgb)):
        raise ValueError("RGB signal contains NaN or infinite values.")

    return rgb


def extract_chrom(
    rgb_signal: np.ndarray,
    fps: float,
    window_seconds: float = 1.6,
) -> np.ndarray:
    """
    Extract a BVP signal using the CHROM method.

    Expected input:
        shape (N, 3), columns = R, G, B
    """
    rgb = _validate_rgb(rgb_signal)

    if fps <= 0:
        raise ValueError("FPS must be positive.")

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")

    n = len(rgb)
    window = max(int(round(window_seconds * fps)), 2)

    if n < window:
        window = n

    output = np.zeros(n, dtype=np.float64)
    overlap = np.zeros(n, dtype=np.float64)

    step = max(window // 2, 1)

    for start in range(0, n - window + 1, step):
        end = start + window
        segment = rgb[start:end]

        mean_rgb = np.mean(segment, axis=0)

        if np.any(mean_rgb <= 1e-12):
            continue

        normalized = segment / mean_rgb

        r = normalized[:, 0]
        g = normalized[:, 1]
        b = normalized[:, 2]

        x = 3.0 * r - 2.0 * g
        y = 1.5 * r + g - 1.5 * b

        std_y = np.std(y)

        if std_y < 1e-12:
            continue

        alpha = np.std(x) / std_y
        h = x - alpha * y

        h = h - np.mean(h)

        output[start:end] += h
        overlap[start:end] += 1.0

    valid = overlap > 0

    if not np.any(valid):
        raise ValueError("CHROM could not produce a valid signal.")

    output[valid] /= overlap[valid]

    return output