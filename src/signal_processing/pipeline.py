from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bpm import estimate_bpm
from .chrom import extract_chrom
from .peaks import (
    detect_peaks,
    peak_based_bpm,
    peaks_to_ibi_ms,
)
from .pos import extract_pos
from .preprocessing import (
    bandpass_filter,
    normalize_signal,
)
from .quality import candidate_quality


@dataclass
class SignalProcessingResult:
    bvp_signal: np.ndarray
    fft_bpm: float | None
    peak_bpm: float | None
    final_bpm: float | None
    peak_indices: np.ndarray
    ibi_ms: np.ndarray
    candidate_weights: list[float]
    candidate_quality: list[dict]
    confidence: float


def _prepare_rgb(
    rgb_signal: np.ndarray,
) -> np.ndarray:
    """
    Validate an RGB time-series.

    Expected shape:
        (N, 3)

    Columns:
        R, G, B

    Important:
        Raw RGB values are preserved.
        POS and CHROM perform their own
        temporal normalization.
    """
    rgb = np.asarray(
        rgb_signal,
        dtype=np.float64,
    )

    if rgb.ndim != 2:
        raise ValueError(
            "RGB signal must be 2-dimensional."
        )

    if rgb.shape[1] != 3:
        raise ValueError(
            "RGB signal must have shape (N, 3)."
        )

    if len(rgb) < 30:
        raise ValueError(
            "RGB signal is too short."
        )

    if not np.all(
        np.isfinite(rgb)
    ):
        raise ValueError(
            "RGB signal contains NaN or infinite values."
        )

    # RGB camera measurements should normally
    # be positive. We do not modify the data here.
    if np.any(rgb <= 0):
        raise ValueError(
            "RGB signal must contain positive values."
        )

    return rgb


def process_roi(
    rgb_signal: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Process one facial ROI using POS and CHROM.

    Raw RGB values are sent directly to POS/CHROM.
    Their internal temporal normalization is preserved.

    Returns:
        POS BVP
        CHROM BVP
    """
    rgb = _prepare_rgb(
        rgb_signal
    )

    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    # -------------------------------------------------
    # IMPORTANT:
    #
    # Do NOT detrend each RGB channel before POS/CHROM.
    #
    # POS and CHROM use normalized RGB values internally.
    # Removing the RGB baseline first can destroy the
    # information required by that normalization.
    # -------------------------------------------------

    pos_bvp = extract_pos(
        rgb,
        fps=fps,
    )

    chrom_bvp = extract_chrom(
        rgb,
        fps=fps,
    )

    # Band-pass the extracted BVP signals.
    pos_bvp = bandpass_filter(
        pos_bvp,
        fps=fps,
        low_hz=0.7,
        high_hz=3.5,
    )

    chrom_bvp = bandpass_filter(
        chrom_bvp,
        fps=fps,
        low_hz=0.7,
        high_hz=3.5,
    )

    # Normalize candidate BVP signals before fusion.
    pos_bvp = normalize_signal(
        pos_bvp
    )

    chrom_bvp = normalize_signal(
        chrom_bvp
    )

    return (
        pos_bvp,
        chrom_bvp,
    )


def _weighted_median(
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    """
    Calculate a weighted median.
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    if len(values) == 0:
        raise ValueError(
            "No values supplied."
        )

    if len(values) != len(weights):
        raise ValueError(
            "Values and weights must have the same length."
        )

    order = np.argsort(
        values
    )

    values = values[order]
    weights = weights[order]

    total = np.sum(
        weights
    )

    if total <= 1e-12:
        return float(
            np.median(values)
        )

    cumulative = np.cumsum(
        weights
    )

    index = np.searchsorted(
        cumulative,
        0.5 * total,
    )

    index = min(
        index,
        len(values) - 1,
    )

    return float(
        values[index]
    )


def _find_frequency_consensus(
    candidate_features: list[dict],
) -> tuple[float, list[float]]:
    """
    Find the BPM supported by the strongest
    group of candidate signals.

    Candidates contribute according to:

        signal quality
        × temporal stability
    """
    bpms = []
    base_weights = []

    for feature in candidate_features:
        bpm = feature.get(
            "dominant_bpm"
        )

        if bpm is None:
            continue

        quality = float(
            feature.get(
                "quality",
                0.0,
            )
        )

        stability = float(
            feature.get(
                "temporal_stability",
                0.0,
            )
        )

        weight = (
            max(
                quality,
                0.01,
            )
            * max(
                stability,
                0.01,
            )
        )

        bpms.append(
            float(bpm)
        )

        base_weights.append(
            float(weight)
        )

    if not bpms:
        raise ValueError(
            "No candidate has a valid BPM."
        )

    bpms_array = np.asarray(
        bpms,
        dtype=np.float64,
    )

    base_weights_array = np.asarray(
        base_weights,
        dtype=np.float64,
    )

    cluster_radius = 12.0

    best_score = -np.inf
    best_center = None
    best_mask = None

    for center in bpms_array:
        distance = np.abs(
            bpms_array - center
        )

        mask = (
            distance
            <= cluster_radius
        )

        proximity = np.exp(
            -distance / 8.0
        )

        score = np.sum(
            base_weights_array
            * proximity
            * mask
        )

        if score > best_score:
            best_score = float(
                score
            )

            best_center = float(
                center
            )

            best_mask = mask

    if best_center is None:
        best_center = float(
            np.median(bpms_array)
        )

    if best_mask is None:
        best_mask = np.ones(
            len(bpms_array),
            dtype=bool,
        )

    selected_bpms = bpms_array[
        best_mask
    ]

    selected_weights = (
        base_weights_array[
            best_mask
        ]
    )

    selected_distances = np.abs(
        selected_bpms
        - best_center
    )

    selected_weights = (
        selected_weights
        * np.exp(
            -selected_distances
            / 8.0
        )
    )

    consensus_bpm = _weighted_median(
        selected_bpms,
        selected_weights,
    )

    consensus_bpm = (
        round(
            consensus_bpm
            * 2.0
        )
        / 2.0
    )

    support_scores = []

    for feature in candidate_features:
        bpm = feature.get(
            "dominant_bpm"
        )

        if bpm is None:
            support_scores.append(
                0.0
            )

            continue

        difference = abs(
            float(bpm)
            - consensus_bpm
        )

        support = np.exp(
            -difference / 10.0
        )

        if difference > 30.0:
            support *= 0.2

        support_scores.append(
            float(
                np.clip(
                    support,
                    0.0,
                    1.0,
                )
            )
        )

    return (
        float(consensus_bpm),
        support_scores,
    )


def _adaptive_fusion(
    candidates: list[np.ndarray],
    candidate_features: list[dict],
    consensus_bpm: float,
    consensus_support: list[float],
) -> tuple[np.ndarray, list[float]]:
    """
    Adaptive quality-aware BVP fusion.

    Weight =
        quality
        × temporal stability
        × frequency agreement
        × consensus support
    """
    if not candidates:
        raise ValueError(
            "No candidates to fuse."
        )

    normalized_candidates = []

    for candidate in candidates:
        x = np.asarray(
            candidate,
            dtype=np.float64,
        )

        if x.ndim != 1:
            raise ValueError(
                "Candidate must be 1-dimensional."
            )

        if not np.all(
            np.isfinite(x)
        ):
            raise ValueError(
                "Candidate contains invalid values."
            )

        std = np.std(x)

        if std < 1e-12:
            raise ValueError(
                "Candidate has almost no variation."
            )

        normalized_candidates.append(
            (
                x - np.mean(x)
            )
            / std
        )

    weights = []

    for feature, support in zip(
        candidate_features,
        consensus_support,
    ):
        quality = float(
            feature.get(
                "quality",
                0.0,
            )
        )

        stability = float(
            feature.get(
                "temporal_stability",
                0.0,
            )
        )

        candidate_bpm = feature.get(
            "dominant_bpm"
        )

        if candidate_bpm is None:
            frequency_agreement = 0.0

        else:
            difference = abs(
                float(candidate_bpm)
                - consensus_bpm
            )

            frequency_agreement = float(
                np.exp(
                    -difference / 15.0
                )
            )

        weight = (
            max(
                quality,
                0.01,
            )
            * max(
                stability,
                0.01,
            )
            * max(
                frequency_agreement,
                0.01,
            )
            * max(
                float(support),
                0.01,
            )
        )

        weights.append(
            float(weight)
        )

    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    total_weight = float(
        np.sum(weights)
    )

    if total_weight <= 1e-12:
        weights = (
            np.ones(
                len(
                    normalized_candidates
                ),
                dtype=np.float64,
            )
            / len(
                normalized_candidates
            )
        )

    else:
        weights = (
            weights
            / total_weight
        )

    fused = np.zeros_like(
        normalized_candidates[0]
    )

    for candidate, weight in zip(
        normalized_candidates,
        weights,
    ):
        fused += (
            weight
            * candidate
        )

    return (
        fused,
        weights.tolist(),
    )


def _calculate_confidence(
    candidate_features: list[dict],
    consensus_support: list[float],
    consensus_bpm: float,
    fft_bpm: float | None,
    peak_bpm: float | None,
) -> float:
    """
    Calculate confidence in [0, 1].
    """
    if not candidate_features:
        return 0.0

    quality_values = np.asarray(
        [
            float(
                feature.get(
                    "quality",
                    0.0,
                )
            )
            for feature in candidate_features
        ],
        dtype=np.float64,
    )

    support_values = np.asarray(
        consensus_support,
        dtype=np.float64,
    )

    mean_quality = float(
        np.mean(
            quality_values
        )
    )

    mean_support = float(
        np.mean(
            support_values
        )
    )

    estimator_values = []

    if fft_bpm is not None:
        estimator_values.append(
            float(fft_bpm)
        )

    if peak_bpm is not None:
        estimator_values.append(
            float(peak_bpm)
        )

    if estimator_values:
        differences = np.asarray(
            [
                abs(
                    value
                    - consensus_bpm
                )
                for value in estimator_values
            ],
            dtype=np.float64,
        )

        median_difference = float(
            np.median(
                differences
            )
        )

        estimator_agreement = float(
            np.exp(
                -median_difference
                / 15.0
            )
        )

    else:
        estimator_agreement = 0.0

    confidence = (
        0.40 * mean_quality
        + 0.35 * mean_support
        + 0.25 * estimator_agreement
    )

    return float(
        np.clip(
            confidence,
            0.0,
            1.0,
        )
    )


def process_rgb_rois(
    roi_rgb_signals: list[np.ndarray],
    fps: float,
) -> SignalProcessingResult:
    """
    Complete multi-ROI rPPG pipeline.

    Multiple RGB ROIs
        ↓
    POS + CHROM
        ↓
    Candidate BVP signals
        ↓
    Quality + stability
        ↓
    Frequency consensus
        ↓
    Adaptive fusion
        ↓
    FFT BPM + peak BPM
        ↓
    Final BPM
        ↓
    IBI
    """
    if not roi_rgb_signals:
        raise ValueError(
            "At least one ROI is required."
        )

    if fps <= 0:
        raise ValueError(
            "FPS must be positive."
        )

    candidates = []

    for roi in roi_rgb_signals:
        pos_bvp, chrom_bvp = process_roi(
            roi,
            fps=fps,
        )

        candidates.append(
            pos_bvp
        )

        candidates.append(
            chrom_bvp
        )

    candidate_features = [
        candidate_quality(
            candidate,
            fps,
        )
        for candidate in candidates
    ]

    consensus_bpm, consensus_support = (
        _find_frequency_consensus(
            candidate_features
        )
    )

    fused, candidate_weights = (
        _adaptive_fusion(
            candidates,
            candidate_features,
            consensus_bpm,
            consensus_support,
        )
    )

    fused = bandpass_filter(
        fused,
        fps=fps,
        low_hz=0.7,
        high_hz=3.5,
    )

    fused = normalize_signal(
        fused
    )

    fft_bpm = estimate_bpm(
        fused,
        fps=fps,
    )

    peak_max_bpm = min(
        200.0,
        max(
            90.0,
            consensus_bpm * 1.45,
        ),
    )

    peaks = detect_peaks(
        fused,
        fps=fps,
        max_bpm=peak_max_bpm,
    )

    peak_bpm = peak_based_bpm(
        peaks,
        fps=fps,
    )

    ibi_ms = peaks_to_ibi_ms(
        peaks,
        fps=fps,
    )

    # Consensus is our primary estimate.
    final_bpm = consensus_bpm

    # Refine only when supporting estimators
    # reasonably agree with the consensus.
    refinement_values = [
        (
            fft_bpm,
            0.30,
        ),
        (
            peak_bpm,
            0.20,
        ),
    ]

    refinement_sum = 0.0
    refinement_weight = 0.0

    for estimate, weight in refinement_values:
        if estimate is None:
            continue

        difference = abs(
            float(estimate)
            - consensus_bpm
        )

        if difference <= 8.0:
            refinement_sum += (
                float(estimate)
                * weight
            )

            refinement_weight += weight

    if refinement_weight > 0.0:
        consensus_weight = 0.50

        numerator = (
            consensus_bpm
            * consensus_weight
            + refinement_sum
        )

        denominator = (
            consensus_weight
            + refinement_weight
        )

        final_bpm = (
            numerator
            / denominator
        )

    confidence = _calculate_confidence(
        candidate_features,
        consensus_support,
        consensus_bpm,
        fft_bpm,
        peak_bpm,
    )

    return SignalProcessingResult(
        bvp_signal=fused,
        fft_bpm=fft_bpm,
        peak_bpm=peak_bpm,
        final_bpm=float(
            round(
                final_bpm,
                1,
            )
        ),
        peak_indices=peaks,
        ibi_ms=ibi_ms,
        candidate_weights=candidate_weights,
        candidate_quality=candidate_features,
        confidence=confidence,
    )