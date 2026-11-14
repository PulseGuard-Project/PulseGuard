
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


@dataclass(frozen=True)
class DeviceReading:
    """One heart-rate result from one device for the same session."""
    device_id: str
    bpm: float
    confidence: float
    quality: float


@dataclass(frozen=True)
class DeviceConsistencyResult:
    """Comparison of eligible readings from multiple devices."""
    status: str
    consensus_bpm: float | None
    spread_bpm: float | None
    max_deviation_bpm: float | None
    readings_used: int
    excluded_device_ids: tuple[str, ...]
    deviations_bpm: dict[str, float]
    explanation: str


def _validate_score(name: str, value: float) -> float:
    value = float(value)

    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1.")

    return value


def _weighted_median(values: list[float], weights: list[float]) -> float:
    """Calculate a weighted median of BPM estimates."""
    pairs = sorted(zip(values, weights), key=lambda item: item[0])
    total_weight = sum(weight for _, weight in pairs)

    if total_weight <= 0:
        raise ValueError("Total reading weight must be positive.")

    cumulative = 0.0

    for value, weight in pairs:
        cumulative += weight

        if cumulative >= total_weight / 2.0:
            return float(value)

    return float(pairs[-1][0])


def compare_device_readings(
    readings: Iterable[DeviceReading],
    *,
    tolerance_bpm: float = 5.0,
    minimum_confidence: float = 0.50,
    minimum_quality: float = 0.40,
    minimum_devices: int = 2,
) -> DeviceConsistencyResult:
    """
    Compare heart-rate readings taken by different devices.

    IMPORTANT:
    Readings should belong to the same person and approximately
    the same measurement period. Do not compare unrelated people
    or recordings and interpret their BPM difference as a device bias.

    This function checks consistency; it does not calibrate or
    automatically correct device-specific errors.
    """
    tolerance_bpm = float(tolerance_bpm)

    if not isfinite(tolerance_bpm) or tolerance_bpm <= 0:
        raise ValueError("tolerance_bpm must be a positive finite number.")

    minimum_confidence = _validate_score(
        "minimum_confidence", minimum_confidence
    )
    minimum_quality = _validate_score(
        "minimum_quality", minimum_quality
    )

    if (
        isinstance(minimum_devices, bool)
        or not isinstance(minimum_devices, int)
        or minimum_devices < 2
    ):
        raise ValueError("minimum_devices must be an integer of at least 2.")

    items = list(readings)
    seen_device_ids: set[str] = set()

    eligible: list[DeviceReading] = []
    excluded: list[str] = []

    for item in items:
        if not isinstance(item, DeviceReading):
            raise TypeError(
                "Every input must be a DeviceReading instance."
            )

        device_id = item.device_id.strip()

        if not device_id:
            raise ValueError("device_id cannot be empty.")

        if device_id in seen_device_ids:
            raise ValueError(
                f"Duplicate device_id: {device_id}. "
                "Provide at most one reading per device for this session."
            )

        seen_device_ids.add(device_id)

        bpm = float(item.bpm)
        if not isfinite(bpm) or not 35.0 <= bpm <= 220.0:
            raise ValueError(
                f"BPM for device {device_id} must be between 35 and 220."
            )

        confidence = _validate_score(
            f"confidence for {device_id}", item.confidence
        )
        quality = _validate_score(
            f"quality for {device_id}", item.quality
        )

        if (
            confidence < minimum_confidence
            or quality < minimum_quality
        ):
            excluded.append(device_id)
            continue

        eligible.append(
            DeviceReading(
                device_id=device_id,
                bpm=bpm,
                confidence=confidence,
                quality=quality,
            )
        )

    if len(eligible) < minimum_devices:
        return DeviceConsistencyResult(
            status="insufficient_readings",
            consensus_bpm=None,
            spread_bpm=None,
            max_deviation_bpm=None,
            readings_used=len(eligible),
            excluded_device_ids=tuple(excluded),
            deviations_bpm={},
            explanation=(
                f"Only {len(eligible)} eligible device reading(s); "
                f"at least {minimum_devices} are required. "
                "Collect more quality-checked measurements."
            ),
        )

    bpms = [item.bpm for item in eligible]
    weights = [
        max(item.confidence * item.quality, 1e-9)
        for item in eligible
    ]

    consensus = _weighted_median(bpms, weights)
    spread = max(bpms) - min(bpms)

    deviations = {
        item.device_id: abs(item.bpm - consensus)
        for item in eligible
    }
    max_deviation = max(deviations.values())

    if spread <= tolerance_bpm:
        status = "consistent"
        explanation = (
            f"Eligible readings span {spread:.2f} BPM, within the "
            f"configured tolerance of {tolerance_bpm:.2f} BPM."
        )
    else:
        status = "inconsistent"
        explanation = (
            f"Eligible readings span {spread:.2f} BPM, exceeding the "
            f"configured tolerance of {tolerance_bpm:.2f} BPM. "
            "Check measurement timing, signal quality, and device setup."
        )

    return DeviceConsistencyResult(
        status=status,
        consensus_bpm=consensus,
        spread_bpm=spread,
        max_deviation_bpm=max_deviation,
        readings_used=len(eligible),
        excluded_device_ids=tuple(excluded),
        deviations_bpm=deviations,
        explanation=explanation,
    )
