
import pytest

from src.signal_processing.device_consistency import (
    DeviceReading,
    compare_device_readings,
)


def test_similar_device_readings_are_consistent():
    result = compare_device_readings([
        DeviceReading("camera_a", 72.0, 0.90, 0.85),
        DeviceReading("camera_b", 73.0, 0.88, 0.80),
        DeviceReading("camera_c", 71.5, 0.92, 0.90),
    ])

    assert result.status == "consistent"
    assert result.readings_used == 3
    assert result.consensus_bpm is not None
    assert result.spread_bpm == pytest.approx(1.5)


def test_large_device_difference_is_inconsistent():
    result = compare_device_readings([
        DeviceReading("camera_a", 60.0, 0.90, 0.90),
        DeviceReading("camera_b", 80.0, 0.90, 0.90),
    ])

    assert result.status == "inconsistent"
    assert result.spread_bpm == pytest.approx(20.0)


def test_low_quality_device_is_excluded():
    result = compare_device_readings([
        DeviceReading("camera_a", 72.0, 0.95, 0.90),
        DeviceReading("camera_b", 73.0, 0.20, 0.25),
    ])

    assert result.status == "insufficient_readings"
    assert result.readings_used == 1
    assert result.excluded_device_ids == ("camera_b",)


def test_one_reading_is_insufficient():
    result = compare_device_readings([
        DeviceReading("camera_a", 72.0, 0.90, 0.90),
    ])

    assert result.status == "insufficient_readings"
    assert result.consensus_bpm is None


def test_duplicate_device_ids_are_rejected():
    readings = [
        DeviceReading("camera_a", 72.0, 0.90, 0.90),
        DeviceReading("camera_a", 73.0, 0.90, 0.90),
    ]

    with pytest.raises(ValueError, match="Duplicate device_id"):
        compare_device_readings(readings)


def test_bpm_outside_supported_range_is_rejected():
    with pytest.raises(ValueError, match="between 35 and 220"):
        compare_device_readings([
            DeviceReading("camera_a", 10.0, 0.90, 0.90),
            DeviceReading("camera_b", 72.0, 0.90, 0.90),
        ])


def test_invalid_quality_is_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        compare_device_readings([
            DeviceReading("camera_a", 72.0, 0.90, 1.5),
            DeviceReading("camera_b", 73.0, 0.90, 0.90),
        ])


def test_invalid_tolerance_is_rejected():
    with pytest.raises(ValueError, match="tolerance_bpm"):
        compare_device_readings(
            [
                DeviceReading("camera_a", 72.0, 0.90, 0.90),
                DeviceReading("camera_b", 73.0, 0.90, 0.90),
            ],
            tolerance_bpm=0,
        )
