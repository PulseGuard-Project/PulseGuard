
# PulseGuard Member 2 — Signal Processing Interface Contract

## Purpose

This document defines the interface between Member 2's rPPG signal-processing
module and the rest of PulseGuard.

The module processes RGB time-series data from facial regions and returns
heart-rate estimates, confidence information, signal quality, IBI values,
and an optional adaptive measurement recommendation.

## Module

Import the public service function with:

```python
from src.signal_processing.member2_service import (
    process_member2_measurement,
)
```

## Function signature

```python
process_member2_measurement(
    roi_rgb_signals,
    *,
    fps,
    face_detection_rate,
    duration_seconds,
    include_adaptive_recommendation=True,
)
```

## Inputs

| Input | Type | Meaning |
|---|---|---|
| `roi_rgb_signals` | Iterable of arrays | One RGB time series per facial ROI |
| `fps` | Positive number | Sampling rate of the RGB time series |
| `face_detection_rate` | Number from 0 to 1 | Proportion of frames in which the face was detected |
| `duration_seconds` | Non-negative number | Duration of the measurement window |
| `include_adaptive_recommendation` | Boolean | Whether to apply adaptive recommendation logic |

Each ROI signal should have shape `(number_of_frames, 3)`, with RGB channel
values for successive video frames. All ROIs must use the same sampling
rate and represent the same time interval.

The face-detection rate must be a fraction, such as `0.95`, not a percentage
such as `95`.

## Output fields

The function returns a dictionary designed to be JSON-friendly.

| Field | Meaning |
|---|---|
| `heart_rate_bpm` | Final pipeline BPM estimate, if valid |
| `fft_bpm` | Frequency-domain BPM estimate, if valid |
| `peak_bpm` | Peak-based BPM estimate, if valid |
| `confidence` | Pipeline confidence score, if available |
| `face_detection_rate` | Supplied face-detection rate |
| `fps` | Sampling rate |
| `duration_seconds` | Measurement duration |
| `candidate_weights` | Available fusion weights |
| `signal_quality` | Available candidate quality information |
| `bvp_signal` | Blood-volume-pulse signal, if returned by the pipeline |
| `ibi_ms` | Inter-beat intervals in milliseconds, if available |
| `peak_indices` | Detected peak indices, if available |
| `adaptive` | Adaptive recommendation fields |
| `limitations` | Measurement and interpretation cautions |

## Adaptive recommendation

The `adaptive` object contains:

- `mode`: whether adaptive logic is enabled
- `action`: `accept`, `continue`, `retry`, or `not_applied`
- `reason`: explanation of the recommendation
- `should_display_estimate`: whether the estimate passes the current rules
- `displayed_bpm`: estimate allowed to be displayed, or `null`
- `additional_seconds`: suggested additional recording time
- `recommended_duration_seconds`: suggested total duration

These actions are engineering recommendations only. They are not clinically
validated decision thresholds and do not guarantee that a BPM estimate
is accurate.

## Error handling

The service raises `ValueError` when FPS, face-detection rate, or duration
is invalid, or when adaptive logic cannot read a required confidence score.

The calling application should catch errors and return a safe, understandable
response. It should not display an invalid BPM as if it were a valid result.

## Integration responsibilities

### Member 1 — Computer vision and ROI extraction

Provide aligned RGB signals for the forehead, left cheek, and right cheek,
with the appropriate sampling rate and face-detection rate.

### Member 2 — rPPG and signal processing

Process the RGB signals, estimate BPM, calculate signal quality, and return
the service output defined in this document.

### Member 3 — HRV and stress estimation

Use valid inter-beat intervals and any required signal-quality checks before
calculating HRV. Do not assume every returned IBI sequence is suitable for
HRV analysis.

### Member 4 — Application and integration

Call the service from the backend and convert the result into the API response.
The frontend should distinguish a valid estimate from a recommendation to
continue measuring or retry.

## Important limitations

- The service adapter and its tests do not, by themselves, prove that the
  entire application is integrated.
- The current UBFC evaluation covers two recordings and six windows.
- Synthetic robustness results are not equivalent to real-world accuracy.
- PulseGuard is a research prototype, not a medical device.
