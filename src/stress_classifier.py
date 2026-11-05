"""
Stress Classification Module

Estimates a stress-related level (LOW / MODERATE / HIGH) from HRV
features. This is a wellness estimate, NOT a medical diagnosis.

Three classifiers share the same return format
    (level: str, confidence: float, warnings: List[str])

    classify_stress()              rule-based, no extra dependencies
    classify_stress_ml()           ML model, falls back to the rules
    classify_stress_personalized() compares against the user's own baseline

and estimate_stress() picks between them for the API layer.

Changes compared with the original version:
    * Confidence now measures how strongly the evidence supports the chosen
      level. Before, it grew with the stress score, so HIGH stress was
      always "more confident" than LOW. It is also reduced for short data
      and for lower signal quality (optional `sqi_level` argument).
    * The ML path no longer feeds zeros for lf / hf / tp: they are computed
      from the IBI series (hrv_analyzer.compute_band_powers). If they
      cannot be computed it falls back to the rules instead of guessing.
    * The model is loaded once and cached, the debug print is gone, and
      joblib / pandas are imported only when the ML path is used.
    * The predicted class is mapped through model.classes_ rather than
      assuming the array index equals the label.
    * New personalized classifier (per-user baseline using z-scores).
    * Rule thresholds are named constants. The defaults are the original
      values, taken from ECG-based literature; they are heuristics and
      should be tuned on your own recordings (SDNN in particular is
      naturally lower in 30-second windows).

See docs/modules/05_stress_classification.md for implementation details.
"""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.hrv_analyzer import compute_band_powers
from src.models import HRVResult

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "LOW", 1: "MODERATE", 2: "HIGH"}
_VALID_LEVELS = set(LABEL_MAP.values())

StressResult = Tuple[str, float, List[str]]

# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

# Rule-based thresholds (one point each when the condition is met)
RMSSD_LOW_MS = 25.0
SDNN_LOW_MS = 50.0
PNN50_LOW_PCT = 10.0
HR_HIGH_BPM = 90.0
LF_HF_HIGH = 2.0

HIGH_MIN_SCORE = 3
MODERATE_SCORE = 2

# Confidence adjustments
MIN_IBIS_FOR_CONFIDENCE = 10
SHORT_DATA_FACTOR = 0.85
SQI_MEDIUM_FACTOR = 0.90
SQI_LOW_CONFIDENCE_CAP = 0.30

# ML
DEFAULT_MODEL_PATH = "models/stress_classifier.pkl"
ML_FEATURE_ORDER = ["hr", "rmssd", "pnn50", "lf", "hf", "lf_hf", "tp", "sdrr"]

# Personalized baseline
BASELINE_MIN_READINGS = 3
BASELINE_FULL_STRENGTH_READINGS = 10
PERSONAL_MODERATE_Z = 0.75
PERSONAL_HIGH_Z = 1.50
Z_CLIP = 3.0
# (relative floor, absolute floor) for the baseline spread of each metric
_STD_FLOORS = {
    "rmssd": (0.10, 5.0),
    "sdnn": (0.10, 5.0),
    "pnn50": (0.10, 3.0),
    "hr": (0.05, 3.0),
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _adjust_confidence(
    confidence: float,
    warnings: List[str],
    n_ibi: int,
    sqi_level: Optional[str],
) -> float:
    """Lower the confidence for short data and for poor signal quality."""
    if n_ibi < MIN_IBIS_FOR_CONFIDENCE:
        confidence *= SHORT_DATA_FACTOR
        warnings.append("Limited data - stress estimate may be unreliable.")

    if sqi_level == "MEDIUM":
        confidence *= SQI_MEDIUM_FACTOR
    elif sqi_level == "LOW":
        confidence = min(confidence, SQI_LOW_CONFIDENCE_CAP)
        warnings.append("Low signal quality - stress estimate is not reliable.")

    return round(float(np.clip(confidence, 0.0, 1.0)), 3)


# ---------------------------------------------------------------------------
# 1. Rule-based classifier
# ---------------------------------------------------------------------------

def _rule_score(hrv: HRVResult) -> Tuple[int, int]:
    """Return (points scored, number of criteria that could be evaluated)."""
    score = 0
    available = 4  # RMSSD, SDNN, pNN50, HR are always available

    if hrv.rmssd < RMSSD_LOW_MS:
        score += 1
    if hrv.sdnn < SDNN_LOW_MS:
        score += 1
    if hrv.pnn50 < PNN50_LOW_PCT:
        score += 1
    if hrv.mean_hr > HR_HIGH_BPM:
        score += 1

    if hrv.lf_hf_ratio is not None:
        available += 1
        if hrv.lf_hf_ratio > LF_HF_HIGH:
            score += 1

    return score, available


def classify_stress(hrv: HRVResult, sqi_level: Optional[str] = None) -> StressResult:
    """Rule-based stress classifier.

    Five criteria each add one point: low RMSSD, low SDNN, low pNN50, high
    heart rate, high LF/HF. 3+ points = HIGH, 2 = MODERATE, otherwise LOW.
    If LF/HF is unavailable only four criteria are evaluated.

    Confidence is the share of evaluated criteria that agree with the
    chosen level (MODERATE is the uncertain middle, so it gets 0.5),
    scaled into 0.4 - 0.9, then reduced for short data / lower signal
    quality.

    Args:
        hrv: HRV metrics.
        sqi_level: OPTIONAL "HIGH" / "MEDIUM" / "LOW" from the signal
                   processor.

    Returns:
        (level, confidence, warnings)
    """
    score, available = _rule_score(hrv)

    if score >= HIGH_MIN_SCORE:
        level = "HIGH"
        agreement = score / available
    elif score == MODERATE_SCORE:
        level = "MODERATE"
        agreement = 0.5
    else:
        level = "LOW"
        agreement = 1.0 - score / available

    confidence = 0.4 + 0.5 * agreement

    warnings: List[str] = []
    if hrv.lf_hf_ratio is None:
        warnings.append("LF/HF unavailable - estimate uses 4 of 5 criteria.")

    confidence = _adjust_confidence(confidence, warnings, len(hrv.ibi_ms), sqi_level)
    return level, confidence, warnings


# ---------------------------------------------------------------------------
# 2. ML-based classifier
# ---------------------------------------------------------------------------

_MODEL_CACHE: Dict[str, Tuple[float, object]] = {}


def _resolve_model_path(model_path: str) -> Path:
    """Use the path as given, or relative to the project root."""
    p = Path(model_path)
    if p.is_absolute() or p.exists():
        return p
    alt = Path(__file__).resolve().parent.parent / model_path
    return alt if alt.exists() else p


def _load_model(model_path: str):
    """Load the model once; reload only if the file changed."""
    import joblib  # imported lazily so the rule-based path needs no ML libraries

    path = _resolve_model_path(model_path)
    mtime = path.stat().st_mtime
    cached = _MODEL_CACHE.get(str(path))
    if cached and cached[0] == mtime:
        return cached[1]
    model = joblib.load(path)
    _MODEL_CACHE[str(path)] = (mtime, model)
    logger.info("Loaded stress model from %s", path)
    return model


def _label_from_class(value) -> str:
    """Map a model class label (0/1/2 or 'LOW'/...) to a level string."""
    if isinstance(value, str) and value.upper() in _VALID_LEVELS:
        return value.upper()
    return LABEL_MAP[int(value)]


def classify_stress_ml(
    hrv: HRVResult,
    model_path: str = DEFAULT_MODEL_PATH,
    sqi_level: Optional[str] = None,
) -> StressResult:
    """ML-based stress classification, falling back to the rules.

    Features: hr, rmssd, pnn50, lf, hf, lf_hf, tp, sdrr. lf / hf / tp are
    computed from hrv.ibi_ms. If they cannot be computed (too few IBIs), or
    anything else fails (missing model file, library error), the
    rule-based classifier is used and a warning says so.
    """
    try:
        import pandas as pd

        bands = compute_band_powers(hrv.ibi_ms)
        if bands is None:
            raise ValueError("frequency-domain features unavailable")

        model = _load_model(model_path)

        row = {
            "hr": hrv.mean_hr,
            "rmssd": hrv.rmssd,
            "pnn50": hrv.pnn50,
            "lf": bands["lf"],
            "hf": bands["hf"],
            "lf_hf": bands["lf_hf"],
            "tp": bands["tp"],
            "sdrr": hrv.sdnn,
        }
        columns = list(getattr(model, "feature_names_in_", ML_FEATURE_ORDER))
        features = pd.DataFrame([{c: row[c] for c in columns}])

        proba = model.predict_proba(features)[0]
        idx = int(np.argmax(proba))
        classes = getattr(model, "classes_", None)
        level = _label_from_class(classes[idx] if classes is not None else idx)

        warnings: List[str] = []
        confidence = _adjust_confidence(
            float(np.max(proba)), warnings, len(hrv.ibi_ms), sqi_level
        )
        logger.info("ML stress: %s (confidence=%.3f)", level, confidence)
        return level, confidence, warnings

    except Exception as e:
        logger.warning("ML classification failed, using rule-based: %s", e)
        level, confidence, warnings = classify_stress(hrv, sqi_level=sqi_level)
        warnings.append("ML model unavailable - rule-based estimate used.")
        return level, confidence, warnings


# ---------------------------------------------------------------------------
# 3. Personalized (baseline-relative) classifier
# ---------------------------------------------------------------------------

@dataclass
class HRVBaseline:
    """A user's typical HRV, built from earlier (calm / normal) readings."""

    rmssd_mean: float
    rmssd_std: float
    sdnn_mean: float
    sdnn_std: float
    pnn50_mean: float
    pnn50_std: float
    hr_mean: float
    hr_std: float
    n_readings: int

    def to_dict(self) -> dict:
        """JSON-friendly form, e.g. for storing per user in the app database."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "HRVBaseline":
        return cls(**data)


def build_baseline(
    readings: Sequence[HRVResult],
    min_readings: int = BASELINE_MIN_READINGS,
) -> Optional[HRVBaseline]:
    """Build a baseline from several earlier HRV readings of one user.

    Returns None if there are fewer than `min_readings` usable readings.
    Use readings taken at rest / in a normal state, with HIGH or MEDIUM
    signal quality.
    """
    readings = [r for r in readings if r is not None]
    if len(readings) < min_readings:
        return None

    def stats(values):
        arr = np.asarray(values, dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr, ddof=1))

    rm, rs = stats([r.rmssd for r in readings])
    sm, ss = stats([r.sdnn for r in readings])
    pm, ps = stats([r.pnn50 for r in readings])
    hm, hs = stats([r.mean_hr for r in readings])
    return HRVBaseline(rm, rs, sm, ss, pm, ps, hm, hs, len(readings))


def _z_stress(value: float, mean: float, std: float, name: str, higher_is_stress: bool) -> float:
    """Signed deviation from baseline, positive = more stress-like."""
    rel, absolute = _STD_FLOORS[name]
    spread = max(std, rel * abs(mean), absolute)
    z = (value - mean) / spread if higher_is_stress else (mean - value) / spread
    return float(np.clip(z, -Z_CLIP, Z_CLIP))


def _level_from_z(z: float) -> str:
    if z >= PERSONAL_HIGH_Z:
        return "HIGH"
    if z >= PERSONAL_MODERATE_Z:
        return "MODERATE"
    return "LOW"


def classify_stress_personalized(
    hrv: HRVResult,
    baseline: HRVBaseline,
    sqi_level: Optional[str] = None,
) -> StressResult:
    """Classify stress relative to the user's own baseline.

    Each metric is converted to a z-score where positive means more
    stress-like (lower RMSSD / SDNN / pNN50 than usual, higher heart rate
    than usual). The mean z-score is mapped to a level. This avoids using
    one fixed threshold for everyone, since resting HRV differs a lot
    between people.

    Confidence combines baseline strength (more baseline readings = more
    trust) and agreement between the individual metrics.
    """
    zs = {
        "rmssd": _z_stress(hrv.rmssd, baseline.rmssd_mean, baseline.rmssd_std, "rmssd", False),
        "sdnn": _z_stress(hrv.sdnn, baseline.sdnn_mean, baseline.sdnn_std, "sdnn", False),
        "pnn50": _z_stress(hrv.pnn50, baseline.pnn50_mean, baseline.pnn50_std, "pnn50", False),
        "hr": _z_stress(hrv.mean_hr, baseline.hr_mean, baseline.hr_std, "hr", True),
    }
    index = float(np.mean(list(zs.values())))
    level = _level_from_z(index)

    agreement = float(np.mean([_level_from_z(z) == level for z in zs.values()]))
    strength = float(np.clip(
        (baseline.n_readings - BASELINE_MIN_READINGS + 1)
        / (BASELINE_FULL_STRENGTH_READINGS - BASELINE_MIN_READINGS + 1), 0.0, 1.0))
    confidence = 0.4 + 0.3 * strength + 0.3 * agreement

    warnings: List[str] = []
    if baseline.n_readings < BASELINE_FULL_STRENGTH_READINGS:
        warnings.append(
            f"Baseline built from only {baseline.n_readings} readings - "
            "confidence improves with more.")

    confidence = _adjust_confidence(confidence, warnings, len(hrv.ibi_ms), sqi_level)
    logger.info("Personalized stress: %s (index=%.2f, confidence=%.3f)", level, index, confidence)
    return level, confidence, warnings


# ---------------------------------------------------------------------------
# Single entry point for the API layer
# ---------------------------------------------------------------------------

def estimate_stress(
    hrv: HRVResult,
    sqi_level: Optional[str] = None,
    baseline: Optional[HRVBaseline] = None,
    use_ml: bool = False,
    model_path: str = DEFAULT_MODEL_PATH,
) -> StressResult:
    """Choose the classifier: personalized if a baseline is given, else ML
    if requested, else the rule-based classifier."""
    if baseline is not None:
        return classify_stress_personalized(hrv, baseline, sqi_level=sqi_level)
    if use_ml:
        return classify_stress_ml(hrv, model_path=model_path, sqi_level=sqi_level)
    return classify_stress(hrv, sqi_level=sqi_level)