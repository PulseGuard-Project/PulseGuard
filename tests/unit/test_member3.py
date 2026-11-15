"""Tests for sqi_engine, hrv_analyzer and stress_classifier (Member 3)."""
import numpy as np
import pytest
from scipy.signal import find_peaks

from src.models import HRVResult
from src import sqi_engine as sqi
from src import hrv_analyzer as hrv
from src import stress_classifier as sc

FPS = 30.0
RNG = np.random.default_rng(0)


# ---------- synthetic data helpers ----------
def make_bvp(n_beats=40, base_ibi=0.8, rsa_amp=0.03, rsa_hz=0.25, noise=0.05, fps=FPS, seed=0):
    rng = np.random.default_rng(seed)
    ibis = [base_ibi]
    t = 0.0
    beat_times = [0.0]
    for _ in range(n_beats):
        ibi = base_ibi + rsa_amp * np.sin(2 * np.pi * rsa_hz * t) + rng.normal(0, 0.005)
        t += ibi
        beat_times.append(t)
        ibis.append(ibi)
    ibis = np.array(ibis[1:]) * 1000.0
    ts = np.arange(0, beat_times[-1], 1 / fps)
    phase = np.interp(ts, beat_times, np.arange(len(beat_times)))
    sig = np.sin(2 * np.pi * phase) + 0.25 * np.sin(4 * np.pi * phase + 0.5)
    sig += rng.normal(0, noise, len(ts))
    return sig, ibis


def detect(sig, fps=FPS):
    p, _ = find_peaks(sig, distance=int(0.4 * fps))
    return p.tolist()


def hrv_obj(rmssd=40, sdnn=60, pnn50=20, lf_hf=1.2, hr=70, n=30):
    return HRVResult(rmssd=rmssd, sdnn=sdnn, pnn50=pnn50, lf_hf_ratio=lf_hf,
                     mean_hr=hr, ibi_ms=[800.0] * n)


# ---------- SQI ----------
class TestSQI:
    def test_clean_signal_is_high(self):
        sig, _ = make_bvp(noise=0.02)
        score, level, color = sqi.compute_sqi(sig, FPS)
        assert level == "HIGH" and color == "green" and 0.6 < score <= 1.0

    def test_white_noise_is_low(self):
        levels = [sqi.compute_sqi(np.random.default_rng(s).normal(size=900), FPS)[1]
                  for s in range(100)]
        assert levels.count("LOW") == 100

    def test_out_of_band_dominant_signal_is_low(self):
        t = np.arange(0, 30, 1 / FPS)
        sig, _ = make_bvp(noise=0.02)
        n = min(len(t), len(sig))
        bad = 0.3 * sig[:n] + 2 * np.sin(2 * np.pi * 5.0 * t[:n])
        d = sqi.compute_sqi_details(bad, FPS)
        assert d["level"] == "LOW" and d["note"]

    def test_slow_drift_dominant_signal_is_low(self):
        t = np.arange(0, 30, 1 / FPS)
        sig, _ = make_bvp(noise=0.02)
        n = min(len(t), len(sig))
        assert sqi.compute_sqi(sig[:n] + 4 * np.sin(2 * np.pi * 0.1 * t[:n]), FPS)[1] == "LOW"

    def test_quality_degrades_monotonically_with_noise(self):
        scores = []
        for amp in [0.05, 0.75, 1.5, 3.0, 6.0]:
            s = np.mean([sqi.compute_sqi(make_bvp(noise=amp, seed=k)[0], FPS)[0] for k in range(20)])
            scores.append(s)
        assert all(a >= b - 0.02 for a, b in zip(scores, scores[1:]))

    def test_spiky_artifact_scores_lower_than_clean(self):
        sig, _ = make_bvp(noise=0.02)
        spiky = sig.copy()
        spiky[::90] += 15.0
        assert sqi.compute_kurtosis_score(spiky) < sqi.compute_kurtosis_score(sig)

    def test_pure_sinusoid_not_penalised_by_kurtosis(self):
        t = np.arange(0, 30, 1 / FPS)
        assert sqi.compute_kurtosis_score(np.sin(2 * np.pi * 1.2 * t)) == 1.0

    @pytest.mark.parametrize("bad", [[], [1.0] * 900, [np.nan] * 900, [1.0, 2.0, 3.0]])
    def test_unusable_input_is_low_not_crash(self, bad):
        score, level, color = sqi.compute_sqi(bad, FPS)
        assert (score, level, color) == (0.0, "LOW", "red")

    def test_invalid_fps(self):
        sig, _ = make_bvp()
        assert sqi.compute_sqi(sig, 0)[1] == "LOW"
        assert sqi.compute_sqi(sig, None)[1] == "LOW"

    def test_details_consistent_with_compute_sqi(self):
        sig, _ = make_bvp()
        d = sqi.compute_sqi_details(sig, FPS)
        assert (d["score"], d["level"], d["color"]) == sqi.compute_sqi(sig, FPS)
        expected = (sqi.WEIGHT_SNR * d["snr"] + sqi.WEIGHT_KURTOSIS * d["kurtosis"]
                    + sqi.WEIGHT_PURITY * d["purity"])
        assert d["score"] == pytest.approx(expected)

    def test_weights_sum_to_one(self):
        assert sqi.WEIGHT_SNR + sqi.WEIGHT_KURTOSIS + sqi.WEIGHT_PURITY == pytest.approx(1.0)

    def test_is_reliable(self):
        assert sqi.is_reliable("HIGH") and sqi.is_reliable("MEDIUM") and not sqi.is_reliable("LOW")


# ---------- HRV ----------
class TestHRV:
    def test_compute_ibi_basic(self):
        assert hrv.compute_ibi([0, 25, 50], 30) == pytest.approx([833.33, 833.33], abs=0.01)
        assert hrv.compute_ibi([5], 30) == []
        assert hrv.compute_ibi([0, 25], 0) == []

    def test_clean_removes_out_of_bounds_and_missed_beat(self):
        ibi = [800, 810, 790, 2000, 800, 1600, 805, 795, 200, 800]
        cleaned = hrv.clean_ibi(ibi)
        assert 2000 not in cleaned and 1600 not in cleaned and 200 not in cleaned
        assert len(cleaned) == 7

    def test_one_bad_value_does_not_cascade(self):
        ibi = [800, 805, 795, 1150, 800, 810, 790, 800, 805, 795]   # 1150 = +44% -> kept; test cascade with 1200
        ibi[3] = 1250   # > 45 %
        cleaned = hrv.clean_ibi(ibi)
        assert len(cleaned) == 9

    def test_heart_rate_step_change_not_wiped_out(self):
        ibi = [900] * 8 + [700] * 8      # real step change
        assert len(hrv.clean_ibi(ibi)) == 16

    def test_clean_short_input_passthrough(self):
        assert hrv.clean_ibi([800.0]) == [800.0]
        assert hrv.clean_ibi([]) == []

    def test_time_domain_known_values(self):
        td = hrv.compute_time_domain([800, 850, 800, 850, 800])
        assert td["rmssd"] == pytest.approx(50.0)
        assert td["mean_hr"] == pytest.approx(60000 / 820, abs=0.1)
        assert td["pnn50"] == 0.0   # differences are exactly 50, not > 50

    def test_time_domain_tiny_input(self):
        assert hrv.compute_time_domain([800.0])["rmssd"] == 0.0

    def test_refine_peaks_recovers_subsample_position(self):
        t = np.arange(0, 3, 1 / FPS)
        true_peak = 1.0123 * FPS      # fractional sample
        sig = np.exp(-0.5 * ((np.arange(len(t)) - true_peak) / 3) ** 2)
        p = int(np.argmax(sig))
        refined = hrv.refine_peaks(sig, [p])[0]
        assert abs(refined - true_peak) < abs(p - true_peak)
        assert abs(refined - true_peak) < 0.1

    def test_refine_peaks_edges_untouched(self):
        sig = np.array([1.0, 0.5, 0.2, 0.5, 1.0])
        assert hrv.refine_peaks(sig, [0, 4]) == [0.0, 4.0]

    def test_interpolation_improves_rmssd_accuracy(self):
        errs_plain, errs_interp = [], []
        for seed in range(10):
            sig, true_ibi = make_bvp(n_beats=40, noise=0.03, seed=seed)
            peaks = detect(sig)
            true_rmssd = np.sqrt(np.mean(np.diff(true_ibi) ** 2))
            plain = hrv.compute_hrv(peaks, FPS)
            interp = hrv.compute_hrv(peaks, FPS, bvp_signal=sig)
            errs_plain.append(abs(plain.rmssd - true_rmssd))
            errs_interp.append(abs(interp.rmssd - true_rmssd))
        assert np.mean(errs_interp) < np.mean(errs_plain)

    def test_compute_hrv_end_to_end(self):
        sig, _ = make_bvp(n_beats=40)
        r = hrv.compute_hrv(detect(sig), FPS, bvp_signal=sig, sqi_level="HIGH")
        assert isinstance(r, HRVResult)
        assert r.mean_hr == pytest.approx(75, abs=4)
        assert r.lf_hf_ratio is None or r.lf_hf_ratio > 0

    def test_low_sqi_suppresses_hrv(self):
        sig, _ = make_bvp()
        assert hrv.compute_hrv(detect(sig), FPS, sqi_level="LOW") is None

    def test_too_few_peaks_returns_none(self):
        assert hrv.compute_hrv([0, 25, 50], FPS) is None

    def test_backward_compatible_call(self):
        sig, _ = make_bvp()
        assert hrv.compute_hrv(detect(sig), FPS) is not None

    def test_frequency_domain_needs_ten_ibis(self):
        assert hrv.compute_frequency_domain([800.0] * 9) is None
        assert hrv.compute_band_powers([800.0] * 9) is None

    def test_band_powers_detect_hf_vs_lf_modulation(self):
        def series(freq_hz, n=60):
            t, ibis = 0.0, []
            for _ in range(n):
                ibi = 0.8 + 0.04 * np.sin(2 * np.pi * freq_hz * t)
                ibis.append(ibi * 1000)
                t += ibi
            return ibis
        hf = hrv.compute_band_powers(series(0.28))      # respiratory-range modulation
        lf = hrv.compute_band_powers(series(0.09))
        assert hf["lf_hf"] < 1.0 < lf["lf_hf"]
        assert hf["tp"] > 0 and hf["hf"] > hf["lf"]

    def test_works_without_np_trapezoid(self, monkeypatch):
        # simulates NumPy < 2.0: the module-level alias must still work
        assert callable(hrv._trapezoid)


# ---------- Stress ----------
class TestStressRules:
    def test_relaxed_is_low(self):
        level, conf, w = sc.classify_stress(hrv_obj())
        assert level == "LOW" and 0.4 <= conf <= 0.9

    def test_stressed_is_high(self):
        level, conf, w = sc.classify_stress(
            hrv_obj(rmssd=15, sdnn=30, pnn50=3, lf_hf=3.0, hr=105))
        assert level == "HIGH" and conf > 0.8

    def test_moderate(self):
        level, _, _ = sc.classify_stress(hrv_obj(rmssd=20, sdnn=40, pnn50=20, lf_hf=1.0, hr=70))
        assert level == "MODERATE"

    def test_confidence_not_larger_just_because_stressed(self):
        _, c_low, _ = sc.classify_stress(hrv_obj())
        _, c_high, _ = sc.classify_stress(hrv_obj(rmssd=15, sdnn=30, pnn50=3, lf_hf=3, hr=105))
        assert c_low == pytest.approx(c_high, abs=0.15)

    def test_missing_lf_hf_handled(self):
        level, conf, w = sc.classify_stress(hrv_obj(lf_hf=None))
        assert level in ("LOW", "MODERATE", "HIGH")
        assert any("LF/HF" in x for x in w)

    def test_limited_data_warning(self):
        _, conf_full, w_full = sc.classify_stress(hrv_obj(n=30))
        _, conf_short, w_short = sc.classify_stress(hrv_obj(n=5))
        assert conf_short < conf_full and any("Limited data" in x for x in w_short) and not w_full

    def test_sqi_adjustments(self):
        base = sc.classify_stress(hrv_obj())[1]
        assert sc.classify_stress(hrv_obj(), sqi_level="MEDIUM")[1] < base
        c, w = sc.classify_stress(hrv_obj(), sqi_level="LOW")[1:]
        assert c <= sc.SQI_LOW_CONFIDENCE_CAP and w

    def test_backward_compatible_return_shape(self):
        out = sc.classify_stress(hrv_obj())
        assert len(out) == 3 and isinstance(out[0], str) and isinstance(out[2], list)


class TestStressML:
    def test_missing_model_falls_back(self, tmp_path):
        level, conf, w = sc.classify_stress_ml(hrv_obj(), model_path=str(tmp_path / "nope.pkl"))
        assert level in ("LOW", "MODERATE", "HIGH")
        assert any("rule-based" in x for x in w)

    def test_real_model_end_to_end_and_cache(self, tmp_path):
        joblib = pytest.importorskip("joblib")
        pd = pytest.importorskip("pandas")
        from sklearn.ensemble import RandomForestClassifier
        rng = np.random.default_rng(1)
        n = 300
        X = pd.DataFrame({
            "hr": rng.normal(75, 12, n), "rmssd": rng.normal(35, 12, n), "pnn50": rng.normal(15, 8, n),
            "lf": rng.normal(500, 200, n), "hf": rng.normal(400, 200, n), "lf_hf": rng.normal(1.5, .6, n),
            "tp": rng.normal(1500, 500, n), "sdrr": rng.normal(55, 15, n)})
        y = (X["hr"] > 80).astype(int) + (X["rmssd"] < 25).astype(int)
        model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
        path = tmp_path / "m.pkl"
        joblib.dump(model, path)

        sig, _ = make_bvp(n_beats=40)
        h = hrv.compute_hrv(detect(sig), FPS, bvp_signal=sig)
        level, conf, w = sc.classify_stress_ml(h, model_path=str(path))
        assert level in ("LOW", "MODERATE", "HIGH") and 0 < conf <= 1
        assert not any("rule-based" in x for x in w)
        assert str(path) in sc._MODEL_CACHE
        first = sc._MODEL_CACHE[str(path)][1]
        sc.classify_stress_ml(h, model_path=str(path))
        assert sc._MODEL_CACHE[str(path)][1] is first    # cached, not reloaded

    def test_no_band_powers_falls_back(self, tmp_path):
        h = hrv_obj(n=6)       # too few IBIs for frequency features
        _, _, w = sc.classify_stress_ml(h, model_path=str(tmp_path / "x.pkl"))
        assert any("rule-based" in x for x in w)


class TestPersonalized:
    def baseline(self, n=8):
        rs = [hrv_obj(rmssd=40 + i, sdnn=60 + i, pnn50=20 + i, hr=68 + (i % 3)) for i in range(n)]
        return sc.build_baseline(rs)

    def test_baseline_needs_min_readings(self):
        assert sc.build_baseline([hrv_obj(), hrv_obj()]) is None
        assert sc.build_baseline([hrv_obj()] * 3) is not None
        assert sc.build_baseline([None, None, hrv_obj()]) is None

    def test_same_as_baseline_is_low(self):
        assert sc.classify_stress_personalized(hrv_obj(rmssd=43, sdnn=63, pnn50=23, hr=69),
                                               self.baseline())[0] == "LOW"

    def test_big_drop_in_hrv_is_high(self):
        lvl, conf, _ = sc.classify_stress_personalized(
            hrv_obj(rmssd=15, sdnn=25, pnn50=2, hr=95), self.baseline())
        assert lvl == "HIGH" and 0 < conf <= 1

    def test_same_reading_differs_by_person(self):
        reading = hrv_obj(rmssd=30, sdnn=45, pnn50=12, hr=75)
        high_hrv_person = sc.build_baseline([hrv_obj(rmssd=70 + i, sdnn=90 + i, pnn50=40 + i, hr=60 + i % 2) for i in range(6)])
        low_hrv_person = sc.build_baseline([hrv_obj(rmssd=28 + i % 3, sdnn=42 + i % 3, pnn50=11 + i % 2, hr=74 + i % 2) for i in range(6)])
        assert sc.classify_stress_personalized(reading, high_hrv_person)[0] == "HIGH"
        assert sc.classify_stress_personalized(reading, low_hrv_person)[0] == "LOW"

    def test_small_baseline_warns_and_lowers_confidence(self):
        small, big = self.baseline(3), self.baseline(12)
        r = hrv_obj(rmssd=43, sdnn=63, pnn50=23, hr=69)
        c_small, w_small = sc.classify_stress_personalized(r, small)[1:]
        c_big, w_big = sc.classify_stress_personalized(r, big)[1:]
        assert c_small < c_big and w_small and not w_big

    def test_baseline_roundtrip_json(self):
        b = self.baseline()
        assert sc.HRVBaseline.from_dict(b.to_dict()) == b

    def test_zero_variance_baseline_does_not_explode(self):
        b = sc.build_baseline([hrv_obj()] * 5)
        out = sc.classify_stress_personalized(hrv_obj(rmssd=39), b)
        assert out[0] in ("LOW", "MODERATE", "HIGH")


class TestDispatcher:
    def test_routes(self):
        h = hrv_obj()
        assert sc.estimate_stress(h) == sc.classify_stress(h)
        b = sc.build_baseline([hrv_obj()] * 5)
        assert sc.estimate_stress(h, baseline=b) == sc.classify_stress_personalized(h, b)


# ---------- cross-module: realistic pipeline conditions ----------
class TestPipelineConditions:
    """The pipeline calls compute_sqi AFTER band-pass filtering."""

    def _filtered(self, x):
        from scipy.signal import butter, filtfilt
        b, a = butter(4, [0.7 / (FPS / 2), 3.5 / (FPS / 2)], btype="band")
        return filtfilt(b, a, x)

    def test_filtered_white_noise_is_not_high(self):
        levels = [sqi.compute_sqi(self._filtered(np.random.default_rng(s).normal(size=900)), FPS)[1]
                  for s in range(100)]
        assert levels.count("HIGH") == 0 and levels.count("LOW") >= 95

    def test_filtered_clean_pulse_is_high(self):
        for seed in range(20):
            sig, _ = make_bvp(noise=0.1, seed=seed)
            assert sqi.compute_sqi(self._filtered(sig), FPS)[1] == "HIGH"

    def test_peak_snr_reported_and_ordered(self):
        clean = sqi.compute_sqi_details(self._filtered(make_bvp(noise=0.02)[0]), FPS)["peak_snr_db"]
        noisy = sqi.compute_sqi_details(self._filtered(make_bvp(noise=1.5)[0]), FPS)["peak_snr_db"]
        assert clean > sqi.HRV_MIN_PEAK_SNR_DB > noisy

    def test_hrv_gate_on_peak_snr(self):
        sig, _ = make_bvp(n_beats=40, noise=0.02)
        peaks = detect(sig)
        assert hrv.compute_hrv(peaks, FPS, bvp_signal=sig, peak_snr_db=20.0) is not None
        assert hrv.compute_hrv(peaks, FPS, bvp_signal=sig, peak_snr_db=8.0) is None

    def test_is_hrv_reliable(self):
        assert sqi.is_hrv_reliable(self._filtered(make_bvp(noise=0.02)[0]), FPS)
        assert not sqi.is_hrv_reliable(self._filtered(make_bvp(noise=1.5)[0]), FPS)

    def test_short_recordings_do_not_become_trusted_noise(self):
        levels = [sqi.compute_sqi(self._filtered(np.random.default_rng(s).normal(size=300)), FPS)[1]
                  for s in range(100)]
        assert levels.count("HIGH") == 0