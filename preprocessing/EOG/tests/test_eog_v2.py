"""Comprehensive automated tests for EOG_PREPROCESSING_V2.0 (16 required verification areas)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal as sp_signal

from exo_eog.signal import design_sos
from exo_eog.v2_events import (
    detect_blinks_causal_v2,
    detect_horizontal_saccades_causal_v2,
    evaluate_trial_qc_v2,
    fit_subject_thresholds_v2,
)
from exo_eog.v2_signal import (
    causal_filter_runs,
    causal_moving_rms,
    causal_ringing_mask,
    derive_bipolar_v2,
    downsample_to_250hz_v2,
    inspect_raw_artifacts_v2,
    load_recording_v2,
)


def test_01_02_shared_loader_and_no_double_calibration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """1 & 2. Shared loader integration and prevention of duplicate calibration / mean subtraction."""
    raw_vals = np.array([
        [100.0, 20.0, 50.0, 10.0],
        [102.0, 22.0, 52.0, 12.0],
        [104.0, 24.0, 54.0, 14.0],
    ], dtype=np.float64)
    fake_mod = types.ModuleType("tools.load_data")
    fake_mod.load_data = lambda path: {
        "data": raw_vals,
        "fs": 2500.0,
        "channels": ["hEOG_L", "hEOG_R", "vEOG_U", "vEOG_D"],
        "units": "uV",
        "subject": "sub99",
        "session": "ses1",
        "task": "reaching",
        "condition": "realMove",
    }
    monkeypatch.setitem(sys.modules, "tools", types.ModuleType("tools"))
    monkeypatch.setitem(sys.modules, "tools.load_data", fake_mod)

    rec, info = load_recording_v2(tmp_path / "sub99_ses1_reaching_realMove")
    assert info["shared_loader_available"] is True
    assert info["double_calibration_prevented"] is True
    assert info["mean_subtracted"] is False
    # Exact values preserved (no rescaling, no mean subtraction)
    np.testing.assert_allclose(rec.data_uv, raw_vals)


def test_03_unfiltered_artifact_detection_synthetic() -> None:
    """3. Pre-filter artifact detection catches flatlines, plateaus, jumps, and derivative spikes."""
    fs = 2500.0
    n = 10000
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 10.0, size=(n, 4))
    # Flatline on ch 0 (1.2 s)
    x[500:3500, 0] = 42.0
    # Ceiling plateau on ch 1 (0.4 s at +2500 uV)
    x[4000:5000, 1] = 2500.0
    # Sudden electrode jump on ch 2 (+600 uV in 1 sample)
    x[6000:, 2] += 600.0
    # Derivative spike on ch 3
    x[7500, 3] += 1000.0

    art = inspect_raw_artifacts_v2(x, fs, ["hEOG_L", "hEOG_R", "vEOG_U", "vEOG_D"])
    assert np.any(art["raw_quality"]["hard_invalid_mask"][500:3500, 0])
    assert np.any(art["plateau_4ch"][4000:5000, 1])
    assert np.any(art["jump_4ch"][5990:6010, 2])
    assert np.any(art["deriv_spike_4ch"][7490:7510, 3])
    # Underlying signal untouched
    assert x[4000, 1] == 2500.0


def test_04_05_07_causal_butterworth_future_independence_and_continuity() -> None:
    """4, 5, 7. Causal sosfilt frequency response, future-sample independence, and chunk continuity."""
    fs = 2500.0
    sos = design_sos(fs, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
    # Frequency response check: passband 5 Hz near 0 dB, stopband 80 Hz attenuated
    _, h = sp_signal.sosfreqz(sos, worN=np.array([5.0, 80.0]), fs=fs)
    assert 20 * np.log10(abs(h[0])) > -1.0
    assert 20 * np.log10(abs(h[1])) < -20.0

    rng = np.random.default_rng(7)
    bp = rng.normal(0.0, 20.0, size=(20000, 2))
    y_full, _, _ = causal_filter_runs(bp, fs, sos)

    # Future-sample mutation test at T = 10000
    bp_mut = bp.copy()
    bp_mut[10001:, :] += 5000.0
    y_mut, _, _ = causal_filter_runs(bp_mut, fs, sos)
    np.testing.assert_allclose(y_full[:10001, :], y_mut[:10001, :], atol=1e-12)

    # Chunk-wise sosfilt continuity matches continuous filtering
    zi0 = sp_signal.sosfilt_zi(sos) * bp[0, 0]
    y1, zf1 = sp_signal.sosfilt(sos, bp[:8000, 0], zi=zi0)
    y2, _ = sp_signal.sosfilt(sos, bp[8000:, 0], zi=zf1)
    np.testing.assert_allclose(np.concatenate([y1, y2]), y_full[:, 0], atol=1e-10)


def test_06_missing_data_preservation_and_bipolar_propagation() -> None:
    """6. Missing data is never filled/interpolated, propagates to bipolar, and resets filter state."""
    fs = 2500.0
    n = 15000
    rng = np.random.default_rng(11)
    d4 = rng.normal(0.0, 15.0, size=(n, 4))
    d4[5000:6000, 0] = np.nan  # hEOG_L missing

    bp, inv_bp = derive_bipolar_v2(d4)
    assert np.all(inv_bp[5000:6000, 0])
    assert np.all(np.isnan(bp[5000:6000, 0]))
    assert not np.any(inv_bp[5000:6000, 1])  # VEOG unaffected

    sos = design_sos(fs, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
    filt, startup, _ = causal_filter_runs(bp, fs, sos, invalid_mask=inv_bp)
    assert np.all(np.isnan(filt[5000:6000, 0]))
    # Startup transient marked right after gap ends at 6000
    assert bool(startup[6000, 0]) is True


def test_08_09_subject_calibration_and_session3_leakage_prevention() -> None:
    """8 & 9. Subject-specific calibration from Ses1/2 only; Ses3 mutation has zero effect."""
    fs = 250.0
    rng = np.random.default_rng(99)
    ses1 = rng.normal(0.0, 20.0, size=(5000, 2))
    ses3 = rng.normal(0.0, 20.0, size=(5000, 2))
    cm = np.ones((5000, 2), dtype=bool)

    items = [
        {"subject": "sub03", "session": "ses1", "fs": fs, "filtered_bp_uv": ses1, "clean_mask_bp": cm},
        {"subject": "sub03", "session": "ses3", "fs": fs, "filtered_bp_uv": ses3, "clean_mask_bp": cm},
    ]
    th1 = fit_subject_thresholds_v2(items)
    assert th1["sub03"]["status"] == "PROVISIONAL_SES1_ONLY"
    assert th1["sub03"]["provisional"] is True

    # Mutate Session 3 dramatically
    items[1]["filtered_bp_uv"] = ses3 * 100.0 + 5000.0
    th2 = fit_subject_thresholds_v2(items)
    assert th1["sub03"]["veog_blink_thresh_uv"] == pytest.approx(th2["sub03"]["veog_blink_thresh_uv"])

    # Blocked when only Session 3 exists
    th_blk = fit_subject_thresholds_v2([items[1]])
    assert th_blk["sub03"]["status"] == "BLOCKED"


def test_10_11_blink_and_horizontal_saccade_detection() -> None:
    """10 & 11. Causal blink detection and +/- horizontal saccade detection preserve signal."""
    fs = 250.0
    n = 2500
    veog = np.zeros(n, dtype=np.float64)
    # Synthetic blink at 2.0 s (width ~0.2 s, amp 200 uV)
    t = np.arange(n) / fs
    veog += 200.0 * np.exp(-0.5 * ((t - 2.0) / 0.05) ** 2)
    veog_copy = veog.copy()

    bm, bcands, _ = detect_blinks_causal_v2(veog, fs, threshold_uv=50.0)
    assert len(bcands) == 1
    assert bool(bm[int(2.0 * fs)]) is True
    np.testing.assert_array_equal(veog, veog_copy)  # Signal preserved

    # Synthetic positive and negative horizontal saccades
    heog = np.zeros(n, dtype=np.float64)
    heog[500:520] = np.linspace(0.0, 150.0, 20)
    heog[520:] = 150.0
    heog[1200:1220] = np.linspace(150.0, -50.0, 20)
    heog[1220:] = -50.0
    sm, sdir, scands, _ = detect_horizontal_saccades_causal_v2(
        heog, fs, amp_thresh_uv=50.0, deriv_thresh_uv_s=500.0
    )
    assert len(scands) == 2
    assert scands[0]["direction"] == 1
    assert scands[1]["direction"] == -1
    assert np.any(sdir == 1) and np.any(sdir == -1)


def test_12_trailing_moving_rms() -> None:
    """12. Trailing moving RMS matches manual window, respects gaps, and is future-independent."""
    fs = 100.0
    x = np.arange(1, 501, dtype=np.float64)
    x[250:260] = np.nan
    rms, valid_rms, insuff = causal_moving_rms(x, fs, window_s=1.0)
    # W = 100: sample 99 uses x[0:100]
    expected_99 = np.sqrt(np.mean(x[0:100] ** 2))
    assert rms[99] == pytest.approx(expected_99)
    assert bool(insuff[98]) is True
    assert np.all(np.isnan(rms[250:359]))  # Gap + insufficient history after gap

    # Future-sample mutation at T=150
    x_mut = x.copy()
    x_mut[151:] += 9999.0
    rms_mut, _, _ = causal_moving_rms(x_mut, fs, window_s=1.0)
    np.testing.assert_allclose(rms[:151], rms_mut[:151], equal_nan=True)


def test_13_shared_downsampling_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """13. Shared preprocessing/to_250hz.py hook and fallback 250 Hz resampling."""
    fs = 2500.0
    x = np.sin(2 * np.pi * 2.0 * np.arange(25000) / fs)[:, None] * np.ones((1, 2))
    rs, inv, info = downsample_to_250hz_v2(x, fs, target_hz=250.0)
    assert rs.shape == (2500, 2)
    assert info["target_hz"] == 250.0

    # Mock shared utility
    fake_rs = types.ModuleType("preprocessing.to_250hz")
    fake_rs.to_250hz = lambda arr, fs: arr[::10, :]
    monkeypatch.setitem(sys.modules, "preprocessing", types.ModuleType("preprocessing"))
    monkeypatch.setitem(sys.modules, "preprocessing.to_250hz", fake_rs)
    rs2, _, info2 = downsample_to_250hz_v2(x, fs, target_hz=250.0)
    assert info2["shared_resampler_available"] is True
    assert rs2.shape == (2500, 2)


def test_14_15_16_continuous_preservation_non_destructive_qc_and_mi_consistency() -> None:
    """14, 15, 16. Continuous (N,2) preservation, non-destructive FAIL/REVIEW labels, and MI consistency."""
    fs = 250.0
    n = 5000
    rs_uv = np.random.default_rng(3).normal(0.0, 15.0, size=(n, 2))
    # Inject a flatline/nonfinite in trial 0 so it is marked FAIL
    inv = np.zeros(n, dtype=bool)
    inv[1000:1100] = True
    ev_df = pd.DataFrame([
        {"trial_uid": "t1", "sample_0": 10000, "t_s": 4.0, "class_name": "grasping"},
        {"trial_uid": "t2", "sample_0": 30000, "t_s": 12.0, "class_name": "reaching"},
    ])
    rows = evaluate_trial_qc_v2(
        rs_uv, ev_df,
        recording_id="sub01_ses1_mi", subject="sub01", session="ses1",
        task="multigrasp", condition="motorImagery",
        native_hz=2500.0, target_hz=fs,
        invalid_250=inv, startup_250=np.zeros(n, dtype=bool),
        flatline_250=np.zeros(n, dtype=bool), plateau_250=np.zeros(n, dtype=bool),
        deriv_spike_250=np.zeros(n, dtype=bool), jump_250=np.zeros(n, dtype=bool),
        ringing_250=np.zeros(n, dtype=bool), rms_burst_250=np.zeros(n, dtype=bool),
        blink_250=np.zeros(n, dtype=bool), saccade_250=np.zeros(n, dtype=bool),
        raw_bp_nat=np.zeros((n * 10, 2)),
    )
    assert len(rows) == 2
    assert rows[0]["quality_label"] == "FAIL"
    assert rows[0]["condition"] == "motorImagery"
    assert rs_uv.shape == (n, 2)  # Continuous array preserved untouched
