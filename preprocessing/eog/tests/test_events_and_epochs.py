"""Unit tests for P4.1 (pre-cue baseline), P4.2 (blink detector), P4.3 (final offsets),
P5.1 (interval/onset mapping), P5.2 (epoch cutting), and P5.3 (QC flagging).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from exo_eog.events import baseline_offsets, cut_epochs, detect_blinks, map_intervals, map_onset_to_target
from exo_eog.quality import mark_trials


def _gauss(t: np.ndarray, c: float, fwhm: float, amp: float) -> np.ndarray:
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return amp * np.exp(-0.5 * ((t - c) / sigma) ** 2)


def test_p41_pre_cue_baseline_and_instruction_isolation():
    fs = 250.0
    t = np.arange(int(12 * fs)) / fs
    arr = np.zeros((t.size, 2), dtype=np.float64)
    # Rest [0,4), instruction [4,7), execution [7,11)
    arr[(t >= 0) & (t < 4), :] = 20.0
    arr[(t >= 4) & (t < 7), :] = 99.0  # instruction
    arr[(t >= 7) & (t < 11), :] = 35.0

    ev = pd.DataFrame([{
        "trial_uid": "T0", "rest_start_s": 0.0, "cue_start_s": 4.0,
        "exec_start_s": 7.0, "exec_end_s": 11.0, "timing_status": "direct_execution_onset",
    }])
    b1 = baseline_offsets(arr, ev, fs, window_s_relative_to_cue=(-1.0, 0.0))
    assert b1.loc[0, "baseline_start_s"] == pytest.approx(3.0)
    assert b1.loc[0, "baseline_end_s"] == pytest.approx(4.0)
    assert b1.loc[0, "baseline_heog_uv"] == pytest.approx(20.0)
    assert b1.loc[0, "baseline_valid"]

    # Alter instruction samples -> baseline must NOT change
    arr2 = arr.copy()
    arr2[(t >= 4) & (t < 7), :] = -500.0
    b2 = baseline_offsets(arr2, ev, fs, window_s_relative_to_cue=(-1.0, 0.0))
    assert b2.loc[0, "baseline_heog_uv"] == pytest.approx(b1.loc[0, "baseline_heog_uv"])

    # Verify movement minus baseline gives 15 uV
    ep, _, _ = cut_epochs(arr, np.zeros(t.size, dtype=bool), b1, target_hz=fs)
    np.testing.assert_allclose(ep[0], 15.0, atol=1e-9)

    # Missing rest marker flagged
    ev_miss = ev.copy()
    ev_miss["rest_start_s"] = np.nan
    bm = baseline_offsets(arr, ev_miss, fs)
    assert not bm.loc[0, "baseline_valid"]
    assert bm.loc[0, "baseline_reason"] == "MISSING_REST_MARKER"

    # Prior movement overlap flagged
    ev_ov = pd.DataFrame([
        {"trial_uid": "T0", "rest_start_s": 0.0, "cue_start_s": 4.0, "exec_start_s": 7.0, "exec_end_s": 10.5},
        {"trial_uid": "T1", "rest_start_s": 9.0, "cue_start_s": 11.0, "exec_start_s": 14.0, "exec_end_s": 18.0},
    ])
    bo = baseline_offsets(np.zeros((int(20 * fs), 2)), ev_ov, fs)
    assert not bo.loc[1, "baseline_valid"]
    assert bo.loc[1, "baseline_reason"] == "BASELINE_OVERLAPS_PRIOR_MOVEMENT"


def test_p42_blink_detector_polarities_rejection_and_flat():
    fs = 2500.0
    rng = np.random.default_rng(123)
    t = np.arange(int(20 * fs)) / fs
    v = rng.normal(0.0, 2.0, size=t.size)
    # Positive & negative 0.15 s FWHM blink pulses
    v += _gauss(t, 4.0, 0.15, +150.0)
    v += _gauss(t, 9.0, 0.15, -140.0)
    # Isolated 5 ms spike (must be rejected by min_width_s=0.06)
    v += _gauss(t, 13.0, 0.005, +200.0)
    # Sustained 1.2 s plateau (must be rejected by max_width_s=0.60)
    v[(t >= 15.0) & (t < 16.2)] += 120.0

    v_orig = v.copy()
    mask, cands, info = detect_blinks(v, fs, k=4.0, min_width_s=0.06, max_width_s=0.60, min_distance_s=0.20, margin_s=0.05)
    # Input untouched
    np.testing.assert_array_equal(v, v_orig)
    assert info["detector_available"] is True
    # Found exactly the 2 true blinks within 30 ms of centers, with right signs
    assert len(cands) == 2
    assert abs(cands[0]["peak_s"] - 4.0) < 0.030 and cands[0]["sign"] == 1
    assert abs(cands[1]["peak_s"] - 9.0) < 0.030 and cands[1]["sign"] == -1
    assert mask[int(4.0 * fs)] and mask[int(9.0 * fs)]
    assert not mask[int(13.0 * fs)]  # 5 ms spike rejected

    # Flat trace -> detector unavailable (NEVER claim zero blinks!)
    flat = np.full(int(5 * fs), 10.0)
    _, _, f_info = detect_blinks(flat, fs)
    assert f_info["detector_available"] is False


def test_p43_finalized_baseline_80pct_threshold_and_blink_immunity():
    fs = 250.0
    rng = np.random.default_rng(7)
    n = int(12 * fs)
    arr = rng.normal(20.0, 1.0, size=(n, 2))
    # Add large masked spike inside baseline window [3, 4)
    arr[int(3.1 * fs):int(3.2 * fs), :] = 5000.0
    bmask = np.zeros(n, dtype=bool)
    bmask[int(3.1 * fs):int(3.2 * fs)] = True  # 10% masked -> 90% clean -> valid!

    ev = pd.DataFrame([{"trial_uid": "T0", "rest_start_s": 0.0, "cue_start_s": 4.0, "exec_start_s": 7.0, "exec_end_s": 11.0}])
    out = baseline_offsets(arr, ev, fs, min_clean_fraction=0.8, blink_mask=bmask)
    assert out.loc[0, "baseline_valid"]
    assert out.loc[0, "baseline_clean_fraction"] == pytest.approx(0.90)
    # Zero centring on clean rest within 1e-9 uV
    clean_rest = arr[int(3.0 * fs):int(4.0 * fs), 0][~bmask[int(3.0 * fs):int(4.0 * fs)]]
    assert abs(np.median(clean_rest - out.loc[0, "baseline_heog_uv"])) < 1e-9

    # Exact 80% clean -> PASS; 79.6% clean -> FAIL
    bmask_80 = np.zeros(n, dtype=bool)
    bmask_80[int(3.0 * fs):int(3.0 * fs) + 50] = True  # 200/250 == 0.80
    out80 = baseline_offsets(arr, ev, fs, min_clean_fraction=0.8, blink_mask=bmask_80)
    assert out80.loc[0, "baseline_valid"]

    bmask_79 = np.zeros(n, dtype=bool)
    bmask_79[int(3.0 * fs):int(3.0 * fs) + 51] = True  # 199/250 == 0.796
    out79 = baseline_offsets(arr, ev, fs, min_clean_fraction=0.8, blink_mask=bmask_79)
    assert not out79.loc[0, "baseline_valid"]


def test_p51_interval_and_onset_mapping_single_sample_blink_survives():
    idx, err = map_onset_to_target(2.001, 250.0)
    assert idx == 500
    assert abs(err) <= 0.002 + 1e-12

    # Single-sample blink at 2500 Hz (0.0004 s wide) must survive at 250 Hz
    mask, ivs = map_intervals([(1.0004, 1.0008)], n_target=1000, target_hz=250.0)
    assert mask[250]
    assert len(ivs) == 1


def test_p52_and_p53_epoch_endpoints_ramp_truncation_and_qc_reconciliation():
    fs = 250.0
    n = 3000  # 12 s
    # Ramp fixture: HEOG = sample index, VEOG = 2 * sample index
    idx = np.arange(n, dtype=np.float64)
    arr = np.column_stack([idx, 2.0 * idx])
    bmask = np.zeros(n, dtype=bool)
    bmask[1800:1820] = True  # small natural blink in trial 0

    ev = pd.DataFrame([
        # Valid execution at 7.0 s -> samples [1750, 2750)
        {"trial_uid": "T0", "subject": "sub01", "session": "ses1", "task": "reaching", "exec_start_s": 7.0, "baseline_valid": True, "baseline_heog_uv": 100.0, "baseline_veog_uv": 50.0, "baseline_reason": "OK"},
        # Exact negative start -> invalid placeholder
        {"trial_uid": "T1", "subject": "sub01", "session": "ses1", "task": "reaching", "exec_start_s": -0.5, "baseline_valid": True, "baseline_heog_uv": 0.0, "baseline_veog_uv": 0.0, "baseline_reason": "OK"},
        # Truncated final epoch (starts at 10.0 s -> needs 2500..3500 > 3000)
        {"trial_uid": "T2", "subject": "sub01", "session": "ses1", "task": "reaching", "exec_start_s": 10.0, "baseline_valid": True, "baseline_heog_uv": 0.0, "baseline_veog_uv": 0.0, "baseline_reason": "OK"},
    ])
    ep, ebm, ev2 = cut_epochs(arr, bmask, ev, target_hz=fs, tmin_s=0.0, tmax_s=4.0)
    assert ep.shape == (3, 2, 1000)
    assert ev2.loc[0, "onset_250"] == 1750
    assert ev2.loc[0, "end_exclusive_250"] == 2750
    # Verify exact endpoints after single baseline subtraction
    assert ep[0, 0, 0] == pytest.approx(1750.0 - 100.0)
    assert ep[0, 0, -1] == pytest.approx(2749.0 - 100.0)
    assert ep[0, 1, 0] == pytest.approx(3500.0 - 50.0)
    assert ep[0, 1, -1] == pytest.approx(5498.0 - 50.0)
    assert np.all(np.isnan(ep[1]))
    assert np.all(np.isnan(ep[2]))
    assert ebm[0, 50:70].all()  # 1800 - 1750 == 50

    marked, summ = mark_trials(ev2, ep, ebm, fs_out=fs)
    assert summ["valid_trials"] + summ["invalid_trials"] == len(ev)
    # T0 with natural small blink remains valid!
    assert marked.loc[0, "valid"] is np.bool_(True)
    assert marked.loc[1, "valid"] is np.bool_(False)
    assert marked.loc[2, "valid"] is np.bool_(False)
    assert "TRUNCATED_EPOCH" in marked.loc[2, "hard_reasons"]
