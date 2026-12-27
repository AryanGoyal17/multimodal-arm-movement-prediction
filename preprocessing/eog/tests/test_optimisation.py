"""Automated tests for experimental baseline correction optimisation methods."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from exo_eog.optimisation import compute_baseline_variant


def test_adaptive_clean_rest_recovers_blink_at_cue_without_touching_cue_or_movement():
    fs = 250.0
    n = int(15 * fs)
    arr = np.full((n, 2), 10.0, dtype=np.float64)
    # Put garbage inside instruction [4, 7) and execution [7, 11)
    arr[int(4 * fs):int(11 * fs), :] = 999.0
    # Put a blink covering [3.0, 4.0) (the fixed pre-cue 1 s window!)
    bmask = np.zeros(n, dtype=bool)
    bmask[int(3.0 * fs):int(4.0 * fs)] = True
    arr[int(3.0 * fs):int(4.0 * fs), :] = 400.0

    ev = pd.DataFrame([{
        "trial_uid": "T0", "rest_start_s": 0.0, "cue_start_s": 4.0,
        "exec_start_s": 7.0, "exec_end_s": 11.0,
    }])

    # Fixed 1.0 s pre-cue window MUST fail due to blink
    fixed = compute_baseline_variant(arr, ev, fs, method="med_fixed", window_s=1.0, min_clean_fraction=0.80, blink_mask=bmask)
    assert not fixed.loc[0, "baseline_valid"]
    assert fixed.loc[0, "baseline_reason"] == "BASELINE_INSUFFICIENT_AFTER_BLINKS"

    # Adaptive clean rest MUST recover a clean 1.0 s window strictly inside [0, 3.0)
    adap = compute_baseline_variant(arr, ev, fs, method="adaptive_clean_rest", window_s=1.0, min_clean_fraction=0.80, blink_mask=bmask)
    assert adap.loc[0, "baseline_valid"]
    assert adap.loc[0, "baseline_end_s"] <= 4.0 + 1e-9  # NEVER touches instruction cue [4, 7)!
    assert adap.loc[0, "baseline_start_s"] >= 0.0 - 1e-9
    assert adap.loc[0, "baseline_heog_uv"] == pytest.approx(10.0)
    assert adap.loc[0, "baseline_veog_uv"] == pytest.approx(10.0)
    assert adap.loc[0, "baseline_shift_from_cue_s"] > 0.0


def test_adaptive_clean_rest_fails_honestly_when_entire_rest_is_blinked():
    fs = 250.0
    n = int(12 * fs)
    arr = np.zeros((n, 2), dtype=np.float64)
    bmask = np.zeros(n, dtype=bool)
    bmask[:int(4 * fs)] = True  # entire rest masked!
    ev = pd.DataFrame([{
        "trial_uid": "T0", "rest_start_s": 0.0, "cue_start_s": 4.0,
        "exec_start_s": 7.0, "exec_end_s": 11.0,
    }])
    adap = compute_baseline_variant(arr, ev, fs, method="adaptive_clean_rest", window_s=1.0, min_clean_fraction=0.80, blink_mask=bmask)
    assert not adap.loc[0, "baseline_valid"]
    assert adap.loc[0, "baseline_reason"] == "BASELINE_INSUFFICIENT_AFTER_BLINKS"


def test_baseline_none_and_fixed_window_lengths():
    fs = 250.0
    n = int(15 * fs)
    arr = np.full((n, 2), 15.0, dtype=np.float64)
    ev = pd.DataFrame([{
        "trial_uid": "T0", "rest_start_s": 0.0, "cue_start_s": 4.0,
        "exec_start_s": 7.0, "exec_end_s": 11.0,
    }])
    b_none = compute_baseline_variant(arr, ev, fs, method="none")
    assert b_none.loc[0, "baseline_valid"]
    assert b_none.loc[0, "baseline_heog_uv"] == 0.0

    b_05 = compute_baseline_variant(arr, ev, fs, method="med_fixed", window_s=0.5)
    assert b_05.loc[0, "baseline_start_s"] == pytest.approx(3.5)
    assert b_05.loc[0, "baseline_end_s"] == pytest.approx(4.0)

    b_15 = compute_baseline_variant(arr, ev, fs, method="med_fixed", window_s=1.5)
    assert b_15.loc[0, "baseline_start_s"] == pytest.approx(2.5)
    assert b_15.loc[0, "baseline_end_s"] == pytest.approx(4.0)
