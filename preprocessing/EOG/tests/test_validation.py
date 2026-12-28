"""Unit tests for electrode artifact detectors and 3-tier PASS/REVIEW/FAIL trial QC."""

from __future__ import annotations

import numpy as np
import pytest

from exo_eog.validation import (
    classify_trial_qc,
    detect_derivative_spikes,
    detect_mad_amplitude_artifacts,
    detect_moving_variance_artifacts,
)


def test_mad_amplitude_detector_flags_large_excursion():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 10.0, size=5000)
    x[2000:2050] = 500.0
    mask, info = detect_mad_amplitude_artifacts(x, k=8.0)
    assert info["available"] is True
    assert mask[2000:2050].all()
    assert mask[:1000].sum() == 0


def test_derivative_spike_detector_catches_electrode_pop():
    fs = 250.0
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 5.0, size=int(20 * fs))
    # Inject sudden 1000 uV step discontinuity at t=10 s (250,000 uV/s)
    x[2500:] += 1000.0
    mask, info = detect_derivative_spikes(x, fs, k=10.0, min_abs_uv_per_s=10000.0, dilation_s=0.05)
    assert info["available"] is True
    assert info["raw_hit_samples"] >= 1
    assert mask[2500]


def test_moving_variance_detector_flags_noisy_burst():
    fs = 250.0
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 5.0, size=int(30 * fs))
    # Inject 3 s high-variance burst (std = 200 uV)
    x[int(15 * fs):int(18 * fs)] = rng.normal(0.0, 200.0, size=int(3 * fs))
    mask, info = detect_moving_variance_artifacts(x, fs, window_s=1.0, k=8.0)
    assert info["available"] is True
    assert mask[int(16 * fs):int(17 * fs)].all()
    assert mask[int(2 * fs):int(10 * fs)].sum() == 0


def test_classify_trial_qc_tiers():
    t_pass, r_pass = classify_trial_qc(
        epoch_ok=True, touches_guard=False, has_nonfinite=False, has_flatline=False,
        max_abs_uv=250.0, blink_occ=0.15, mad_art_frac=0.0, deriv_art_hit=False,
        var_art_frac=0.0, ringing_hit=False,
    )
    assert t_pass == "PASS" and r_pass == ["CLEAN"]

    t_rev, r_rev = classify_trial_qc(
        epoch_ok=True, touches_guard=False, has_nonfinite=False, has_flatline=False,
        max_abs_uv=620.0, blink_occ=0.20, mad_art_frac=0.0, deriv_art_hit=True,
        var_art_frac=0.0, ringing_hit=False,
    )
    assert t_rev == "REVIEW"
    assert "DERIVATIVE_SPIKE_ARTIFACT" in r_rev
    assert "EXTREME_AMPLITUDE_GT_500UV" in r_rev

    t_fail_g, r_fail_g = classify_trial_qc(
        epoch_ok=True, touches_guard=True, has_nonfinite=False, has_flatline=False,
        max_abs_uv=100.0, blink_occ=0.0, mad_art_frac=0.0, deriv_art_hit=False,
        var_art_frac=0.0, ringing_hit=False,
    )
    assert t_fail_g == "FAIL" and "FILTER_GUARD_CONTAMINATED" in r_fail_g

    t_fail_pop, r_fail_pop = classify_trial_qc(
        epoch_ok=True, touches_guard=False, has_nonfinite=False, has_flatline=False,
        max_abs_uv=2200.0, blink_occ=0.0, mad_art_frac=0.05, deriv_art_hit=True,
        var_art_frac=0.5, ringing_hit=True,
    )
    assert t_fail_pop == "FAIL" and "SEVERE_ELECTRODE_POP_EXCURSION" in r_fail_pop
