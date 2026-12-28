"""Unit tests for refined QC, ceiling plateau, moving RMS, and physiological morphology checks."""

from __future__ import annotations

import numpy as np
import pytest

from exo_eog.qc_refinement import (
    classify_refined_qc,
    detect_ceiling_plateaus,
    detect_moving_rms_mad,
    epoch_morphology,
)


def _blink_epoch(amp: float = 650.0, fwhm_s: float = 0.14, fs: float = 250.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(int(4.0 * fs)) / fs
    sigma = fwhm_s / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    veog = amp * np.exp(-0.5 * ((t - 2.0) / sigma) ** 2)
    heog = np.zeros_like(veog)
    ep = np.vstack([heog, veog])
    bm = np.abs(veog) > 100.0
    return ep, bm


def test_ceiling_plateau_detector_catches_non_global_max_and_ignores_smooth_eye():
    fs = 250.0
    x = np.zeros(int(20 * fs), dtype=np.float64)
    # Global max is a brief 3700 uV spike elsewhere (like sub12 hEOG_L!)
    x[200:203] = 3700.0
    # Flat-topped +3300 uV plateau (1.0 s) — far below global max 3700 uV (10.8% lower!)
    x[1000:1250] = 3300.0
    # Smooth high-amplitude blink/eye-movement pulse (peak 2200 uV, sloping continuously)
    t_sub = np.arange(250) / fs
    x[2000:2250] = 2200.0 * np.sin(np.pi * t_sub)
    # Normal flat-ish hold at +600 uV (below min_abs_uv=2000)
    x[3000:3250] = 600.0

    mask, info = detect_ceiling_plateaus(x, fs, min_duration_s=0.25, min_abs_uv=2000.0, max_deriv_uv_s=200.0, max_window_std_uv=25.0)
    assert info["n_runs"] == 1
    assert mask[1000:1250].all()
    assert mask[2000:2250].sum() == 0  # smooth 2200 uV eye movement NOT flagged
    assert mask[3000:3250].sum() == 0  # normal 600 uV hold NOT flagged
    assert mask[:900].sum() == 0       # brief spike NOT flagged


def test_moving_rms_mad_flags_noise_burst():
    fs = 250.0
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 20.0, size=int(40 * fs))
    x[int(20 * fs):int(24 * fs)] = rng.normal(0.0, 600.0, size=int(4 * fs))
    mask, info = detect_moving_rms_mad(x, fs, window_s=1.0, k=8.0)
    assert info["available"] is True
    assert mask[int(21 * fs):int(23 * fs)].all()
    assert mask[:int(15 * fs)].sum() == 0


def test_refined_qc_promotes_only_smooth_positive_blink_not_ambiguous_negative():
    ep_pos, bm_pos = _blink_epoch(amp=+650.0, fwhm_s=0.14)
    m_pos = epoch_morphology(ep_pos, bm_pos, fs=250.0)
    tier, reasons, promoted = classify_refined_qc(
        epoch_ok=True, touches_guard=False, has_nonfinite=False, has_flatline=False,
        has_ceiling_plateau=False, deriv_spike_hit=False, ringing_hit=False, rms_burst_hit=False,
        max_raw_deriv_uv_s=5000.0, morph=m_pos,
    )
    assert tier == "PASS" and promoted is True
    assert reasons == ["CLEAN_PHYSIOLOGICAL_OCULAR_EVENT"]

    # Negative 650 uV peak must STAY in REVIEW (never forced to PASS!)
    ep_neg, bm_neg = _blink_epoch(amp=-650.0, fwhm_s=0.14)
    m_neg = epoch_morphology(ep_neg, bm_neg, fs=250.0)
    tier_n, reasons_n, prom_n = classify_refined_qc(
        epoch_ok=True, touches_guard=False, has_nonfinite=False, has_flatline=False,
        has_ceiling_plateau=False, deriv_spike_hit=False, ringing_hit=False, rms_burst_hit=False,
        max_raw_deriv_uv_s=5000.0, morph=m_neg,
    )
    assert tier_n == "REVIEW" and prom_n is False
    assert "AMBIGUOUS_LARGE_OCULAR_EVENT" in reasons_n

    # Ceiling plateau MUST become FAIL
    tier_p, reasons_p, _ = classify_refined_qc(
        epoch_ok=True, touches_guard=False, has_nonfinite=False, has_flatline=False,
        has_ceiling_plateau=True, deriv_spike_hit=False, ringing_hit=False, rms_burst_hit=False,
        max_raw_deriv_uv_s=1000.0, morph=m_pos,
    )
    assert tier_p == "FAIL" and "CEILING_PLATEAU_ARTIFACT" in reasons_p
