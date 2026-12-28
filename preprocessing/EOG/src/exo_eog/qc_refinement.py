"""Refined EOG quality control & physiological ocular morphology diagnostics.

Analyzes whether large-amplitude events are smooth physiological ocular activity
(blinks / saccades) vs. technical electrode disturbances (pops, plateaus, HF noise).
Preserves raw signals untouched and never fabricates ground truth or forces uncertain
trials into PASS.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal as sp_signal

MAD_SCALE = 1.4826


def detect_ceiling_plateaus(
    raw_uv: np.ndarray,
    fs: float,
    *,
    min_duration_s: float = 0.25,
    min_abs_uv: float = 2000.0,
    max_deriv_uv_s: float = 500.0,
    max_window_std_uv: float = 25.0,
    rel_tol: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect local flat-topped or ceiling-saturated excursions using local flatness.

    Flags contiguous runs lasting >= min_duration_s where BOTH:
      1. Sustained abnormal amplitude: |x| >= min_abs_uv (default 2000 uV, far above normal EOG)
      2. Local flatness: |dx/dt| <= max_deriv_uv_s (default 200 uV/s = 0.08 uV/sample @ 2500 Hz)
    And verifies low local standard deviation (<= max_window_std_uv) per detected run so
    smooth high-amplitude eye movements or blinks are never flagged as plateaus.
    """
    x = np.asarray(raw_uv, dtype=np.float64)
    n = x.size
    mask = np.zeros(n, dtype=bool)
    min_len = max(2, int(round(min_duration_s * fs)))
    if n < min_len:
        return mask, {"available": False, "n_runs": 0, "flagged_samples": 0, "intervals_s": []}

    fin = np.isfinite(x)
    if not fin.any():
        return mask, {"available": False, "n_runs": 0, "flagged_samples": 0, "intervals_s": []}

    peak_abs = float(np.max(np.abs(x[fin])))
    if peak_abs < min_abs_uv:
        return mask, {
            "available": True,
            "peak_abs_uv": peak_abs,
            "n_runs": 0,
            "flagged_samples": 0,
            "flagged_fraction": 0.0,
            "intervals_s": [],
        }

    # Adjacent-sample local flatness AND sustained abnormal amplitude
    both_fin = fin[:-1] & fin[1:]
    abs_deriv = np.zeros(n - 1, dtype=np.float64)
    abs_deriv[both_fin] = np.abs(x[1:][both_fin] - x[:-1][both_fin]) * float(fs)
    is_flat_step = both_fin & (abs_deriv <= float(max_deriv_uv_s)) & (np.abs(x[:-1]) >= float(min_abs_uv)) & (np.abs(x[1:]) >= float(min_abs_uv))

    # Optionally honor legacy rel_tol if caller explicitly requests global-peak check
    if rel_tol is not None:
        hi = np.max(x[fin])
        lo = np.min(x[fin])
        near = ((x >= min_abs_uv) & (np.abs(x - hi) <= rel_tol * peak_abs)) | (
            (x <= -min_abs_uv) & (np.abs(x - lo) <= rel_tol * peak_abs)
        )
        is_flat_step &= near[:-1] & near[1:]

    padded = np.concatenate(([False], is_flat_step, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    runs = 0
    intervals_s: list[list[float]] = []
    for s, e in zip(starts, ends):
        s_i, e_i = int(s), int(e + 1)
        if (e_i - s_i) < min_len:
            continue
        seg = x[s_i:e_i]
        if float(np.std(seg)) <= float(max_window_std_uv):
            mask[s_i:e_i] = True
            runs += 1
            intervals_s.append([round(s_i / fs, 3), round(e_i / fs, 3)])

    return mask, {
        "available": True,
        "method": "local_flatness_and_sustained_abnormal_amplitude",
        "min_duration_s": float(min_duration_s),
        "min_abs_uv": float(min_abs_uv),
        "max_deriv_uv_s": float(max_deriv_uv_s),
        "max_window_std_uv": float(max_window_std_uv),
        "peak_abs_uv": peak_abs,
        "n_runs": int(runs),
        "flagged_samples": int(mask.sum()),
        "flagged_fraction": float(mask.mean()),
        "intervals_s": intervals_s,
    }


def detect_moving_rms_mad(
    x_uv: np.ndarray,
    fs: float,
    *,
    window_s: float = 1.0,
    k: float = 8.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Linear-scale moving-window RMS detector using median + k * (1.4826 * MAD).

    Avoids the over-conservatism of log10(var) on heavy-tailed EOG blink recordings.
    """
    x = np.asarray(x_uv, dtype=np.float64)
    n = x.size
    win = max(2, int(round(window_s * fs)))
    if n < win:
        return np.zeros(n, dtype=bool), {"available": False, "flagged_samples": 0}
    fin = np.isfinite(x)
    xs = np.where(fin, x, 0.0)
    cs1 = np.concatenate(([0.0], np.cumsum(xs)))
    cs2 = np.concatenate(([0.0], np.cumsum(xs ** 2)))
    csc = np.concatenate(([0], np.cumsum(fin.astype(np.int64))))
    cnt = csc[win:] - csc[:-win]
    valid_w = cnt == win
    s1 = cs1[win:] - cs1[:-win]
    s2 = cs2[win:] - cs2[:-win]
    mean = np.where(valid_w, s1 / np.maximum(cnt, 1), 0.0)
    var = np.where(valid_w, np.maximum(0.0, s2 / np.maximum(cnt, 1) - mean ** 2), np.nan)
    rms = np.sqrt(var)

    rv = rms[valid_w]
    if rv.size == 0:
        return np.zeros(n, dtype=bool), {"available": False, "flagged_samples": 0}
    med = float(np.median(rv))
    sig = MAD_SCALE * float(np.median(np.abs(rv - med)))
    if sig <= 0.0 or not math.isfinite(sig):
        return np.zeros(n, dtype=bool), {"available": False, "flagged_samples": 0}
    thresh = med + float(k) * sig
    bad_w = np.flatnonzero(valid_w & (rms > thresh))
    diff = np.zeros(n + 1, dtype=np.int32)
    if bad_w.size > 0:
        np.add.at(diff, bad_w, 1)
        np.add.at(diff, bad_w + win, -1)
    mask = np.cumsum(diff[:-1]) > 0
    return mask, {
        "available": True,
        "window_s": float(window_s),
        "k": float(k),
        "median_rms_uv": med,
        "sigma_rms_uv": sig,
        "threshold_rms_uv": thresh,
        "flagged_windows": int(bad_w.size),
        "flagged_samples": int(mask.sum()),
        "flagged_fraction": float(mask.mean()),
    }


def epoch_morphology(
    ep_uv: np.ndarray,
    blink_mask_ep: np.ndarray,
    fs: float = 250.0,
) -> dict[str, Any]:
    """Extract physiological waveform morphology descriptors for one (2, T) epoch."""
    h = np.asarray(ep_uv[0], dtype=np.float64)
    v = np.asarray(ep_uv[1], dtype=np.float64)
    t_len = h.size
    t = np.arange(t_len, dtype=np.float64) / float(fs)
    tc = t - t.mean()
    denom = float(np.sum(tc ** 2))

    # Dominant peak morphology on |VEOG| and |HEOG|
    dom_ch = "VEOG" if np.max(np.abs(v)) >= np.max(np.abs(h)) else "HEOG"
    sig_dom = v if dom_ch == "VEOG" else h
    env = np.abs(sig_dom)
    pk_idx = int(np.argmax(env))
    pk_amp = float(sig_dom[pk_idx])
    pk_abs = abs(pk_amp)

    # Half-height width, rise time, and fall time around dominant peak (bounded inside epoch)
    half = 0.5 * pk_abs
    left = pk_idx
    while left > 0 and env[left] >= half:
        left -= 1
    right = pk_idx
    while right < t_len - 1 and env[right] >= half:
        right += 1
    width_s = float((right - left) / fs)
    rise_s = float((pk_idx - left) / fs)
    fall_s = float((right - pk_idx) / fs)

    # Prominence via scipy on full envelope
    pks, props = sp_signal.find_peaks(env, prominence=0.0)
    if pks.size > 0 and pk_idx in pks:
        prom = float(props["prominences"][np.flatnonzero(pks == pk_idx)[0]])
    elif pks.size > 0:
        nearest = int(np.argmin(np.abs(pks - pk_idx)))
        prom = float(props["prominences"][nearest])
    else:
        prom = float(pk_abs - np.median(env))

    # Slopes, derivative continuity (250 Hz), variance, and HF power ratio (20-30 Hz / 0.1-30 Hz)
    slope_h = float(abs(np.sum(h * tc) / denom))
    slope_v = float(abs(np.sum(v * tc) / denom))
    max_slope = max(slope_h, slope_v)
    max_d_250 = float(max(np.max(np.abs(np.diff(h))), np.max(np.abs(np.diff(v)))) * fs)
    hv_corr = float(np.corrcoef(h, v)[0, 1]) if (np.std(h) > 0 and np.std(v) > 0) else 0.0

    f, pxx = sp_signal.welch(ep_uv, fs=fs, window="hann", nperseg=min(500, t_len), axis=-1)
    m_tot = (f >= 0.1) & (f <= 30.0)
    m_hf = (f >= 20.0) & (f <= 30.0)
    p_tot = float(np.mean(np.trapezoid(pxx[:, m_tot], f[m_tot], axis=-1)))
    p_hf = float(np.mean(np.trapezoid(pxx[:, m_hf], f[m_hf], axis=-1)))
    hf_ratio = float(p_hf / p_tot) if p_tot > 0 else 0.0

    # Check if dominant peak falls inside blink mask
    peak_in_blink = bool(blink_mask_ep[pk_idx]) if 0 <= pk_idx < blink_mask_ep.size else False

    return {
        "dominant_channel": dom_ch,
        "peak_amp_uv": pk_amp,
        "peak_abs_uv": pk_abs,
        "peak_sign": 1 if pk_amp >= 0 else -1,
        "peak_width_s": width_s,
        "peak_prom_uv": prom,
        "rise_time_s": rise_s,
        "fall_time_s": fall_s,
        "peak_in_blink_mask": peak_in_blink,
        "blink_occ": float(np.mean(blink_mask_ep)),
        "slope_heog_uv_s": slope_h,
        "slope_veog_uv_s": slope_v,
        "max_slope_uv_s": max_slope,
        "max_deriv_250_uv_s": max_d_250,
        "hv_abs_corr": abs(hv_corr),
        "var_heog_uv2": float(np.var(h)),
        "var_veog_uv2": float(np.var(v)),
        "hf_power_ratio_20_30": hf_ratio,
        "ptp_heog_uv": float(np.ptp(h)),
        "ptp_veog_uv": float(np.ptp(v)),
    }


def is_smooth_physiological_ocular_event(
    morph: dict[str, Any],
    *,
    max_raw_deriv_uv_s: float,
    has_pop: bool,
    has_ringing: bool,
    has_plateau: bool,
    has_rms_burst: bool,
    max_amp_limit_uv: float = 1000.0,
    max_deriv_limit_uv_s: float = 30000.0,
    max_hf_ratio: float = 0.05,
    max_slope_uv_s: float = 100.0,
) -> bool:
    """Objective check: is an excursion (<=1000 uV) consistent with smooth physiological ocular activity?

    Requires ALL technical integrity checks to pass AND smooth continuous waveform morphology
    (duration 0.06-0.45 s, finite rise/fall, low HF noise, low baseline drift, no pop/plateau/ringing).
    """
    if has_pop or has_ringing or has_plateau or has_rms_burst:
        return False
    if max_raw_deriv_uv_s >= max_deriv_limit_uv_s:
        return False
    if morph["peak_abs_uv"] > max_amp_limit_uv:
        return False
    if morph["hf_power_ratio_20_30"] > max_hf_ratio:
        return False
    if morph["max_slope_uv_s"] > max_slope_uv_s:
        return False
    if not (0.06 <= morph["peak_width_s"] <= 0.45):
        return False
    # For VEOG, require positive blink-like peak inside blink mask OR continuous broad saccade
    if morph["dominant_channel"] == "VEOG":
        return bool(morph["peak_sign"] == 1 and morph["peak_in_blink_mask"])
    # For HEOG, smooth horizontal saccade with continuous rise/fall >= 20 ms
    return bool(morph["rise_time_s"] >= 0.02 and morph["fall_time_s"] >= 0.02)


def classify_refined_qc(
    *,
    epoch_ok: bool,
    touches_guard: bool,
    has_nonfinite: bool,
    has_flatline: bool,
    has_ceiling_plateau: bool,
    deriv_spike_hit: bool,
    ringing_hit: bool,
    rms_burst_hit: bool,
    max_raw_deriv_uv_s: float,
    morph: dict[str, Any] | None,
) -> tuple[str, list[str], bool]:
    """Refined reproducible 3-tier QC returning (tier, reasons, promoted_physiological_pass).

    NEVER forces ambiguous negative spikes, high-amplitude non-blink excursions (>1000 uV),
    pop-adjacent ringing, HF-noisy epochs, or electrode plateaus into PASS.
    """
    fail_r: list[str] = []
    rev_r: list[str] = []

    if not epoch_ok:
        fail_r.append("INCOMPLETE_EPOCH")
    if touches_guard:
        fail_r.append("FILTER_GUARD_CONTAMINATED")
    if has_nonfinite:
        fail_r.append("NONFINITE_SAMPLES")
    if has_flatline:
        fail_r.append("FLATLINE_1S")
    if has_ceiling_plateau:
        fail_r.append("CEILING_PLATEAU_ARTIFACT")
    if deriv_spike_hit and morph is not None and (morph["peak_abs_uv"] > 1500.0 or max_raw_deriv_uv_s > 100000.0):
        fail_r.append("SEVERE_ELECTRODE_POP")

    if fail_r:
        return "FAIL", fail_r, False

    assert morph is not None
    if deriv_spike_hit:
        rev_r.append("DERIVATIVE_SPIKE_ARTIFACT")
    if ringing_hit:
        rev_r.append("FILTER_RINGING_NEAR_POP")
    if rms_burst_hit:
        rev_r.append("MOVING_RMS_BURST")
    if morph["hf_power_ratio_20_30"] > 0.05:
        rev_r.append("HIGH_FREQUENCY_NOISE")
    if morph["max_slope_uv_s"] > 100.0:
        rev_r.append("BASELINE_INSTABILITY")

    promoted = False
    if morph["peak_abs_uv"] > 500.0:
        if not rev_r and is_smooth_physiological_ocular_event(
            morph,
            max_raw_deriv_uv_s=max_raw_deriv_uv_s,
            has_pop=deriv_spike_hit,
            has_ringing=ringing_hit,
            has_plateau=has_ceiling_plateau,
            has_rms_burst=rms_burst_hit,
        ):
            promoted = True
        else:
            if morph["peak_abs_uv"] > 1000.0:
                rev_r.append("EXCESSIVE_AMP_GT_1000UV")
            else:
                rev_r.append("AMBIGUOUS_LARGE_OCULAR_EVENT")

    if rev_r:
        return "REVIEW", rev_r, False
    if promoted:
        return "PASS", ["CLEAN_PHYSIOLOGICAL_OCULAR_EVENT"], True
    return "PASS", ["CLEAN"], False
