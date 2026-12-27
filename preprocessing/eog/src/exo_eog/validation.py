"""Electrode artifact detection masks and reproducible 3-tier trial QC (PASS / REVIEW / FAIL).

Preserves original signals untouched — produces Boolean artifact masks and structured diagnostics.
Never deletes, smooths, or interpolates trials.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MAD_SCALE = 1.4826


def _robust_sigma(x: np.ndarray) -> tuple[float, float]:
    """Return (median, 1.4826 * MAD) over finite samples."""
    fin = x[np.isfinite(x)]
    if fin.size == 0:
        return float("nan"), 0.0
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med)))
    return med, MAD_SCALE * mad


def detect_mad_amplitude_artifacts(
    x_uv: np.ndarray,
    *,
    k: float = 8.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adaptive MAD-based amplitude outlier mask on a 1D signal (uV)."""
    x = np.asarray(x_uv, dtype=np.float64)
    med, sigma = _robust_sigma(x)
    if sigma <= 0.0 or not math.isfinite(sigma):
        return np.zeros(x.shape, dtype=bool), {"available": False, "median_uv": med, "sigma_uv": sigma, "threshold_uv": None}
    thresh = float(k) * sigma
    mask = np.isfinite(x) & (np.abs(x - med) > thresh)
    return mask, {
        "available": True,
        "k": float(k),
        "median_uv": med,
        "sigma_uv": sigma,
        "threshold_uv": thresh,
        "flagged_samples": int(mask.sum()),
        "flagged_fraction": float(mask.mean()),
    }


def detect_derivative_spikes(
    x_uv: np.ndarray,
    fs: float,
    *,
    k: float = 10.0,
    min_abs_uv_per_s: float = 5000.0,
    dilation_s: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any]]:
    """First-derivative spike detector for electrode pops and sudden discontinuities.

    Uses both an adaptive MAD threshold (k * robust_sigma of |dx/dt|) AND a physical floor
    (default 5000 uV/s = 50 uV in 10 ms) so normal blinks are distinguished from sharp pops.
    Note: 10 ms step > 500 uV corresponds to 50,000 uV/s!
    """
    x = np.asarray(x_uv, dtype=np.float64)
    n = x.size
    if n < 2:
        return np.zeros(n, dtype=bool), {"available": False, "flagged_samples": 0}
    deriv = np.abs(np.diff(x)) * float(fs)  # uV / s
    med, sigma = _robust_sigma(deriv)
    if sigma <= 0.0 or not math.isfinite(sigma):
        return np.zeros(n, dtype=bool), {"available": False, "median_uv_s": med, "sigma_uv_s": sigma, "flagged_samples": 0}
    thresh = max(float(k) * sigma, float(min_abs_uv_per_s))
    hits = np.flatnonzero(np.isfinite(deriv) & (deriv > thresh))
    mask = np.zeros(n, dtype=bool)
    dil = max(1, int(round(dilation_s * fs)))
    if hits.size > 0:
        # Mark dilated window around each spike index (fast interval marking)
        for h in hits:
            s = max(0, int(h) - dil)
            e = min(n, int(h) + dil + 1)
            mask[s:e] = True
    return mask, {
        "available": True,
        "k": float(k),
        "median_uv_s": med,
        "sigma_uv_s": sigma,
        "min_abs_uv_per_s": float(min_abs_uv_per_s),
        "threshold_uv_s": thresh,
        "raw_hit_samples": int(hits.size),
        "flagged_samples": int(mask.sum()),
        "flagged_fraction": float(mask.mean()),
    }


def detect_moving_variance_artifacts(
    x_uv: np.ndarray,
    fs: float,
    *,
    window_s: float = 1.0,
    k: float = 8.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Moving-window variance/RMS burst detector using cumulative sums (exact, fast O(N)).

    Flags windows whose variance exceeds median + k * (1.4826 * MAD) of window variances
    (using log-variance for robustness against skewed heavy tails).
    """
    x = np.asarray(x_uv, dtype=np.float64)
    n = x.size
    win = max(2, int(round(window_s * fs)))
    if n < win:
        return np.zeros(n, dtype=bool), {"available": False, "flagged_samples": 0}
    # Fill NaNs safely for cumulative sum check
    fin = np.isfinite(x)
    x_safe = np.where(fin, x, 0.0)
    cs1 = np.concatenate(([0.0], np.cumsum(x_safe)))
    cs2 = np.concatenate(([0.0], np.cumsum(x_safe ** 2)))
    csc = np.concatenate(([0], np.cumsum(fin.astype(np.int64))))
    cnt = csc[win:] - csc[:-win]
    valid_w = cnt == win
    var = np.full(n - win + 1, np.nan, dtype=np.float64)
    s1 = cs1[win:] - cs1[:-win]
    s2 = cs2[win:] - cs2[:-win]
    mean = np.where(valid_w, s1 / np.maximum(cnt, 1), 0.0)
    v_raw = np.where(valid_w, np.maximum(0.0, s2 / np.maximum(cnt, 1) - mean ** 2), np.nan)
    var[valid_w] = v_raw[valid_w]

    logv = np.log10(np.maximum(var, 1e-12))
    med_lv, sig_lv = _robust_sigma(logv)
    if sig_lv <= 0.0 or not math.isfinite(sig_lv):
        return np.zeros(n, dtype=bool), {"available": False, "flagged_samples": 0}
    thresh_lv = med_lv + float(k) * sig_lv
    bad_w = np.flatnonzero(valid_w & (logv > thresh_lv))
    # Map flagged windows back to sample mask via difference array (O(N))
    diff = np.zeros(n + 1, dtype=np.int32)
    if bad_w.size > 0:
        np.add.at(diff, bad_w, 1)
        np.add.at(diff, bad_w + win, -1)
    mask = np.cumsum(diff[:-1]) > 0
    return mask, {
        "available": True,
        "window_s": float(window_s),
        "k": float(k),
        "median_log10_var": med_lv,
        "sigma_log10_var": sig_lv,
        "threshold_log10_var": thresh_lv,
        "threshold_std_uv": float(10.0 ** (0.5 * thresh_lv)),
        "flagged_windows": int(bad_w.size),
        "flagged_samples": int(mask.sum()),
        "flagged_fraction": float(mask.mean()),
    }


def classify_trial_qc(
    *,
    epoch_ok: bool,
    touches_guard: bool,
    has_nonfinite: bool,
    has_flatline: bool,
    max_abs_uv: float,
    blink_occ: float,
    mad_art_frac: float,
    deriv_art_hit: bool,
    var_art_frac: float,
    ringing_hit: bool,
    review_amp_uv: float = 500.0,
    review_blink_occ: float = 0.50,
    fail_severe_amp_uv: float = 1500.0,
) -> tuple[str, list[str]]:
    """Deterministic, reproducible 3-tier trial quality classification: PASS / REVIEW / FAIL.

    Criteria:
    - FAIL: incomplete epoch, touches 12.081 s filter guard, non-finite samples, flatline >= 1 s,
      or extreme catastrophic electrode-pop excursion (> 1500 uV) accompanied by derivative discontinuity.
    - REVIEW: non-catastrophic derivative spike / electrode pop, moving-variance burst, MAD outlier
      artifact occupancy > 1%, 99.9% filter impulse ringing proximity to a parent pop,
      max|X_uv| > 500 uV, or blink occupancy > 50%.
    - PASS: clean waveform meeting all technical and physiological stability checks.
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
    if deriv_art_hit and math.isfinite(max_abs_uv) and max_abs_uv > fail_severe_amp_uv:
        fail_r.append("SEVERE_ELECTRODE_POP_EXCURSION")

    if fail_r:
        return "FAIL", fail_r

    if deriv_art_hit:
        rev_r.append("DERIVATIVE_SPIKE_ARTIFACT")
    if ringing_hit:
        rev_r.append("FILTER_RINGING_NEAR_POP")
    if var_art_frac > 0.0:
        rev_r.append("HIGH_MOVING_VARIANCE")
    if mad_art_frac > 0.01:
        rev_r.append("MAD_AMPLITUDE_OUTLIER")
    if math.isfinite(max_abs_uv) and max_abs_uv > review_amp_uv:
        rev_r.append("EXTREME_AMPLITUDE_GT_500UV")
    if blink_occ > review_blink_occ:
        rev_r.append("HIGH_BLINK_OCCUPANCY_GT_50PCT")

    if rev_r:
        return "REVIEW", rev_r
    return "PASS", ["CLEAN"]
