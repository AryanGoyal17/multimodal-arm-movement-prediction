"""Experimental baseline correction strategies for optimisation study (baseline_v1 untouched).

Provides:
- 'none': zero additional baseline subtraction after 0.1-30 Hz zero-phase SOS filtering
- 'med_fixed': fixed pre-cue median window [cue - w, cue)
- 'adaptive_clean_rest': searches strictly inside confirmed rest [rest_start_s, cue_start_s)
  for a 1.0 s window meeting min_clean_fraction (closest to cue first; never enters
  instruction or execution intervals).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_baseline_variant(
    filtered_uv: np.ndarray,
    events_df: pd.DataFrame,
    fs: float,
    *,
    method: str = "med_fixed",
    window_s: float = 1.0,
    search_step_s: float = 0.1,
    min_clean_fraction: float = 0.80,
    invalid_mask: np.ndarray | None = None,
    guard_mask: np.ndarray | None = None,
    blink_mask: np.ndarray | None = None,
    detector_valid_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute per-trial baseline offsets under one experimental strategy.

    NEVER modifies filtered_uv. NEVER uses instruction [cue, exec) or execution [exec, end)
    samples as resting baseline.
    """
    arr = np.asarray(filtered_uv, dtype=np.float64)
    n_samples, n_ch = arr.shape
    if n_ch != 2:
        raise ValueError(f"Expected (samples, 2) array, got {arr.shape}")
    if method not in {"none", "med_fixed", "adaptive_clean_rest"}:
        raise ValueError(f"Unknown baseline method: {method!r}")

    if invalid_mask is None:
        inv_any = ~np.all(np.isfinite(arr), axis=1)
    else:
        im = np.asarray(invalid_mask, dtype=bool)
        inv_any = (~np.all(np.isfinite(arr), axis=1)) | (np.any(im, axis=1) if im.ndim == 2 else im)
    g_mask = np.zeros(n_samples, dtype=bool) if guard_mask is None else np.asarray(guard_mask, dtype=bool)
    b_mask = np.zeros(n_samples, dtype=bool) if blink_mask is None else np.asarray(blink_mask, dtype=bool)
    d_ok = np.ones(n_samples, dtype=bool) if detector_valid_mask is None else np.asarray(detector_valid_mask, dtype=bool)

    usable_sample = (~inv_any) & (~g_mask) & (~b_mask) & d_ok
    out = events_df.copy().reset_index(drop=True)
    prev_exec_ends = out["exec_end_s"].shift(1).to_numpy(dtype=np.float64) if "exec_end_s" in out.columns else np.full(len(out), np.nan)

    win_len = max(1, int(round(window_s * fs)))
    step_samp = max(1, int(round(search_step_s * fs)))

    bl_s_col, bl_e_col = [], []
    b_heog, b_veog, c_frac, b_valid, b_reason, t_guard, c_spill, d_unavail = [], [], [], [], [], [], [], []
    bl_shift_s = []  # how far before cue the selected window ended (0.0 for fixed pre-cue)

    for i, row in out.iterrows():
        exec_s = row.get("exec_start_s")
        cue_s = row.get("cue_start_s")
        rest_s = row.get("rest_start_s")
        prev_end = prev_exec_ends[i]

        if method == "none":
            # No additional subtraction after bandpass; still validate epoch guard & bounds
            es_idx = int(math.floor(float(exec_s) * fs + 0.5)) if (exec_s is not None and math.isfinite(float(exec_s))) else -1
            ee_idx = es_idx + int(round(4.0 * fs))
            if es_idx < 0 or ee_idx > n_samples:
                ok, reason, tg = False, "EPOCH_OUT_OF_BOUNDS", True
            elif np.any(g_mask[es_idx:ee_idx]):
                ok, reason, tg = False, "BASELINE_GUARD_CONTAMINATED", True
            elif np.any(inv_any[es_idx:ee_idx]):
                ok, reason, tg = False, "BASELINE_INSUFFICIENT_VALID_GAP", False
            else:
                ok, reason, tg = True, "OK_NO_BASELINE", False
            bl_s_col.append(None)
            bl_e_col.append(None)
            b_heog.append(0.0 if ok else np.nan)
            b_veog.append(0.0 if ok else np.nan)
            c_frac.append(1.0 if ok else 0.0)
            b_valid.append(ok)
            b_reason.append(reason)
            t_guard.append(tg)
            c_spill.append(True)
            d_unavail.append(False)
            bl_shift_s.append(np.nan)
            continue

        # Both med_fixed and adaptive_clean_rest REQUIRE confirmed rest and cue bounds
        if cue_s is None or (isinstance(cue_s, float) and math.isnan(cue_s)):
            bl_s_col.append(None); bl_e_col.append(None)
            b_heog.append(np.nan); b_veog.append(np.nan); c_frac.append(0.0)
            b_valid.append(False); b_reason.append("MISSING_CUE_MARKER")
            t_guard.append(False); c_spill.append(False); d_unavail.append(False); bl_shift_s.append(np.nan)
            continue
        if rest_s is None or (isinstance(rest_s, float) and math.isnan(rest_s)):
            bl_s_col.append(None); bl_e_col.append(None)
            b_heog.append(np.nan); b_veog.append(np.nan); c_frac.append(0.0)
            b_valid.append(False); b_reason.append("MISSING_REST_MARKER")
            t_guard.append(False); c_spill.append(False); d_unavail.append(False); bl_shift_s.append(np.nan)
            continue

        safe_rest_s = float(rest_s)
        if math.isfinite(prev_end):
            safe_rest_s = max(safe_rest_s, float(prev_end))
        cue_f = float(cue_s)

        if method == "med_fixed":
            b0_s = cue_f - window_s
            b1_s = cue_f
            if b0_s < safe_rest_s - 1e-9:
                bl_s_col.append(b0_s); bl_e_col.append(b1_s)
                b_heog.append(np.nan); b_veog.append(np.nan); c_frac.append(0.0)
                b_valid.append(False); b_reason.append("BASELINE_OUTSIDE_CONFIRMED_REST")
                t_guard.append(False); c_spill.append(True); d_unavail.append(False); bl_shift_s.append(0.0)
                continue
            s_idx = int(math.floor(b0_s * fs + 0.5))
            e_idx = s_idx + win_len
            if s_idx < 0 or e_idx > n_samples:
                bl_s_col.append(b0_s); bl_e_col.append(b1_s)
                b_heog.append(np.nan); b_veog.append(np.nan); c_frac.append(0.0)
                b_valid.append(False); b_reason.append("BASELINE_OUT_OF_BOUNDS")
                t_guard.append(True); c_spill.append(True); d_unavail.append(False); bl_shift_s.append(0.0)
                continue

            touched_g = bool(np.any(g_mask[s_idx:e_idx]))
            det_u = bool(np.any((~d_ok[s_idx:e_idx]) & (~inv_any[s_idx:e_idx])))
            cf = float(np.mean(usable_sample[s_idx:e_idx]))
            bl_s_col.append(b0_s); bl_e_col.append(b1_s); c_frac.append(cf)
            t_guard.append(touched_g); c_spill.append(True); d_unavail.append(det_u); bl_shift_s.append(0.0)
            if det_u:
                b_heog.append(np.nan); b_veog.append(np.nan); b_valid.append(False); b_reason.append("BLINK_DETECTOR_UNAVAILABLE")
            elif cf < min_clean_fraction - 1e-12:
                b_heog.append(np.nan); b_veog.append(np.nan); b_valid.append(False)
                if np.mean(~inv_any[s_idx:e_idx]) < min_clean_fraction - 1e-12:
                    b_reason.append("BASELINE_INSUFFICIENT_VALID_GAP")
                elif touched_g:
                    b_reason.append("BASELINE_GUARD_CONTAMINATED")
                else:
                    b_reason.append("BASELINE_INSUFFICIENT_AFTER_BLINKS")
            else:
                seg = arr[s_idx:e_idx][usable_sample[s_idx:e_idx]]
                b_heog.append(float(np.median(seg[:, 0])))
                b_veog.append(float(np.median(seg[:, 1])))
                b_valid.append(True)
                b_reason.append("OK")
            continue

        # method == "adaptive_clean_rest"
        # Search strictly inside [safe_rest_s, cue_f) from right (closest to cue) to left
        r_start_idx = max(0, int(math.ceil(safe_rest_s * fs)))
        r_end_idx = min(n_samples, int(math.floor(cue_f * fs)))
        if r_end_idx - r_start_idx < win_len:
            bl_s_col.append(safe_rest_s); bl_e_col.append(cue_f)
            b_heog.append(np.nan); b_veog.append(np.nan); c_frac.append(0.0)
            b_valid.append(False); b_reason.append("REST_SHORTER_THAN_WINDOW")
            t_guard.append(bool(r_start_idx < r_end_idx and np.any(g_mask[r_start_idx:r_end_idx])))
            c_spill.append(True); d_unavail.append(False); bl_shift_s.append(np.nan)
            continue

        best: tuple[float, int, int] | None = None
        chosen: tuple[float, int, int] | None = None
        # Generate candidate end indices walking backwards from r_end_idx
        ends = list(range(r_end_idx, r_start_idx + win_len - 1, -step_samp))
        if ends[-1] != r_start_idx + win_len:
            ends.append(r_start_idx + win_len)
        for e_idx in ends:
            s_idx = e_idx - win_len
            cf = float(np.mean(usable_sample[s_idx:e_idx]))
            if best is None or cf > best[0]:
                best = (cf, s_idx, e_idx)
            if cf >= min_clean_fraction - 1e-12:
                chosen = (cf, s_idx, e_idx)
                break  # Pick MOST RECENT window meeting threshold (closest to cue)

        use = chosen if chosen is not None else best
        assert use is not None
        cf, s_idx, e_idx = use
        touched_g = bool(np.any(g_mask[s_idx:e_idx]))
        det_u = bool(np.any((~d_ok[s_idx:e_idx]) & (~inv_any[s_idx:e_idx])))
        bl_s_col.append(s_idx / fs); bl_e_col.append(e_idx / fs); c_frac.append(cf)
        t_guard.append(touched_g); c_spill.append(True); d_unavail.append(det_u)
        bl_shift_s.append(float(cue_f - (e_idx / fs)))

        if chosen is None:
            b_heog.append(np.nan); b_veog.append(np.nan); b_valid.append(False)
            if np.mean(~inv_any[s_idx:e_idx]) < min_clean_fraction - 1e-12:
                b_reason.append("BASELINE_INSUFFICIENT_VALID_GAP")
            elif touched_g and np.mean((~inv_any[s_idx:e_idx]) & (~g_mask[s_idx:e_idx])) < min_clean_fraction - 1e-12:
                b_reason.append("BASELINE_GUARD_CONTAMINATED")
            elif det_u:
                b_reason.append("BLINK_DETECTOR_UNAVAILABLE")
            else:
                b_reason.append("BASELINE_INSUFFICIENT_AFTER_BLINKS")
        else:
            seg = arr[s_idx:e_idx][usable_sample[s_idx:e_idx]]
            b_heog.append(float(np.median(seg[:, 0])))
            b_veog.append(float(np.median(seg[:, 1])))
            b_valid.append(True)
            b_reason.append("OK")

    out["baseline_start_s"] = bl_s_col
    out["baseline_end_s"] = bl_e_col
    out["baseline_heog_uv"] = b_heog
    out["baseline_veog_uv"] = b_veog
    out["baseline_clean_fraction"] = c_frac
    out["baseline_valid"] = b_valid
    out["baseline_reason"] = b_reason
    out["touches_guard"] = t_guard
    out["cue_spillover_review"] = c_spill
    out["detector_unavailable"] = d_unavail
    out["baseline_shift_from_cue_s"] = bl_shift_s
    return out
