"""Blink candidate detection, pre-cue resting baseline offsets, interval mapping, and epoch cutting.

Implements P4.1, P4.2, P4.3, P5.1 (interval/onset mapping), and P5.2.
All intervals are half-open [start, end). Never modifies the input signal array.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

from exo_eog.signal import valid_runs_from_mask

MAD_SCALE = 1.4826


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent half-open [start, end) integer intervals."""
    if not intervals:
        return []
    ordered = sorted((int(s), int(e)) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def detect_blinks(
    veog_uv: np.ndarray,
    fs: float,
    *,
    invalid_mask: np.ndarray | None = None,
    k: float = 4.0,
    min_width_s: float = 0.06,
    max_width_s: float = 0.60,
    min_distance_s: float = 0.20,
    margin_s: float = 0.05,
    min_valid_s: float = 1.0,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Adaptive MAD-based blink-candidate detection on valid native-rate VEOG blocks.

    Never deletes or interpolates samples. Returns (blink_mask, candidates, status_info).
    Note: vertical eye movements can resemble blinks; these are blink *candidates*.
    """
    v = np.asarray(veog_uv, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"Expected 1D VEOG array, got shape {v.shape}")
    n = v.shape[0]
    blink_mask = np.zeros(n, dtype=bool)
    detector_valid_mask = np.zeros(n, dtype=bool)  # True where detector actually ran validly

    if invalid_mask is None:
        valid = np.isfinite(v)
    else:
        valid = np.isfinite(v) & ~np.asarray(invalid_mask, dtype=bool)

    min_w_samp = max(1.0, min_width_s * fs)
    max_w_samp = max(min_w_samp + 1.0, max_width_s * fs)
    dist_samp = max(1, int(round(min_distance_s * fs)))
    margin_samp = margin_s * fs
    min_block_samp = max(10, int(round(min_valid_s * fs)))

    runs = valid_runs_from_mask(valid, min_len=1)
    candidates: list[dict[str, Any]] = []
    block_statuses: list[dict[str, Any]] = []
    any_unavailable = False

    for b_idx, (s, e) in enumerate(runs):
        seg = v[s:e]
        if seg.size < min_block_samp:
            any_unavailable = True
            block_statuses.append(
                {
                    "block_id": b_idx,
                    "start_sample": s,
                    "end_sample_excl": e,
                    "detector_available": False,
                    "reason": "INSUFFICIENT_VALID_SIGNAL",
                }
            )
            continue

        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        sigma = MAD_SCALE * mad
        if sigma <= 0.0 or not math.isfinite(sigma):
            any_unavailable = True
            block_statuses.append(
                {
                    "block_id": b_idx,
                    "start_sample": s,
                    "end_sample_excl": e,
                    "detector_available": False,
                    "reason": "ZERO_SPREAD_MAD",
                    "median_uv": med,
                    "mad_uv": mad,
                }
            )
            continue

        detector_valid_mask[s:e] = True
        thresh = float(k) * sigma
        env = np.abs(seg - med)

        # Find peaks on envelope with height, distance, and half-prominence width bounds
        peaks, props = sp_signal.find_peaks(
            env,
            height=thresh,
            distance=dist_samp,
            width=(min_w_samp, max_w_samp),
            rel_height=0.5,
        )

        # Expand measured width boundaries by margin_s, round outwards, clip to block
        raw_intervals: list[tuple[int, int]] = []
        block_cands: list[dict[str, Any]] = []
        for idx_p, pk in enumerate(peaks):
            left_ip = float(props["left_ips"][idx_p])
            right_ip = float(props["right_ips"][idx_p])
            width_samp = float(props["widths"][idx_p])
            m_s = max(0, int(math.floor(left_ip - margin_samp)))
            m_e = min(seg.size, int(math.ceil(right_ip + margin_samp)))
            g_s = s + m_s
            g_e = s + m_e
            raw_intervals.append((g_s, g_e))
            val = float(seg[pk])
            block_cands.append(
                {
                    "block_id": b_idx,
                    "peak_sample": int(s + pk),
                    "peak_s": float((s + pk) / fs),
                    "amplitude_uv": val,
                    "centered_abs_uv": float(env[pk]),
                    "sign": 1 if val >= med else -1,
                    "width_s": float(width_samp / fs),
                    "raw_left_s": float((s + left_ip) / fs),
                    "raw_right_s": float((s + right_ip) / fs),
                    "mask_start_sample": g_s,
                    "mask_end_sample_excl": g_e,
                    "mask_start_s": float(g_s / fs),
                    "mask_end_s_excl": float(g_e / fs),
                    "threshold_uv": thresh,
                    "median_uv": med,
                    "robust_sigma_uv": sigma,
                }
            )

        merged_intervals = merge_intervals(raw_intervals)
        for ms, me in merged_intervals:
            blink_mask[ms:me] = True

        candidates.extend(block_cands)
        block_statuses.append(
            {
                "block_id": b_idx,
                "start_sample": s,
                "end_sample_excl": e,
                "detector_available": True,
                "reason": "OK",
                "median_uv": med,
                "robust_sigma_uv": sigma,
                "threshold_uv": thresh,
                "n_candidates": len(block_cands),
                "n_merged_intervals": len(merged_intervals),
            }
        )

    all_available = (len(runs) > 0) and (not any_unavailable)
    status_info = {
        "detector_available": bool(all_available),
        "detector_valid_mask": detector_valid_mask,
        "any_block_unavailable": bool(any_unavailable),
        "n_candidates": len(candidates),
        "blink_fraction_of_valid": float(blink_mask[detector_valid_mask].mean()) if detector_valid_mask.any() else None,
        "k": float(k),
        "min_width_s": float(min_width_s),
        "max_width_s": float(max_width_s),
        "min_distance_s": float(min_distance_s),
        "margin_s": float(margin_s),
        "blocks": block_statuses,
    }
    return blink_mask, candidates, status_info


def baseline_offsets(
    filtered_uv: np.ndarray,
    events_df: pd.DataFrame,
    fs: float,
    *,
    window_s_relative_to_cue: tuple[float, float] = (-1.0, 0.0),
    min_clean_fraction: float = 0.8,
    invalid_mask: np.ndarray | None = None,
    guard_mask: np.ndarray | None = None,
    blink_mask: np.ndarray | None = None,
    detector_valid_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Locate pre-cue rest reference [cue + w0, cue + w1) and compute finalized per-channel medians.

    Excludes invalid, guard, and blink-candidate samples. Requires >= min_clean_fraction usable
    and known blink-detector status. Does NOT modify filtered_uv.
    """
    arr = np.asarray(filtered_uv, dtype=np.float64)
    n_samples, n_ch = arr.shape
    if n_ch != 2:
        raise ValueError(f"Expected 2-channel bipolar array (HEOG, VEOG), got shape {arr.shape}")

    w0, w1 = float(window_s_relative_to_cue[0]), float(window_s_relative_to_cue[1])
    if w0 >= w1 or w1 > 0.0:
        raise ValueError(f"Invalid pre-cue baseline window: [{w0}, {w1})")

    if invalid_mask is None:
        inv_any = ~np.all(np.isfinite(arr), axis=1)
    else:
        im = np.asarray(invalid_mask, dtype=bool)
        inv_any = (~np.all(np.isfinite(arr), axis=1)) | (np.any(im, axis=1) if im.ndim == 2 else im)

    g_mask = np.zeros(n_samples, dtype=bool) if guard_mask is None else np.asarray(guard_mask, dtype=bool)
    b_mask = np.zeros(n_samples, dtype=bool) if blink_mask is None else np.asarray(blink_mask, dtype=bool)
    d_ok = np.ones(n_samples, dtype=bool) if detector_valid_mask is None else np.asarray(detector_valid_mask, dtype=bool)

    out = events_df.copy().reset_index(drop=True)
    # Track prior execution end to catch overlap with prior movement
    prev_exec_ends = out["exec_end_s"].shift(1).to_numpy(dtype=np.float64) if "exec_end_s" in out.columns else np.full(len(out), np.nan)

    bl_start_s: list[float | None] = []
    bl_end_s: list[float | None] = []
    bl_prov_heog: list[float] = []
    bl_prov_veog: list[float] = []
    bl_heog: list[float] = []
    bl_veog: list[float] = []
    bl_clean_frac: list[float] = []
    bl_valid: list[bool] = []
    bl_reason: list[str] = []
    touches_guard_col: list[bool] = []
    cue_spillover_col: list[bool] = []
    det_unavail_col: list[bool] = []

    for i, row in out.iterrows():
        cue_s = row.get("cue_start_s")
        rest_s = row.get("rest_start_s")
        if cue_s is None or (isinstance(cue_s, float) and math.isnan(cue_s)):
            bl_start_s.append(None)
            bl_end_s.append(None)
            bl_prov_heog.append(np.nan)
            bl_prov_veog.append(np.nan)
            bl_heog.append(np.nan)
            bl_veog.append(np.nan)
            bl_clean_frac.append(0.0)
            bl_valid.append(False)
            bl_reason.append("MISSING_CUE_MARKER")
            touches_guard_col.append(False)
            cue_spillover_col.append(False)
            det_unavail_col.append(False)
            continue

        b0_s = float(cue_s) + w0
        b1_s = float(cue_s) + w1
        bl_start_s.append(b0_s)
        bl_end_s.append(b1_s)

        # Check confirmed rest bounds if present
        if rest_s is None or (isinstance(rest_s, float) and math.isnan(rest_s)):
            bl_prov_heog.append(np.nan)
            bl_prov_veog.append(np.nan)
            bl_heog.append(np.nan)
            bl_veog.append(np.nan)
            bl_clean_frac.append(0.0)
            bl_valid.append(False)
            bl_reason.append("MISSING_REST_MARKER")
            touches_guard_col.append(False)
            cue_spillover_col.append(False)
            det_unavail_col.append(False)
            continue

        if b0_s < float(rest_s) - 1e-9:
            bl_prov_heog.append(np.nan)
            bl_prov_veog.append(np.nan)
            bl_heog.append(np.nan)
            bl_veog.append(np.nan)
            bl_clean_frac.append(0.0)
            bl_valid.append(False)
            bl_reason.append("BASELINE_OUTSIDE_CONFIRMED_REST")
            touches_guard_col.append(False)
            cue_spillover_col.append(False)
            det_unavail_col.append(False)
            continue

        prev_end = prev_exec_ends[i]
        if math.isfinite(prev_end) and b0_s < prev_end - 1e-9:
            bl_prov_heog.append(np.nan)
            bl_prov_veog.append(np.nan)
            bl_heog.append(np.nan)
            bl_veog.append(np.nan)
            bl_clean_frac.append(0.0)
            bl_valid.append(False)
            bl_reason.append("BASELINE_OVERLAPS_PRIOR_MOVEMENT")
            touches_guard_col.append(False)
            cue_spillover_col.append(False)
            det_unavail_col.append(False)
            continue

        s_idx = int(math.floor(b0_s * fs + 0.5))
        e_idx = int(math.floor(b1_s * fs + 0.5))
        if s_idx < 0 or e_idx > n_samples or e_idx <= s_idx:
            bl_prov_heog.append(np.nan)
            bl_prov_veog.append(np.nan)
            bl_heog.append(np.nan)
            bl_veog.append(np.nan)
            bl_clean_frac.append(0.0)
            bl_valid.append(False)
            bl_reason.append("BASELINE_OUT_OF_BOUNDS")
            touches_guard_col.append(True)
            cue_spillover_col.append(False)
            det_unavail_col.append(False)
            continue

        win_len = e_idx - s_idx
        win_valid_no_guard = (~inv_any[s_idx:e_idx]) & (~g_mask[s_idx:e_idx])
        touched_g = bool(np.any(g_mask[s_idx:e_idx]))
        det_unavail = bool(np.any((~d_ok[s_idx:e_idx]) & (~inv_any[s_idx:e_idx])))
        touches_guard_col.append(touched_g)
        # Zero-phase offline filter uses future samples; mark review flag for cue proximity
        cue_spillover_col.append(True)
        det_unavail_col.append(det_unavail)

        # Provisional median before blink masking
        if np.any(win_valid_no_guard):
            seg = arr[s_idx:e_idx, :][win_valid_no_guard]
            bl_prov_heog.append(float(np.median(seg[:, 0])))
            bl_prov_veog.append(float(np.median(seg[:, 1])))
        else:
            bl_prov_heog.append(np.nan)
            bl_prov_veog.append(np.nan)

        # Finalize after removing blink-candidate samples
        win_clean = win_valid_no_guard & (~b_mask[s_idx:e_idx])
        clean_frac = float(np.sum(win_clean) / win_len)
        bl_clean_frac.append(clean_frac)

        if det_unavail:
            bl_heog.append(np.nan)
            bl_veog.append(np.nan)
            bl_valid.append(False)
            bl_reason.append("BLINK_DETECTOR_UNAVAILABLE")
        elif clean_frac < min_clean_fraction - 1e-12:
            bl_heog.append(np.nan)
            bl_veog.append(np.nan)
            bl_valid.append(False)
            if np.mean(~inv_any[s_idx:e_idx]) < min_clean_fraction - 1e-12:
                bl_reason.append("BASELINE_INSUFFICIENT_VALID_GAP")
            elif touched_g and np.mean(win_valid_no_guard) < min_clean_fraction - 1e-12:
                bl_reason.append("BASELINE_GUARD_CONTAMINATED")
            else:
                bl_reason.append("BASELINE_INSUFFICIENT_AFTER_BLINKS")
        else:
            seg_c = arr[s_idx:e_idx, :][win_clean]
            bl_heog.append(float(np.median(seg_c[:, 0])))
            bl_veog.append(float(np.median(seg_c[:, 1])))
            bl_valid.append(True)
            bl_reason.append("OK")

    out["baseline_start_s"] = bl_start_s
    out["baseline_end_s"] = bl_end_s
    out["baseline_provisional_heog_uv"] = bl_prov_heog
    out["baseline_provisional_veog_uv"] = bl_prov_veog
    out["baseline_heog_uv"] = bl_heog
    out["baseline_veog_uv"] = bl_veog
    out["baseline_clean_fraction"] = bl_clean_frac
    out["baseline_valid"] = bl_valid
    out["baseline_reason"] = bl_reason
    out["touches_guard"] = touches_guard_col
    out["cue_spillover_review"] = cue_spillover_col
    out["detector_unavailable"] = det_unavail_col
    return out


def map_onset_to_target(time_s: float | None, target_hz: float = 250.0) -> tuple[int, float | None]:
    """Map nonnegative onset seconds to target grid once using floor(t * target_hz + 0.5)."""
    if time_s is None or (isinstance(time_s, float) and math.isnan(time_s)):
        return -1, None
    t = float(time_s)
    if t < 0.0:
        return -1, None
    idx = int(math.floor(t * float(target_hz) + 0.5))
    err_s = float(idx / float(target_hz) - t)
    return idx, err_s


def map_intervals(
    intervals_s: list[tuple[float, float]],
    n_target: int,
    target_hz: float = 250.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Map half-open [start_s, end_s) intervals onto target grid using floor(start*fs), ceil(end*fs).

    Uses Boolean interval overlap rather than filtering categorical masks.
    Ensures even a single-sample native blink survives mapping.
    """
    mask = np.zeros(n_target, dtype=bool)
    mapped: list[tuple[int, int]] = []
    for s_sec, e_sec in intervals_s:
        s_i = max(0, int(math.floor(float(s_sec) * target_hz)))
        e_i = min(n_target, int(math.ceil(float(e_sec) * target_hz)))
        if e_i <= s_i and 0 <= s_i < n_target:
            e_i = s_i + 1
        if e_i > s_i and s_i < n_target:
            mask[s_i:e_i] = True
            mapped.append((s_i, e_i))
    return mask, merge_intervals(mapped)


def cut_epochs(
    data_250_uv: np.ndarray,
    blink_mask_250: np.ndarray,
    events_df: pd.DataFrame,
    *,
    target_hz: float = 250.0,
    tmin_s: float = 0.0,
    tmax_s: float = 4.0,
    guard_mask_250: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract chronological [start, start + N) baseline-corrected epochs (float64 intermediate).

    Output X_uv shape: (trials, 2, epoch_samples) in [HEOG, VEOG] order.
    Preserves every row in events_df; invalid/truncated/negative-start rows receive NaN placeholders.
    Baseline offset is subtracted EXACTLY ONCE here.
    """
    arr = np.asarray(data_250_uv, dtype=np.float64)
    bm = np.asarray(blink_mask_250, dtype=bool)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (samples, 2) array, got {arr.shape}")
    if bm.shape[0] != arr.shape[0]:
        raise ValueError(f"blink_mask length ({bm.shape[0]}) != data length ({arr.shape[0]})")

    n_total = arr.shape[0]
    n_ep = int(round((tmax_s - tmin_s) * target_hz))
    if n_ep <= 0:
        raise ValueError(f"Invalid epoch length {n_ep} samples")
    tmin_samp = int(round(tmin_s * target_hz))

    out = events_df.copy().reset_index(drop=True)
    n_trials = len(out)
    epochs = np.full((n_trials, 2, n_ep), np.nan, dtype=np.float64)
    epoch_blinks = np.zeros((n_trials, n_ep), dtype=bool)

    onset_col: list[int] = []
    end_excl_col: list[int] = []
    quant_err_col: list[float | None] = []
    ep_status_col: list[str] = []
    ep_guard_col: list[bool] = list(out["touches_guard"].astype(bool)) if "touches_guard" in out.columns else [False] * n_trials
    extends_rest_col: list[bool] = []

    next_rest_starts = out["rest_start_s"].shift(-1).to_numpy(dtype=np.float64) if "rest_start_s" in out.columns else np.full(n_trials, np.nan)

    for i, row in out.iterrows():
        exec_s = row.get("exec_start_s")
        if exec_s is None or (isinstance(exec_s, float) and math.isnan(exec_s)):
            onset_col.append(-1)
            end_excl_col.append(-1)
            quant_err_col.append(None)
            ep_status_col.append("UNKNOWN_ONSET")
            extends_rest_col.append(False)
            continue

        if float(exec_s) < 0.0:
            onset_col.append(-1)
            end_excl_col.append(-1)
            quant_err_col.append(None)
            ep_status_col.append("NEGATIVE_START")
            extends_rest_col.append(False)
            continue

        onset_idx, q_err = map_onset_to_target(float(exec_s), target_hz)
        s = onset_idx + tmin_samp
        e = s + n_ep
        onset_col.append(onset_idx)
        end_excl_col.append(e)
        quant_err_col.append(q_err)

        # Check overlap with next trial's confirmed rest
        nr = next_rest_starts[i]
        ext_rest = bool(math.isfinite(nr) and ((e / target_hz) > nr + 1e-9))
        extends_rest_col.append(ext_rest)

        if s < 0:
            ep_status_col.append("NEGATIVE_START")
            continue
        if e > n_total:
            ep_status_col.append("TRUNCATED_EPOCH")
            # Preserve any measurable blink mask inside available tail without shifting/padding
            avail = max(0, n_total - s)
            if avail > 0:
                epoch_blinks[i, :avail] = bm[s:n_total]
            continue

        # Slice blink mask and guard check
        epoch_blinks[i, :] = bm[s:e]
        if guard_mask_250 is not None and np.any(guard_mask_250[s:e]):
            ep_guard_col[i] = True

        # Subtract stored baseline offsets ONCE
        raw_ep = arr[s:e, :].T  # (2, n_ep) in [HEOG, VEOG] order
        b_valid = bool(row.get("baseline_valid", False))
        b_heog = row.get("baseline_heog_uv", np.nan)
        b_veog = row.get("baseline_veog_uv", np.nan)
        if b_valid and math.isfinite(float(b_heog)) and math.isfinite(float(b_veog)):
            offsets = np.array([float(b_heog), float(b_veog)], dtype=np.float64)[:, None]
            epochs[i, :, :] = raw_ep - offsets
            ep_status_col.append("OK")
        else:
            # Leave NaN placeholder when baseline is missing/invalid
            ep_status_col.append("MISSING_BASELINE_PLACEHOLDER")

    out["onset_250"] = np.array(onset_col, dtype=np.int64)
    out["end_exclusive_250"] = np.array(end_excl_col, dtype=np.int64)
    out["onset_quant_error_s"] = quant_err_col
    out["epoch_status"] = ep_status_col
    out["touches_guard"] = ep_guard_col
    out["extends_into_rest"] = extends_rest_col
    return epochs, epoch_blinks, out
