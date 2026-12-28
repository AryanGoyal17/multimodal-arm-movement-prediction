"""EOG_PREPROCESSING_V2.0 participant-specific calibration, causal ocular event detection,
and continuous-recording 3-tier trial QC.

Implements:
- Step 6: Person-specific threshold estimation using ONLY Sessions 1 and 2 (Session 3 excluded).
- Step 7: Causal blink detection (VEOG) and causal horizontal saccade detection (HEOG, +/- direction).
- Step 11: Marker-defined 3-tier QC (PASS/REVIEW/FAIL) as labels only on the continuous 250 Hz recording.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from exo_eog.events import merge_intervals
from exo_eog.qc_refinement import classify_refined_qc, epoch_morphology
from exo_eog.signal import valid_runs_from_mask
from exo_eog.v2_signal import causal_moving_rms

MAD_SCALE = 1.4826
TRAINING_SESSIONS = {"ses1", "ses2", "1", "2"}
HELD_OUT_SESSIONS = {"ses3", "3"}


def _is_training_session(session_id: str) -> bool:
    s = str(session_id).strip().lower()
    return s in TRAINING_SESSIONS or s.endswith("1") or s.endswith("2")


def _is_held_out_session(session_id: str) -> bool:
    s = str(session_id).strip().lower()
    return s in HELD_OUT_SESSIONS or s.endswith("3")


def fit_subject_thresholds_v2(
    subject_recordings: list[dict[str, Any]],
    *,
    blink_k: float = 4.0,
    saccade_k: float = 4.0,
    rms_k: float = 8.0,
    rms_window_s: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Fit participant-specific frozen thresholds using ONLY Sessions 1 and 2.

    Each item in `subject_recordings` must contain:
      - subject: str
      - session: str
      - fs: float
      - filtered_bp_uv: (N, 2) float64 [HEOG, VEOG]
      - clean_mask_bp: (N, 2) bool (True where valid, not startup transient, and not technical artifact)
    """
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for rec in subject_recordings:
        by_subj.setdefault(str(rec["subject"]), []).append(rec)

    thresholds: dict[str, dict[str, Any]] = {}
    for subj, recs in sorted(by_subj.items()):
        # Strictly exclude Session 3 (held-out)
        train_recs = [r for r in recs if _is_training_session(r["session"]) and not _is_held_out_session(r["session"])]
        sessions_used = sorted({str(r["session"]) for r in train_recs})

        if not train_recs:
            thresholds[subj] = {
                "subject": subj,
                "status": "BLOCKED",
                "provisional": True,
                "sessions_used": [],
                "n_valid_samples_heog": 0,
                "n_valid_samples_veog": 0,
                "heog_median_uv": float("nan"),
                "heog_sigma_uv": float("nan"),
                "heog_saccade_deriv_thresh_uv_s": float("nan"),
                "heog_saccade_amp_thresh_uv": float("nan"),
                "veog_median_uv": float("nan"),
                "veog_sigma_uv": float("nan"),
                "veog_blink_thresh_uv": float("nan"),
                "heog_rms_thresh_uv": float("nan"),
                "veog_rms_thresh_uv": float("nan"),
            }
            continue

        heog_vals: list[np.ndarray] = []
        veog_vals: list[np.ndarray] = []
        heog_d_vals: list[np.ndarray] = []
        heog_rms_vals: list[np.ndarray] = []
        veog_rms_vals: list[np.ndarray] = []

        for r in train_recs:
            bp = np.asarray(r["filtered_bp_uv"], dtype=np.float64)
            cm = np.asarray(r["clean_mask_bp"], dtype=bool)
            fs = float(r["fs"])

            mh = cm[:, 0] & np.isfinite(bp[:, 0])
            mv = cm[:, 1] & np.isfinite(bp[:, 1])
            if np.any(mh):
                heog_vals.append(bp[mh, 0])
                dh = np.abs(np.diff(bp[:, 0])) * fs
                mdh = mh[:-1] & mh[1:] & np.isfinite(dh)
                if np.any(mdh):
                    heog_d_vals.append(dh[mdh])
                rms_h, v_rh, _ = causal_moving_rms(np.where(mh, bp[:, 0], np.nan), fs, window_s=rms_window_s)
                if np.any(v_rh):
                    heog_rms_vals.append(rms_h[v_rh])

            if np.any(mv):
                veog_vals.append(bp[mv, 1])
                rms_v, v_rv, _ = causal_moving_rms(np.where(mv, bp[:, 1], np.nan), fs, window_s=rms_window_s)
                if np.any(v_rv):
                    veog_rms_vals.append(rms_v[v_rv])

        if not heog_vals or not veog_vals:
            thresholds[subj] = {
                "subject": subj,
                "status": "BLOCKED",
                "provisional": True,
                "sessions_used": sessions_used,
                "n_valid_samples_heog": 0,
                "n_valid_samples_veog": 0,
                "heog_median_uv": float("nan"),
                "heog_sigma_uv": float("nan"),
                "heog_saccade_deriv_thresh_uv_s": float("nan"),
                "heog_saccade_amp_thresh_uv": float("nan"),
                "veog_median_uv": float("nan"),
                "veog_sigma_uv": float("nan"),
                "veog_blink_thresh_uv": float("nan"),
                "heog_rms_thresh_uv": float("nan"),
                "veog_rms_thresh_uv": float("nan"),
            }
            continue

        h_all = np.concatenate(heog_vals)
        v_all = np.concatenate(veog_vals)
        dh_all = np.concatenate(heog_d_vals) if heog_d_vals else np.array([0.0], dtype=np.float64)

        h_med = float(np.median(h_all))
        h_sig = MAD_SCALE * float(np.median(np.abs(h_all - h_med)))
        v_med = float(np.median(v_all))
        v_sig = MAD_SCALE * float(np.median(np.abs(v_all - v_med)))
        dh_med = float(np.median(dh_all))
        dh_sig = MAD_SCALE * float(np.median(np.abs(dh_all - dh_med)))

        if heog_rms_vals:
            hr = np.concatenate(heog_rms_vals)
            hr_med = float(np.median(hr))
            hr_sig = MAD_SCALE * float(np.median(np.abs(hr - hr_med)))
            hr_thresh = hr_med + float(rms_k) * hr_sig
        else:
            hr_thresh = float("nan")

        if veog_rms_vals:
            vr = np.concatenate(veog_rms_vals)
            vr_med = float(np.median(vr))
            vr_sig = MAD_SCALE * float(np.median(np.abs(vr - vr_med)))
            vr_thresh = vr_med + float(rms_k) * vr_sig
        else:
            vr_thresh = float("nan")

        has_ses2 = any("2" in s.lower() for s in sessions_used)
        status = "FROZEN_SES1_SES2" if has_ses2 else "PROVISIONAL_SES1_ONLY"

        thresholds[subj] = {
            "subject": subj,
            "status": status,
            "provisional": not has_ses2,
            "sessions_used": sessions_used,
            "n_valid_samples_heog": int(h_all.size),
            "n_valid_samples_veog": int(v_all.size),
            "heog_median_uv": h_med,
            "heog_sigma_uv": h_sig,
            "heog_saccade_amp_thresh_uv": float(saccade_k) * h_sig,
            "heog_saccade_deriv_thresh_uv_s": max(dh_med + float(saccade_k) * dh_sig, 200.0),
            "veog_median_uv": v_med,
            "veog_sigma_uv": v_sig,
            "veog_blink_thresh_uv": float(blink_k) * v_sig,
            "heog_rms_thresh_uv": hr_thresh,
            "veog_rms_thresh_uv": vr_thresh,
            "blink_k": float(blink_k),
            "saccade_k": float(saccade_k),
            "rms_k": float(rms_k),
        }
    return thresholds


def detect_blinks_causal_v2(
    veog_uv: np.ndarray,
    fs: float,
    *,
    threshold_uv: float,
    baseline_uv: float = 0.0,
    invalid_mask: np.ndarray | None = None,
    min_width_s: float = 0.06,
    max_width_s: float = 0.60,
    min_distance_s: float = 0.20,
    margin_s: float = 0.05,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Causal forward-only blink detector on VEOG using frozen participant threshold.

    Detects threshold crossings in real time as samples arrive, tracks the local peak
    while above threshold, and emits the event when the signal returns below threshold
    (recording detection latency separately from estimated onset).
    Never uses future samples and never modifies the input signal.
    """
    v = np.asarray(veog_uv, dtype=np.float64)
    n = v.size
    blink_mask = np.zeros(n, dtype=bool)
    if not math.isfinite(threshold_uv) or threshold_uv <= 0.0:
        return blink_mask, [], {"available": False, "n_candidates": 0}

    valid = np.isfinite(v) if invalid_mask is None else (np.isfinite(v) & ~np.asarray(invalid_mask, dtype=bool))
    min_w = max(1, int(round(min_width_s * fs)))
    max_w = max(min_w + 1, int(round(max_width_s * fs)))
    min_dist = max(1, int(round(min_distance_s * fs)))
    margin_samp = int(round(margin_s * fs))

    candidates: list[dict[str, Any]] = []
    raw_intervals: list[tuple[int, int]] = []
    last_emit_peak = -min_dist - 1

    for s, e in valid_runs_from_mask(valid, min_len=min_w):
        in_event = False
        ev_start = 0
        ev_peak_idx = 0
        ev_peak_env = -1.0

        for idx in range(s, e):
            env = abs(v[idx] - baseline_uv)
            if env >= threshold_uv:
                if not in_event:
                    in_event = True
                    ev_start = idx
                    ev_peak_idx = idx
                    ev_peak_env = env
                elif env > ev_peak_env:
                    ev_peak_idx = idx
                    ev_peak_env = env
            elif in_event:
                width = idx - ev_start
                if min_w <= width <= max_w and (ev_peak_idx - last_emit_peak) >= min_dist:
                    m_s = max(s, ev_start - margin_samp)
                    m_e = min(e, idx + margin_samp)
                    raw_intervals.append((m_s, m_e))
                    last_emit_peak = ev_peak_idx
                    val = float(v[ev_peak_idx])
                    candidates.append({
                        "onset_sample": int(ev_start),
                        "onset_s": float(ev_start / fs),
                        "peak_sample": int(ev_peak_idx),
                        "peak_s": float(ev_peak_idx / fs),
                        "confirm_sample": int(idx),
                        "confirm_s": float(idx / fs),
                        "detection_latency_s": float((idx - ev_start) / fs),
                        "duration_s": float(width / fs),
                        "amplitude_uv": val,
                        "sign": 1 if val >= baseline_uv else -1,
                        "mask_start_sample": int(m_s),
                        "mask_end_sample_excl": int(m_e),
                        "mask_start_s": float(m_s / fs),
                        "mask_end_s_excl": float(m_e / fs),
                    })
                in_event = False

    for ms, me in merge_intervals(raw_intervals):
        blink_mask[ms:me] = True

    return blink_mask, candidates, {
        "available": True,
        "threshold_uv": float(threshold_uv),
        "n_candidates": len(candidates),
        "flagged_samples": int(blink_mask.sum()),
        "flagged_fraction": float(blink_mask[valid].mean()) if np.any(valid) else 0.0,
    }


def detect_horizontal_saccades_causal_v2(
    heog_uv: np.ndarray,
    fs: float,
    *,
    amp_thresh_uv: float,
    deriv_thresh_uv_s: float,
    invalid_mask: np.ndarray | None = None,
    min_duration_s: float = 0.02,
    max_duration_s: float = 0.40,
    min_distance_s: float = 0.15,
    margin_s: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Causal horizontal saccade detector on HEOG preserving positive (+1) and negative (-1) directions.

    Evaluates causal first derivative (backward difference) and amplitude excursion
    against frozen participant-specific thresholds.
    Returns (saccade_mask, direction_mask [-1, 0, +1], events, info).
    """
    h = np.asarray(heog_uv, dtype=np.float64)
    n = h.size
    sacc_mask = np.zeros(n, dtype=bool)
    dir_mask = np.zeros(n, dtype=np.int8)
    if not (math.isfinite(amp_thresh_uv) and math.isfinite(deriv_thresh_uv_s)):
        return sacc_mask, dir_mask, [], {"available": False, "n_events": 0}

    valid = np.isfinite(h) if invalid_mask is None else (np.isfinite(h) & ~np.asarray(invalid_mask, dtype=bool))
    min_w = max(2, int(round(min_duration_s * fs)))
    max_w = max(min_w + 1, int(round(max_duration_s * fs)))
    min_dist = max(1, int(round(min_distance_s * fs)))
    margin_samp = int(round(margin_s * fs))

    events: list[dict[str, Any]] = []
    last_emit = -min_dist - 1

    for s, e in valid_runs_from_mask(valid, min_len=min_w + 1):
        in_sacc = False
        s_start = 0
        s_dir = 0
        peak_deriv = 0.0

        for idx in range(s + 1, e):
            d_uv_s = (h[idx] - h[idx - 1]) * float(fs)
            abs_d = abs(d_uv_s)
            if abs_d >= deriv_thresh_uv_s:
                cur_dir = 1 if d_uv_s >= 0.0 else -1
                if not in_sacc:
                    in_sacc = True
                    s_start = idx - 1
                    s_dir = cur_dir
                    peak_deriv = abs_d
                elif cur_dir == s_dir:
                    peak_deriv = max(peak_deriv, abs_d)
                else:
                    # Direction reversal terminates previous candidate
                    in_sacc = False
            elif in_sacc:
                width = idx - s_start
                amp_change = float(h[idx - 1] - h[s_start])
                if (
                    min_w <= width <= max_w
                    and abs(amp_change) >= amp_thresh_uv
                    and (s_start - last_emit) >= min_dist
                ):
                    m_s = max(s, s_start - margin_samp)
                    m_e = min(e, idx + margin_samp)
                    sacc_mask[m_s:m_e] = True
                    dir_mask[m_s:m_e] = s_dir
                    last_emit = s_start
                    events.append({
                        "onset_sample": int(s_start),
                        "onset_s": float(s_start / fs),
                        "confirm_sample": int(idx),
                        "confirm_s": float(idx / fs),
                        "detection_latency_s": float((idx - s_start) / fs),
                        "duration_s": float(width / fs),
                        "direction": int(s_dir),
                        "direction_label": "POSITIVE" if s_dir > 0 else "NEGATIVE",
                        "amplitude_change_uv": amp_change,
                        "peak_deriv_uv_s": float(peak_deriv),
                        "mask_start_sample": int(m_s),
                        "mask_end_sample_excl": int(m_e),
                        "mask_start_s": float(m_s / fs),
                        "mask_end_s_excl": float(m_e / fs),
                    })
                in_sacc = False

    n_pos = sum(1 for ev in events if ev["direction"] > 0)
    n_neg = sum(1 for ev in events if ev["direction"] < 0)
    return sacc_mask, dir_mask, events, {
        "available": True,
        "amp_thresh_uv": float(amp_thresh_uv),
        "deriv_thresh_uv_s": float(deriv_thresh_uv_s),
        "n_events": len(events),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "flagged_samples": int(sacc_mask.sum()),
        "flagged_fraction": float(sacc_mask[valid].mean()) if np.any(valid) else 0.0,
    }


def evaluate_trial_qc_v2(
    rs_250_uv: np.ndarray,
    events_df: pd.DataFrame,
    *,
    recording_id: str,
    subject: str,
    session: str,
    task: str,
    condition: str,
    native_hz: float,
    target_hz: float,
    invalid_250: np.ndarray,
    startup_250: np.ndarray,
    flatline_250: np.ndarray,
    plateau_250: np.ndarray,
    deriv_spike_250: np.ndarray,
    jump_250: np.ndarray,
    ringing_250: np.ndarray,
    rms_burst_250: np.ndarray,
    blink_250: np.ndarray,
    saccade_250: np.ndarray,
    raw_bp_nat: np.ndarray,
    window_s: tuple[float, float] = (0.0, 4.0),
) -> list[dict[str, Any]]:
    """Compute trial-level QC labels (PASS/REVIEW/FAIL) over marker-defined windows
    WITHOUT slicing or modifying the continuous 250 Hz recording.
    """
    n250 = rs_250_uv.shape[0]
    w0_samp = int(round(window_s[0] * target_hz))
    w1_samp = int(round(window_s[1] * target_hz))
    rows: list[dict[str, Any]] = []

    for row in events_df.itertuples(index=False):
        t_s = float(getattr(row, "exec_start_s", getattr(row, "t_s", 0.0)))
        orig_pos = int(getattr(row, "pos_orig", getattr(row, "sample_0", 0)))
        cls_name = str(getattr(row, "source_class_name", getattr(row, "class_name", "unknown")))
        onset_250 = int(math.floor(t_s * target_hz + 0.5))
        s = onset_250 + w0_samp
        e = onset_250 + w1_samp
        in_bounds = (0 <= s) and (e <= n250) and (e > s)

        if not in_bounds:
            rows.append({
                "trial_uid": str(row.trial_uid),
                "recording_id": recording_id,
                "subject": subject,
                "session": session,
                "task": task,
                "condition": condition,
                "movement_class": cls_name,
                "original_event_pos": orig_pos,
                "pos_250hz": onset_250,
                "exec_start_s": t_s,
                "quality_label": "FAIL",
                "quality_reasons": "INCOMPLETE_EPOCH",
                "blink_occupancy": 0.0,
                "saccade_occupancy": 0.0,
                "artifact_occupancy": 1.0,
            })
            continue

        ep = rs_250_uv[s:e, :].T  # (2, T)
        has_nonfin = bool(np.any(invalid_250[s:e]) or not np.all(np.isfinite(ep)))
        touches_startup = bool(np.any(startup_250[s:e]))
        has_flat = bool(np.any(flatline_250[s:e]))
        has_plat = bool(np.any(plateau_250[s:e]))
        has_dspike = bool(np.any(deriv_spike_250[s:e]) or np.any(jump_250[s:e]))
        has_ring = bool(np.any(ringing_250[s:e]))
        has_rms = bool(np.any(rms_burst_250[s:e]))

        blink_occ = float(np.mean(blink_250[s:e]))
        sacc_occ = float(np.mean(saccade_250[s:e]))
        art_any = (
            invalid_250[s:e]
            | startup_250[s:e]
            | flatline_250[s:e]
            | plateau_250[s:e]
            | deriv_spike_250[s:e]
            | jump_250[s:e]
            | ringing_250[s:e]
            | rms_burst_250[s:e]
        )
        art_occ = float(np.mean(art_any))

        if has_nonfin:
            morph = None
            max_raw_d = float("nan")
        else:
            morph = epoch_morphology(ep, blink_250[s:e], fs=target_hz)
            ns = max(0, int(round((t_s + window_s[0]) * native_hz)))
            ne = min(raw_bp_nat.shape[0], int(round((t_s + window_s[1]) * native_hz)))
            if ne - ns >= 2:
                seg_n = raw_bp_nat[ns:ne, :]
                fin_n = np.all(np.isfinite(seg_n), axis=1)
                if np.sum(fin_n) >= 2:
                    d_n = np.abs(np.diff(seg_n, axis=0)) * float(native_hz)
                    fin_d = np.all(np.isfinite(d_n), axis=1)
                    max_raw_d = float(np.max(d_n[fin_d])) if np.any(fin_d) else 0.0
                else:
                    max_raw_d = 0.0
            else:
                max_raw_d = 0.0

        tier, reasons, _ = classify_refined_qc(
            epoch_ok=True,
            touches_guard=touches_startup,
            has_nonfinite=has_nonfin,
            has_flatline=has_flat,
            has_ceiling_plateau=has_plat,
            deriv_spike_hit=has_dspike,
            ringing_hit=has_ring,
            rms_burst_hit=has_rms,
            max_raw_deriv_uv_s=max_raw_d,
            morph=morph,
        )
        rows.append({
            "trial_uid": str(row.trial_uid),
            "recording_id": recording_id,
            "subject": subject,
            "session": session,
            "task": task,
            "condition": condition,
            "movement_class": cls_name,
            "original_event_pos": orig_pos,
            "pos_250hz": onset_250,
            "exec_start_s": t_s,
            "quality_label": tier,
            "quality_reasons": ";".join(reasons),
            "blink_occupancy": round(blink_occ, 6),
            "saccade_occupancy": round(sacc_occ, 6),
            "artifact_occupancy": round(art_occ, 6),
        })
    return rows
