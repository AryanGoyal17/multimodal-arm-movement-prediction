"""Final EOG Signal Quality Validation and Artifact Optimisation across the 4 real ME recordings.

Preserves baseline_v1, configs/eog.yaml, outputs/real_batch_run/, and raw real_data/ME/ untouched.
Writes all validation outputs strictly under reports/final_validation/ and reports/figures/final_validation/.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/exo_eog_mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal as sp_signal

from exo_eog.events import cut_epochs, detect_blinks, map_intervals
from exo_eog.io_eog import file_sha256, load_recording, resolve_markers
from exo_eog.optimisation import compute_baseline_variant
from exo_eog.quality import mark_trials, raw_quality
from exo_eog.signal import derive_bipolar, design_sos, estimate_guard_length, filter_runs, resample_runs, valid_runs_from_mask
from exo_eog.validation import (
    classify_trial_qc,
    detect_derivative_spikes,
    detect_mad_amplitude_artifacts,
    detect_moving_variance_artifacts,
)

DPI = 300
BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parents[1]
REAL_ROOT = PROJECT_ROOT / "real_data" / "ME"
OUT_REP = BASE_DIR / "reports" / "final_validation"
OUT_FIG = BASE_DIR / "reports" / "figures" / "final_validation"
RECORDINGS = [
    "sub23_ses1_reaching_realMove",
    "sub23_ses1_multigrasp_realMove",
    "sub23_ses1_twist_realMove",
    "sub12_ses1_multigrasp_realMove",
]


def _epoch_metrics(ep: np.ndarray, bm: np.ndarray, fs: float = 250.0) -> dict[str, float]:
    """Per-epoch metrics for (2, T) epoch in uV."""
    t = np.arange(ep.shape[1], dtype=np.float64) / fs
    tc = t - t.mean()
    denom = float(np.sum(tc ** 2))
    rms_h = float(np.sqrt(np.mean(ep[0] ** 2)))
    rms_v = float(np.sqrt(np.mean(ep[1] ** 2)))
    ptp_h = float(np.ptp(ep[0]))
    ptp_v = float(np.ptp(ep[1]))
    var_h = float(np.var(ep[0]))
    var_v = float(np.var(ep[1]))
    slope_h = float(abs(np.sum(ep[0] * tc) / denom))
    slope_v = float(abs(np.sum(ep[1] * tc) / denom))
    max_abs = float(np.max(np.abs(ep)))
    hv_corr = float(np.corrcoef(ep[0], ep[1])[0, 1]) if (np.std(ep[0]) > 0 and np.std(ep[1]) > 0) else 0.0
    # Extreme step within 10 ms (2-3 samples at 250 Hz)
    jump_h = float(np.max(np.abs(np.diff(ep[0]))))
    jump_v = float(np.max(np.abs(np.diff(ep[1]))))
    # Band power via Welch
    f, pxx = sp_signal.welch(ep, fs=fs, window="hann", nperseg=min(500, ep.shape[1]), axis=-1)
    def _bp(lo: float, hi: float) -> float:
        m = (f >= lo) & (f <= hi)
        return float(np.mean(np.trapezoid(pxx[:, m], f[m], axis=-1)))
    return {
        "rms_heog_uv": rms_h, "rms_veog_uv": rms_v,
        "ptp_heog_uv": ptp_h, "ptp_veog_uv": ptp_v,
        "var_heog_uv2": var_h, "var_veog_uv2": var_v,
        "slope_heog_uv_s": slope_h, "slope_veog_uv_s": slope_v,
        "max_abs_uv": max_abs,
        "abs_median_heog_uv": float(abs(np.median(ep[0]))),
        "abs_median_veog_uv": float(abs(np.median(ep[1]))),
        "hv_corr": hv_corr,
        "max_step_heog_uv": jump_h, "max_step_veog_uv": jump_v,
        "blink_occ": float(np.mean(bm)),
        "bp_0.1_4hz": _bp(0.1, 4.0), "bp_4_12hz": _bp(4.0, 12.0), "bp_12_30hz": _bp(12.0, 30.0),
    }


def _compute_calibration_audit() -> list[dict[str, Any]]:
    rows = []
    for nm in RECORDINGS:
        d = REAL_ROOT / nm
        info = json.loads((d / "info.json").read_text())
        exp_sha = info["files_sha256"]["signal.npy"]
        got_sha = file_sha256(d / "signal.npy")
        sig = np.load(d / "signal.npy", mmap_mode="r", allow_pickle=False)
        mk = pd.read_csv(d / "markers.csv")
        mrk = mk[mk["source"] == "mrk"].sort_values("pos_orig").reset_index(drop=True)
        mv = mrk[mrk["class_name"] != "Rest"]
        # Verify MOVE -> Rest intervals
        dts = []
        for idx in mv.index:
            if idx + 1 < len(mrk) and mrk.loc[idx + 1, "class_name"] == "Rest":
                dts.append((mrk.loc[idx + 1, "pos_orig"] - mrk.loc[idx, "pos_orig"]) / float(info["signal"]["fs"]))
        rows.append({
            "recording_id": nm,
            "sha256_match": got_sha == exp_sha,
            "fs_hz": float(info["signal"]["fs"]),
            "shape": str(tuple(sig.shape)),
            "dtype": str(sig.dtype),
            "clab": ";".join(info["signal"]["clab"]),
            "resolution": ";".join(f"{r:.8f}" for r in info["signal"]["resolution"]),
            "n_move_trials": int(len(mv)),
            "move_to_rest_min_s": round(float(np.min(dts)), 4),
            "move_to_rest_med_s": round(float(np.median(dts)), 4),
            "move_to_rest_max_s": round(float(np.max(dts)), 4),
            "pos_orig_1based_verified": bool((mrk["pos_orig"] >= 1).all()),
        })
    return rows


def main() -> None:
    OUT_REP.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.3})

    print("Step 5: Calibration & raw integrity audit...")
    cal_rows = _compute_calibration_audit()
    pd.DataFrame(cal_rows).to_csv(OUT_REP / "calibration_audit.csv", index=False)
    assert all(r["sha256_match"] for r in cal_rows), "Raw SHA-256 mismatch!"

    rec_analysis_rows: list[dict[str, Any]] = []
    art_rows: list[dict[str, Any]] = []
    final_qc_rows: list[dict[str, Any]] = []
    blink_val_summary: list[dict[str, Any]] = []
    cfg_comp_accum: dict[str, dict[str, Any]] = {
        "baseline_v1": {"valid": 0, "review": 0, "fail": 0, "time_s": 0.0, "drift_med": [], "drift_slope": [], "rms": [], "r_h": [], "r_v": [], "bp_lo": [], "bp_mid": [], "bp_hi": []},
        "adaptive_clean_rest_1.0s": {"valid": 0, "review": 0, "fail": 0, "time_s": 0.0, "drift_med": [], "drift_slope": [], "rms": [], "r_h": [], "r_v": [], "bp_lo": [], "bp_mid": [], "bp_hi": []},
        "bandpass_only_optimised": {"valid": 0, "review": 0, "fail": 0, "time_s": 0.0, "drift_med": [], "drift_slope": [], "rms": [], "r_h": [], "r_v": [], "bp_lo": [], "bp_mid": [], "bp_hi": []},
        "quality_validated_bp_only": {"valid": 0, "review": 0, "fail": 0, "time_s": 0.0, "drift_med": [], "drift_slope": [], "rms": [], "r_h": [], "r_v": [], "bp_lo": [], "bp_mid": [], "bp_hi": []},
    }
    sub12_plot_data: dict[str, Any] = {}
    blink_plot_data: dict[str, Any] = {}
    recovered_plot_rows: list[dict[str, Any]] = []

    for nm in RECORDINGS:
        print(f"Processing {nm}...")
        t_start_all = time.perf_counter()
        rec = load_recording(REAL_ROOT / nm)
        ev = resolve_markers(rec)
        raw_qc = raw_quality(rec.data_uv, rec.native_hz, ["EOG1", "EOG2", "EOG3", "EOG4"], flat_s=1.0, outlier_k=8.0)
        bp_raw, inv_bp = derive_bipolar(rec.data_uv, raw_qc["hard_invalid_mask"])

        sos = design_sos(rec.native_hz, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
        ginfo = estimate_guard_length(sos, rec.native_hz, padtype="odd")
        ring_s = float(ginfo["impulse_radius_s"])  # 1.755 s (99.9% impulse energy radius)
        filt_bp, guard_nat, _ = filter_runs(bp_raw, rec.native_hz, sos, invalid_mask=inv_bp, padtype="odd", guard_samples=ginfo["guard_samples"])

        t_blk = time.perf_counter()
        bm_nat, cands, binfo = detect_blinks(filt_bp[:, 1], rec.native_hz, invalid_mask=np.any(inv_bp, axis=1), k=4.0, min_width_s=0.06, max_width_s=0.60, min_distance_s=0.20, margin_s=0.05)
        blk_s = time.perf_counter() - t_blk

        rs_uv, inv_250, _ = resample_runs(filt_bp, rec.native_hz, 250.0, invalid_mask=inv_bp, kaiser_beta=5.0)
        bm_250, _ = map_intervals([(c["mask_start_s"], c["mask_end_s_excl"]) for c in cands], rs_uv.shape[0], 250.0)
        guard_runs_s = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(guard_nat, 1)]
        guard_250, _ = map_intervals(guard_runs_s, rs_uv.shape[0], 250.0)
        t_prep = time.perf_counter() - t_start_all

        # Build the 3 configurations
        t0 = time.perf_counter()
        ev_v1 = compute_baseline_variant(filt_bp, ev, rec.native_hz, method="med_fixed", window_s=1.0, min_clean_fraction=0.80, invalid_mask=inv_bp, guard_mask=guard_nat, blink_mask=bm_nat, detector_valid_mask=binfo["detector_valid_mask"])
        ep_v1, ebm_v1, ev_v1_ep = cut_epochs(rs_uv, bm_250, ev_v1, target_hz=250.0, tmin_s=0.0, tmax_s=4.0, guard_mask_250=guard_250)
        tr_v1, _ = mark_trials(ev_v1_ep, ep_v1, ebm_v1, invalid_mask_250=inv_250, fs_out=250.0)
        t_v1 = t_prep + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        ev_ad = compute_baseline_variant(filt_bp, ev, rec.native_hz, method="adaptive_clean_rest", window_s=1.0, min_clean_fraction=0.80, invalid_mask=inv_bp, guard_mask=guard_nat, blink_mask=bm_nat, detector_valid_mask=binfo["detector_valid_mask"])
        ep_ad, ebm_ad, ev_ad_ep = cut_epochs(rs_uv, bm_250, ev_ad, target_hz=250.0, tmin_s=0.0, tmax_s=4.0, guard_mask_250=guard_250)
        tr_ad, _ = mark_trials(ev_ad_ep, ep_ad, ebm_ad, invalid_mask_250=inv_250, fs_out=250.0)
        t_ad = t_prep + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        ev_bp = compute_baseline_variant(filt_bp, ev, rec.native_hz, method="none", window_s=0.0, min_clean_fraction=0.80, invalid_mask=inv_bp, guard_mask=guard_nat, blink_mask=bm_nat, detector_valid_mask=binfo["detector_valid_mask"])
        ep_bp, ebm_bp, ev_bp_ep = cut_epochs(rs_uv, bm_250, ev_bp, target_hz=250.0, tmin_s=0.0, tmax_s=4.0, guard_mask_250=guard_250)
        tr_bp, _ = mark_trials(ev_bp_ep, ep_bp, ebm_bp, invalid_mask_250=inv_250, fs_out=250.0)
        t_bp = t_prep + (time.perf_counter() - t0)

        # === STEP 2: Electrode Artifact Detection on 250 Hz calibrated unipolar + bipolar ===
        # Downsample raw calibrated 4-ch cleanly for artifact scanning (or use full 2500 Hz for derivative spikes!)
        # We run derivative spike detection at FULL 2500 Hz on raw calibrated unipolar channels so NO fast pop is smoothed away!
        raw_labels = [cm["original_label"] for cm in rec.channel_map]  # [hEOG_L, vEOG_U, vEOG_D, hEOG_R]
        deriv_masks_250 = np.zeros((rs_uv.shape[0], 4), dtype=bool)
        mad_masks_250 = np.zeros((rs_uv.shape[0], 4), dtype=bool)
        var_masks_250 = np.zeros((rs_uv.shape[0], 4), dtype=bool)
        ring_masks_250 = np.zeros((rs_uv.shape[0], 4), dtype=bool)

        ring_samp_250 = int(round(ring_s * 250.0))
        for c_idx, lbl in enumerate(raw_labels):
            x_full = rec.data_uv[:, c_idx]
            # 1. Derivative spike detection at native 2500 Hz (floor 50,000 uV/s = 500 uV / 10 ms)
            dm_nat, dm_info = detect_derivative_spikes(x_full, rec.native_hz, k=10.0, min_abs_uv_per_s=50000.0, dilation_s=0.05)
            d_runs_s = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(dm_nat, 1)]
            dm_250, _ = map_intervals(d_runs_s, rs_uv.shape[0], 250.0)
            deriv_masks_250[:, c_idx] = dm_250

            # Propagate 99.9% filter impulse ringing (+/-1.755 s) around detected discontinuities
            if d_runs_s:
                ring_ivs = [(max(0.0, s - ring_s), min(rs_uv.shape[0] / 250.0, e + ring_s)) for s, e in d_runs_s]
                rm_250, _ = map_intervals(ring_ivs, rs_uv.shape[0], 250.0)
                ring_masks_250[:, c_idx] = rm_250

            # 2. Adaptive MAD amplitude outliers (250 Hz subsampled raw calibrated)
            x_250 = x_full[::10][: rs_uv.shape[0]]
            mm_250, mm_info = detect_mad_amplitude_artifacts(x_250, k=8.0)
            mad_masks_250[:, c_idx] = mm_250

            # 3. Moving-window variance (1.0 s window, log10 variance MAD k=8)
            vm_250, vm_info = detect_moving_variance_artifacts(x_250, 250.0, window_s=1.0, k=8.0)
            var_masks_250[:, c_idx] = vm_250

            art_rows.append({
                "recording_id": nm,
                "channel": lbl,
                "mad_flagged_samples_250": int(mm_250.sum()),
                "mad_flagged_pct": round(100.0 * mm_250.mean(), 3),
                "mad_thresh_uv": round(float(mm_info.get("threshold_uv") or 0.0), 2),
                "deriv_raw_hits_2500": int(dm_info.get("raw_hit_samples", 0)),
                "deriv_flagged_samples_250": int(dm_250.sum()),
                "deriv_flagged_pct": round(100.0 * dm_250.mean(), 3),
                "deriv_thresh_uv_s": round(float(dm_info.get("threshold_uv_s") or 0.0), 1),
                "ringing_1.755s_flagged_pct": round(100.0 * ring_masks_250[:, c_idx].mean(), 3),
                "var_flagged_samples_250": int(vm_250.sum()),
                "var_flagged_pct": round(100.0 * vm_250.mean(), 3),
                "var_thresh_std_uv": round(float(vm_info.get("threshold_std_uv") or 0.0), 2),
            })

        any_deriv_250 = np.any(deriv_masks_250, axis=1)
        any_mad_250 = np.any(mad_masks_250, axis=1)
        any_var_250 = np.any(var_masks_250, axis=1)
        any_ring_250 = np.any(ring_masks_250, axis=1)

        if nm == "sub12_ses1_multigrasp_realMove":
            sub12_plot_data = {
                "hEOG_L_250": rec.data_uv[:, 0][::10][: rs_uv.shape[0]].copy(),
                "heog_filt_250": rs_uv[:, 0].copy(),
                "deriv_hL": deriv_masks_250[:, 0].copy(),
                "mad_hL": mad_masks_250[:, 0].copy(),
                "var_hL": var_masks_250[:, 0].copy(),
                "ring_hL": ring_masks_250[:, 0].copy(),
                "fs": 250.0,
            }

        # === STEP 1 & STEP 6: Trial-by-trial recovered validation + final PASS/REVIEW/FAIL ===
        v1_valid = tr_v1["valid"].to_numpy(dtype=bool)
        bp_valid = tr_bp["valid"].to_numpy(dtype=bool)

        rec_pass = rec_rev = rec_fail = 0
        for i in range(len(ev)):
            row = tr_bp.iloc[i]
            s = int(row["onset_250"])
            e = s + 1000
            ep_ok = str(row["epoch_status"]) == "OK" and 0 <= s and e <= rs_uv.shape[0]
            tg = bool(row["touches_guard"])
            if ep_ok:
                ep = ep_bp[i]
                bm = ebm_bp[i]
                has_nf = not bool(np.all(np.isfinite(ep)))
                has_fl = (float(row.get("heog_flat_frac", 0.0)) > 0.0) or (float(row.get("veog_flat_frac", 0.0)) > 0.0)
                m = _epoch_metrics(ep, bm, fs=250.0)
                mad_f = float(any_mad_250[s:e].mean())
                d_hit = bool(any_deriv_250[s:e].any())
                v_f = float(any_var_250[s:e].mean())
                r_hit = bool(any_ring_250[s:e].any())
                origin = "accepted_v1" if v1_valid[i] else ("recovered_by_bp_only" if bp_valid[i] else "failed_both")
                rec_analysis_rows.append({
                    "recording_id": nm,
                    "trial_uid": str(row["trial_uid"]),
                    "task_qualified_label": str(row["task_qualified_label"]),
                    "origin_group": origin,
                    "deriv_spike_hit": d_hit,
                    "ringing_hit": r_hit,
                    "mad_artifact_frac": round(mad_f, 4),
                    "var_artifact_frac": round(v_f, 4),
                    **{k: round(val, 4) for k, val in m.items()},
                })
                if origin == "recovered_by_bp_only":
                    recovered_plot_rows.append({"rec": nm, "max_abs_uv": m["max_abs_uv"], "blink_occ": m["blink_occ"], "rms_h": m["rms_heog_uv"], "rms_v": m["rms_veog_uv"]})
            else:
                has_nf = True
                has_fl = False
                m = {"max_abs_uv": float("nan"), "blink_occ": 0.0, "rms_heog_uv": float("nan"), "rms_veog_uv": float("nan"), "slope_heog_uv_s": float("nan"), "slope_veog_uv_s": float("nan"), "abs_median_heog_uv": float("nan"), "abs_median_veog_uv": float("nan")}
                mad_f = v_f = 0.0
                d_hit = r_hit = False

            tier, reasons = classify_trial_qc(
                epoch_ok=ep_ok,
                touches_guard=tg,
                has_nonfinite=has_nf,
                has_flatline=has_fl,
                max_abs_uv=m["max_abs_uv"],
                blink_occ=m["blink_occ"],
                mad_art_frac=mad_f,
                deriv_art_hit=d_hit,
                var_art_frac=v_f,
                ringing_hit=r_hit,
            )
            if tier == "PASS": rec_pass += 1
            elif tier == "REVIEW": rec_rev += 1
            else: rec_fail += 1

            final_qc_rows.append({
                "trial_uid": str(row["trial_uid"]),
                "recording_id": nm,
                "subject": str(row["subject"]),
                "session": str(row["session"]),
                "task": str(row["task"]),
                "original_trial_id": str(row["original_trial_id"]),
                "task_qualified_label": str(row["task_qualified_label"]),
                "exec_start_s": round(float(row["exec_start_s"]), 6),
                "onset_250": s,
                "end_exclusive_250": e,
                "accepted_in_baseline_v1": bool(v1_valid[i]),
                "accepted_in_adaptive_rest": bool(tr_ad.iloc[i]["valid"]),
                "accepted_in_bp_only": bool(bp_valid[i]),
                "qc_tier": tier,
                "qc_reasons": ";".join(reasons),
                "protocol_note": "CUE_MARKER_ESTIMATED_FROM_PROTOCOL;OFFLINE_ZERO_PHASE_FILTER",
                "max_abs_uv": round(m["max_abs_uv"], 2) if np.isfinite(m["max_abs_uv"]) else "",
                "blink_occupancy": round(m["blink_occ"], 4),
                "deriv_spike_hit": d_hit,
                "ringing_hit": r_hit,
                "mad_artifact_frac": round(mad_f, 4),
                "var_artifact_frac": round(v_f, 4),
            })

        # === STEP 3: Blink validation metrics (amplitude, width, prominence, H/V corr) ===
        v_filt = filt_bp[:, 1]
        h_filt = filt_bp[:, 0]
        med_v = float(np.median(v_filt))
        sig_v = 1.4826 * float(np.median(np.abs(v_filt - med_v)))
        pks, props = sp_signal.find_peaks(
            np.abs(v_filt - med_v),
            height=4.0 * sig_v,
            distance=int(0.20 * rec.native_hz),
            width=(int(0.06 * rec.native_hz), int(0.60 * rec.native_hz)),
            prominence=0.0,
            rel_height=0.5,
        )
        signs = np.where(v_filt[pks] >= med_v, 1, -1)
        amps = v_filt[pks]
        widths_s = props["widths"] / rec.native_hz
        proms = props["prominences"]
        # HEOG-VEOG correlation over +/-100 ms around each peak
        hw = int(0.10 * rec.native_hz)
        hv_cs = []
        for pk in pks[:min(500, len(pks))]:
            a0, a1 = max(0, pk - hw), min(len(v_filt), pk + hw)
            if np.std(h_filt[a0:a1]) > 0 and np.std(v_filt[a0:a1]) > 0:
                hv_cs.append(float(np.corrcoef(h_filt[a0:a1], v_filt[a0:a1])[0, 1]))
        blink_val_summary.append({
            "recording_id": nm,
            "n_candidates": int(len(pks)),
            "pos_count": int((signs == 1).sum()),
            "pos_pct": round(100.0 * (signs == 1).mean(), 1),
            "neg_count": int((signs == -1).sum()),
            "neg_pct": round(100.0 * (signs == -1).mean(), 1),
            "amp_median_uv": round(float(np.median(np.abs(amps))), 1),
            "amp_iqr_uv": round(float(np.percentile(np.abs(amps), 75) - np.percentile(np.abs(amps), 25)), 1),
            "width_median_s": round(float(np.median(widths_s)), 3),
            "width_iqr_s": round(float(np.percentile(widths_s, 75) - np.percentile(widths_s, 25)), 3),
            "prom_median_uv": round(float(np.median(proms)), 1),
            "hv_abs_corr_median": round(float(np.median(np.abs(hv_cs))), 3) if hv_cs else 0.0,
        })

        if nm == "sub23_ses1_reaching_realMove":
            # Grab 1 classic positive blink, 1 negative VEOG peak, and 1 high-HEOG saccade-like event
            pos_idx = np.flatnonzero((signs == 1) & (widths_s >= 0.09) & (widths_s <= 0.16))[0]
            neg_idx = np.flatnonzero((signs == -1) & (widths_s >= 0.09) & (widths_s <= 0.25))[0]
            # Ambiguous: wide or high-HEOG coupled event
            amb_cands = np.flatnonzero(widths_s > 0.22)
            amb_idx = amb_cands[0] if amb_cands.size > 0 else np.flatnonzero(signs == -1)[1]
            win_p = int(0.5 * rec.native_hz)
            blink_plot_data = {}
            for lbl_b, ix_b in [("Classic positive blink", pos_idx), ("Negative VEOG peak", neg_idx), ("Ambiguous wide event", amb_idx)]:
                pk = int(pks[ix_b])
                s0, e0 = max(0, pk - win_p), min(len(v_filt), pk + win_p)
                t_rel = (np.arange(s0, e0) - pk) / rec.native_hz
                blink_plot_data[lbl_b] = {"t": t_rel, "heog": h_filt[s0:e0], "veog": v_filt[s0:e0], "width_s": float(widths_s[ix_b]), "amp": float(amps[ix_b]), "peak_s": pk / rec.native_hz}

        # === STEP 4: Common-set configuration comparison accumulation ===
        common = v1_valid & tr_ad["valid"].to_numpy(dtype=bool) & bp_valid
        ep_ref = ep_bp[common]
        f_w, pxx_ref = sp_signal.welch(ep_ref, fs=250.0, window="hann", nperseg=500, axis=-1)
        def _mbp(pxx_a: np.ndarray, lo: float, hi: float) -> float:
            m = (f_w >= lo) & (f_w <= hi)
            return float(np.mean(np.trapezoid(pxx_a[..., m], f_w[m], axis=-1)))
        bp_ref = (_mbp(pxx_ref, 0.1, 4.0), _mbp(pxx_ref, 4.0, 12.0), _mbp(pxx_ref, 12.0, 30.0))

        for cfg_lbl, ep_c, tr_c, elapsed in [
            ("baseline_v1", ep_v1, tr_v1, t_v1),
            ("adaptive_clean_rest_1.0s", ep_ad, tr_ad, t_ad),
            ("bandpass_only_optimised", ep_bp, tr_bp, t_bp),
            ("quality_validated_bp_only", ep_bp, tr_bp, t_bp),
        ]:
            d = cfg_comp_accum[cfg_lbl]
            if cfg_lbl == "quality_validated_bp_only":
                d["valid"] += rec_pass
                d["review"] += rec_rev
                d["fail"] += rec_fail
            else:
                d["valid"] += int(tr_c["valid"].sum())
                d["fail"] += int((~tr_c["valid"]).sum())
            d["time_s"] += elapsed
            sub = ep_c[common]
            t_arr = np.arange(sub.shape[2], dtype=np.float64) / 250.0
            tc = t_arr - t_arr.mean()
            slopes = np.abs(np.sum(sub * tc[None, None, :], axis=-1) / float(np.sum(tc ** 2)))
            d["drift_med"].append(float(np.mean(np.abs(np.median(sub, axis=-1)))))
            d["drift_slope"].append(float(np.mean(slopes)))
            d["rms"].append(float(np.sqrt(np.mean(sub ** 2))))
            d["r_h"].append(float(np.corrcoef(sub[:, 0, :].ravel(), ep_ref[:, 0, :].ravel())[0, 1]))
            d["r_v"].append(float(np.corrcoef(sub[:, 1, :].ravel(), ep_ref[:, 1, :].ravel())[0, 1]))
            _, px = sp_signal.welch(sub, fs=250.0, window="hann", nperseg=500, axis=-1)
            d["bp_lo"].append(_mbp(px, 0.1, 4.0) / bp_ref[0])
            d["bp_mid"].append(_mbp(px, 4.0, 12.0) / bp_ref[1])
            d["bp_hi"].append(_mbp(px, 12.0, 30.0) / bp_ref[2])

    # Save CSV deliverables
    ra_df = pd.DataFrame(rec_analysis_rows)
    ra_df.to_csv(OUT_REP / "recovered_trials_analysis.csv", index=False)

    art_df = pd.DataFrame(art_rows)
    art_df.to_csv(OUT_REP / "electrode_artifact_analysis.csv", index=False)

    fq_df = pd.DataFrame(final_qc_rows)
    fq_df.to_csv(OUT_REP / "final_trial_quality.csv", index=False)

    bv_df = pd.DataFrame(blink_val_summary)
    bv_df.to_csv(OUT_REP / "blink_validation_summary.csv", index=False)

    comp_rows = []
    for k, d in cfg_comp_accum.items():
        n_tot = 700
        comp_rows.append({
            "configuration": k,
            "total_trials": n_tot,
            "clean_pass_trials": d["valid"],
            "review_trials": d["review"],
            "failed_trials": d["fail"],
            "clean_retention_pct": round(100.0 * d["valid"] / n_tot, 2),
            "artifact_contamination_pct": round(100.0 * (d["review"] + d["fail"]) / n_tot, 2) if k == "quality_validated_bp_only" else round(100.0 * d["fail"] / n_tot, 2),
            "mean_abs_epoch_median_uv": round(float(np.mean(d["drift_med"])), 2),
            "mean_abs_slope_uv_s": round(float(np.mean(d["drift_slope"])), 2),
            "mean_rms_uv": round(float(np.mean(d["rms"])), 2),
            "pearson_r_heog": round(float(np.mean(d["r_h"])), 6),
            "pearson_r_veog": round(float(np.mean(d["r_v"])), 6),
            "psd_ratio_0.1_4hz": round(float(np.mean(d["bp_lo"])), 6),
            "psd_ratio_4_12hz": round(float(np.mean(d["bp_mid"])), 6),
            "psd_ratio_12_30hz": round(float(np.mean(d["bp_hi"])), 6),
            "elapsed_s": round(d["time_s"], 2),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_REP / "final_configuration_comparison.csv", index=False)

    # === 300 DPI PUBLICATION FIGURES ===
    # Fig 1: Recovered (117) vs Originally Accepted (581) distributions
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    orig_g = ra_df[ra_df["origin_group"] == "accepted_v1"]
    rec_g = ra_df[ra_df["origin_group"] == "recovered_by_bp_only"]
    for ax, col, ttl, unit in [
        (axes[0], "rms_veog_uv", "VEOG RMS Amplitude", "µV"),
        (axes[1], "max_abs_uv", "Epoch Max |Amplitude|", "µV"),
        (axes[2], "blink_occ", "Epoch Blink Occupancy", "fraction"),
    ]:
        data_p = [orig_g[col].to_numpy(), rec_g[col].to_numpy()]
        bp = ax.boxplot(data_p, tick_labels=[f"Accepted v1\n(n={len(orig_g)})", f"Recovered\n(n={len(rec_g)})"], patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor("#1f77b4")
        bp["boxes"][1].set_facecolor("#2ca02c")
        for b in bp["boxes"]: b.set_alpha(0.75)
        ax.set_title(ttl)
        ax.set_ylabel(unit)
    fig.suptitle("Quality Comparison: Originally Accepted (v1) vs 117 Recovered Trials (Bandpass-Only)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_recovered_vs_accepted.png", dpi=DPI)
    plt.close(fig)

    # Fig 2: Subject 12 hEOG_L artifact detection overlays (minutes 15-20 zoomed!)
    t12 = np.arange(len(sub12_plot_data["hEOG_L_250"])) / 250.0 / 60.0  # minutes
    s0, e0 = int(15 * 60 * 250), min(len(t12), int(20 * 60 * 250))
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 7.2), sharex=True)
    axes[0].plot(t12[s0:e0], sub12_plot_data["hEOG_L_250"][s0:e0], lw=0.6, color="#333333", label="hEOG_L raw calibrated (µV)")
    dm_s = sub12_plot_data["deriv_hL"][s0:e0]
    if dm_s.any():
        axes[0].scatter(t12[s0:e0][dm_s], sub12_plot_data["hEOG_L_250"][s0:e0][dm_s], s=4, color="#d62728", label="Derivative spike mask")
    axes[0].set_ylabel("µV"); axes[0].legend(loc="upper right")
    axes[0].set_title("Subject 12 hEOG_L Electrode Disturbance & Artifact Masks (Minutes 15–20)")

    axes[1].plot(t12[s0:e0], sub12_plot_data["heog_filt_250"][s0:e0], lw=0.6, color="#1f77b4", label="HEOG filtered 0.1–30 Hz (µV)")
    mm_s = sub12_plot_data["mad_hL"][s0:e0]
    if mm_s.any():
        axes[1].scatter(t12[s0:e0][mm_s], sub12_plot_data["heog_filt_250"][s0:e0][mm_s], s=4, color="#ff7f0e", label="MAD amplitude outlier mask")
    axes[1].set_ylabel("µV"); axes[1].legend(loc="upper right")

    vm_s = sub12_plot_data["var_hL"][s0:e0].astype(float)
    rm_s = sub12_plot_data["ring_hL"][s0:e0].astype(float)
    axes[2].fill_between(t12[s0:e0], 0, vm_s, color="#9467bd", alpha=0.5, label="Moving-variance burst mask")
    axes[2].fill_between(t12[s0:e0], 0, rm_s * 0.5, color="#d62728", alpha=0.35, label="±1.755 s impulse-ringing zone")
    axes[2].set_ylabel("Flag"); axes[2].set_xlabel("Recording Time (minutes)"); axes[2].set_ylim(-0.05, 1.15)
    axes[2].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "02_subject12_artifact_overlays.png", dpi=DPI)
    plt.close(fig)

    # Fig 3: Representative blink / negative VEOG peak / ambiguous wide event waveforms
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), sharey=True)
    for ax, (ttl, d_b) in zip(axes, blink_plot_data.items()):
        ax.plot(d_b["t"], d_b["veog"], color="#d62728", lw=1.3, label="VEOG (µV)")
        ax.plot(d_b["t"], d_b["heog"], color="#1f77b4", lw=1.0, alpha=0.85, label="HEOG (µV)")
        ax.axvline(0.0, color="0.4", ls="--", lw=0.9)
        ax.set_title(f"{ttl}\nt={d_b['peak_s']:.1f} s, w={d_b['width_s']:.3f} s", fontsize=9.5)
        ax.set_xlabel("Time from peak (s)")
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Amplitude (µV)")
    fig.suptitle("Representative Blink-Detector Events (sub23_ses1_reaching_realMove, k=4.0)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_blink_representative_waveforms.png", dpi=DPI)
    plt.close(fig)

    # Fig 4: Per-recording PASS / REVIEW / FAIL quality breakdown
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    short = {"sub23_ses1_reaching_realMove": "sub23 reaching\n(n=300)", "sub23_ses1_multigrasp_realMove": "sub23 multigrasp\n(n=150)", "sub23_ses1_twist_realMove": "sub23 twist\n(n=100)", "sub12_ses1_multigrasp_realMove": "sub12 multigrasp\n(n=150)"}
    pv, rv, fv = [], [], []
    for nm in RECORDINGS:
        s_df = fq_df[fq_df["recording_id"] == nm]
        pv.append(int((s_df["qc_tier"] == "PASS").sum()))
        rv.append(int((s_df["qc_tier"] == "REVIEW").sum()))
        fv.append(int((s_df["qc_tier"] == "FAIL").sum()))
    x = np.arange(len(RECORDINGS))
    ax.bar(x, pv, color="#2ca02c", label=f"PASS ({sum(pv)}/700, {100*sum(pv)/700:.1f}%)")
    ax.bar(x, rv, bottom=pv, color="#ff7f0e", label=f"REVIEW ({sum(rv)}/700, {100*sum(rv)/700:.1f}%)")
    ax.bar(x, fv, bottom=np.array(pv)+np.array(rv), color="#d62728", label=f"FAIL ({sum(fv)}/700, {100*sum(fv)/700:.1f}%)")
    for i in range(len(RECORDINGS)):
        ax.text(i, pv[i] / 2, str(pv[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if rv[i] > 10:
            ax.text(i, pv[i] + rv[i] / 2, str(rv[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([short[nm] for nm in RECORDINGS])
    ax.set_ylabel("Number of Trials")
    ax.set_title("Final 3-Tier Quality Control Disposition Across All 4 Real ME Recordings (N=700)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "04_final_qc_per_recording.png", dpi=DPI)
    plt.close(fig)

    # Fig 5: Per-class PASS / REVIEW / FAIL breakdown
    cls_grp = fq_df.groupby(["task_qualified_label", "qc_tier"]).size().unstack(fill_value=0)
    for col in ("PASS", "REVIEW", "FAIL"):
        if col not in cls_grp.columns:
            cls_grp[col] = 0
    cls_grp = cls_grp[["PASS", "REVIEW", "FAIL"]]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    xc = np.arange(len(cls_grp))
    ax.bar(xc, cls_grp["PASS"], color="#2ca02c", label="PASS")
    ax.bar(xc, cls_grp["REVIEW"], bottom=cls_grp["PASS"], color="#ff7f0e", label="REVIEW")
    ax.bar(xc, cls_grp["FAIL"], bottom=cls_grp["PASS"] + cls_grp["REVIEW"], color="#d62728", label="FAIL")
    ax.set_xticks(xc); ax.set_xticklabels(cls_grp.index, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Trials")
    ax.set_title("Final Quality Control Breakdown by Task-Qualified Movement Class")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "05_final_qc_per_class.png", dpi=DPI)
    plt.close(fig)

    # === TERMINAL SUMMARY ===
    print("\n=== FINAL QC COUNTS (N=700) ===")
    print(fq_df["qc_tier"].value_counts().to_dict())
    print("\nPer-recording QC:")
    print(fq_df.groupby(["recording_id", "qc_tier"]).size().unstack(fill_value=0).to_string())
    print("\nTop REVIEW reasons:")
    rc = Counter()
    for s in fq_df[fq_df["qc_tier"] == "REVIEW"]["qc_reasons"]:
        for tok in str(s).split(";"):
            if tok: rc[tok] += 1
    print(dict(rc.most_common()))
    print("\nTop FAIL reasons:")
    fc = Counter()
    for s in fq_df[fq_df["qc_tier"] == "FAIL"]["qc_reasons"]:
        for tok in str(s).split(";"):
            if tok: fc[tok] += 1
    print(dict(fc.most_common()))

    print("\n=== RECOVERED (n=117) VS ORIGINALLY ACCEPTED (n=581) ===")
    cols_s = ["rms_heog_uv", "rms_veog_uv", "ptp_heog_uv", "ptp_veog_uv", "max_abs_uv", "blink_occ", "slope_heog_uv_s", "slope_veog_uv_s", "abs_median_heog_uv", "abs_median_veog_uv"]
    print(ra_df.groupby("origin_group")[cols_s].agg(["count", "median"]).round(3).to_string())
    print("\nArtifact hits in recovered vs accepted:")
    print(ra_df.groupby("origin_group")[["deriv_spike_hit", "ringing_hit"]].sum().to_string())
    print("\nRecovered trials QC tier breakdown:")
    print(fq_df[fq_df["accepted_in_bp_only"] & (~fq_df["accepted_in_baseline_v1"])]["qc_tier"].value_counts().to_dict())

    print("\n=== BLINK VALIDATION SUMMARY ===")
    print(bv_df.to_string(index=False))

    print("\n=== FINAL CONFIGURATION COMPARISON ===")
    print(comp_df.to_string(index=False))

    print("\n=== ELECTRODE ARTIFACT SUMMARY (sub12 hEOG_L highlighted) ===")
    print(art_df.to_string(index=False))


if __name__ == "__main__":
    main()
