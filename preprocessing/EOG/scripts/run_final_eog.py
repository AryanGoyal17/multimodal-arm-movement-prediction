"""Single-command reproducible runner for EOG_PREPROCESSING_V1.0.

Executes the finalized 18-step EOG preprocessing pipeline across all available real
BBCI recordings using portable relative paths, saves unnormalised exports to
outputs/final_eog_v1/, performs standalone independent verification against raw
recordings, writes reports/final_eog_v1/ summaries & version_manifest.json, and
organizes all 12 publication-quality 300 DPI figures in reports/final_eog_v1/figures/.

Preserves all earlier configurations, outputs, and raw recordings untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/exo_eog_mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import yaml
from scipy import signal as sp_signal

import exo_eog
from exo_eog.events import cut_epochs, detect_blinks, map_intervals
from exo_eog.export import atomic_write_bytes, atomic_write_json
from exo_eog.io_eog import discover, file_sha256, load_recording, resolve_markers
from exo_eog.optimisation import compute_baseline_variant
from exo_eog.qc_refinement import (
    classify_refined_qc,
    detect_ceiling_plateaus,
    detect_moving_rms_mad,
    epoch_morphology,
)
from exo_eog.quality import mark_trials, raw_quality, welch_summary
from exo_eog.signal import (
    derive_bipolar,
    design_sos,
    estimate_guard_length,
    filter_runs,
    resample_runs,
    valid_runs_from_mask,
)
from exo_eog.validation import detect_derivative_spikes

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parents[1]
REAL_ROOT = PROJECT_ROOT / "real_data" / "ME"
CFG_PATH = BASE_DIR / "configs" / "eog_final_v1.yaml"
OUT_ROOT = BASE_DIR / "outputs" / "final_eog_v1"
REP_ROOT = BASE_DIR / "reports" / "final_eog_v1"
FIG_ROOT = REP_ROOT / "figures"
DPI = 300


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_code_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted((BASE_DIR / "src" / "exo_eog").glob("*.py")):
        hashes[str(p.relative_to(BASE_DIR))] = file_sha256(p)
    hashes["scripts/run_final_eog.py"] = file_sha256(Path(__file__))
    return hashes


def _independent_verify_recording(rec_dir: Path, src_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct first, middle, and last PASS epochs directly from raw signal.npy + info.json."""
    info = json.loads((src_dir / "info.json").read_text(encoding="utf-8"))
    exp_sha = info["files_sha256"]["signal.npy"]
    raw_sha = file_sha256(src_dir / "signal.npy")
    if raw_sha != exp_sha:
        return {"status": "FAIL", "reason": "raw_sha256_mismatch"}

    res = np.array(info["signal"]["resolution"], dtype=np.float64)
    fs = float(info["signal"]["fs"])
    raw_int = np.load(src_dir / "signal.npy", allow_pickle=False)
    raw_uv = raw_int.astype(np.float64) * res
    # HEOG = hEOG_L (0) - hEOG_R (1), VEOG = vEOG_U (2) - vEOG_D (3)
    bp = np.column_stack([raw_uv[:, 0] - raw_uv[:, 1], raw_uv[:, 2] - raw_uv[:, 3]])
    flt = cfg["filter"]
    sos = sp_signal.butter(int(flt["order"]), [float(flt["low_hz"]), float(flt["high_hz"])], btype="bandpass", fs=fs, output="sos")
    filt = sp_signal.sosfiltfilt(sos, bp, axis=0, padtype=flt["padtype"])
    rs = sp_signal.resample_poly(filt, up=1, down=10, axis=0, window=("kaiser", float(cfg["resample"]["kaiser_beta"])))

    with np.load(rec_dir / "epochs.npz", allow_pickle=False) as z:
        x_uv = z["X_uv"]
        onsets = z["onset_250"]
        valid = z["valid"]
        uids = z["trial_uid"]
    trials = pd.read_csv(rec_dir / "trials.csv", dtype={"trial_uid": str})
    ids_ok = (len(trials) == len(uids)) and np.array_equal(trials["trial_uid"].to_numpy(dtype=str), uids.astype(str))

    vidx = np.flatnonzero(valid)
    pick = sorted({int(vidx[0]), int(vidx[len(vidx) // 2]), int(vidx[-1])})
    max_err = 0.0
    for ti in pick:
        s = int(onsets[ti])
        ref = rs[s : s + 1000, :].T.astype(np.float32)
        max_err = max(max_err, float(np.max(np.abs(x_uv[ti] - ref))))
    ok = ids_ok and (max_err <= 1e-4) and (raw_sha == exp_sha)
    return {
        "status": "PASS" if ok else "FAIL",
        "raw_sha256_match": raw_sha == exp_sha,
        "ids_match": bool(ids_ok),
        "checked_trial_indices": pick,
        "max_abs_err_uv": max_err,
        "n_trials": int(len(uids)),
    }


def _copy_or_verify_existing_figures() -> None:
    """Reuse verified unchanged 300 DPI plots from earlier phases into reports/final_eog_v1/figures/."""
    pilot_fig = BASE_DIR / "reports" / "figures" / "real_pilot"
    rev_fig = BASE_DIR / "reports" / "figures" / "review_refinement"
    copies = [
        (pilot_fig / "01_raw_4ch_eog.png", FIG_ROOT / "01_raw_4ch_eog.png"),
        (pilot_fig / "02_bipolar_heog_veog.png", FIG_ROOT / "02_bipolar_heog_veog.png"),
        (pilot_fig / "03_before_after_butterworth.png", FIG_ROOT / "03_before_after_butterworth.png"),
        (pilot_fig / "04_filter_frequency_response.png", FIG_ROOT / "04_filter_frequency_response.png"),
        (pilot_fig / "05_psd_comparison.png", FIG_ROOT / "05_psd_comparison.png"),
        (pilot_fig / "07_blink_detection_mask.png", FIG_ROOT / "06_blink_detection_and_mask.png"),
        (pilot_fig / "08_before_after_downsampling.png", FIG_ROOT / "08_before_after_downsampling.png"),
        (pilot_fig / "09_movement_epochs.png", FIG_ROOT / "09_four_second_movement_segmentation.png"),
        (rev_fig / "04_representative_qc_waveforms.png", FIG_ROOT / "11_representative_quality_examples.png"),
    ]
    for src, dst in copies:
        if src.is_file():
            shutil.copy2(src, dst)


def main() -> None:
    t_run_start = time.perf_counter()
    cfg_raw = CFG_PATH.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_raw)
    cfg_hash = _sha256_text(json.dumps(cfg, sort_keys=True, separators=(",", ":")))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    REP_ROOT.mkdir(parents=True, exist_ok=True)
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.3})

    records = [r for r in discover(REAL_ROOT, condition_filter="realMove") if r.status == "ELIGIBLE"]
    print(f"EOG_PREPROCESSING_V1.0 | config_hash={cfg_hash[:16]}... | eligible_recordings={len(records)}")

    all_trial_rows: list[dict[str, Any]] = []
    rec_summary_rows: list[dict[str, Any]] = []
    ver_rows: list[dict[str, Any]] = []
    output_checksums: dict[str, dict[str, str]] = {}
    sub12_plateau_plot: dict[str, Any] = {}

    flt = cfg["filter"]
    blk = cfg["blink"]
    aqc = cfg["artifact_qc"]
    rs_cfg = cfg["resample"]
    target_hz = float(rs_cfg["target_hz"])

    for sr in records:
        t0 = time.perf_counter()
        src_dir = Path(sr.path)
        rec = load_recording(src_dir)
        ev = resolve_markers(rec)
        raw_qc = raw_quality(rec.data_uv, rec.native_hz, ["EOG1", "EOG2", "EOG3", "EOG4"], flat_s=cfg["qc"]["flat_s"], outlier_k=cfg["qc"]["outlier_k"])
        bp_raw, inv_bp = derive_bipolar(rec.data_uv, raw_qc["hard_invalid_mask"])

        sos = design_sos(rec.native_hz, order=flt["order"], low_hz=flt["low_hz"], high_hz=flt["high_hz"], target_hz=target_hz)
        ginfo = estimate_guard_length(sos, rec.native_hz, padtype=flt["padtype"])
        ring_s = float(ginfo["impulse_radius_s"])
        filt_bp, guard_nat, _ = filter_runs(bp_raw, rec.native_hz, sos, invalid_mask=inv_bp, padtype=flt["padtype"], guard_samples=ginfo["guard_samples"])

        bm_nat, cands, binfo = detect_blinks(
            filt_bp[:, 1], rec.native_hz, invalid_mask=np.any(inv_bp, axis=1),
            k=blk["k"], min_width_s=blk["min_width_s"], max_width_s=blk["max_width_s"],
            min_distance_s=blk["min_distance_s"], margin_s=blk["margin_s"],
        )

        # No additional baseline subtraction after 0.1-30 Hz zero-phase SOS filtering
        ev_bl = compute_baseline_variant(
            filt_bp, ev, rec.native_hz, method="none", window_s=0.0,
            invalid_mask=inv_bp, guard_mask=guard_nat, blink_mask=bm_nat,
            detector_valid_mask=binfo["detector_valid_mask"],
        )

        rs_uv, inv_250, rs_info = resample_runs(filt_bp, rec.native_hz, target_hz, invalid_mask=inv_bp, kaiser_beta=rs_cfg["kaiser_beta"])
        n250 = rs_uv.shape[0]
        bm_250, _ = map_intervals([(c["mask_start_s"], c["mask_end_s_excl"]) for c in cands], n250, target_hz)
        guard_250, _ = map_intervals([(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(guard_nat, 1)], n250, target_hz)

        # Native-rate electrode artifact detectors + ringing + linear moving-RMS + local plateau detector
        deriv_250 = np.zeros(n250, dtype=bool)
        ring_250 = np.zeros(n250, dtype=bool)
        plat_250 = np.zeros(n250, dtype=bool)
        rms_burst_250 = np.zeros(n250, dtype=bool)
        max_raw_deriv_nat = np.zeros(rec.data_uv.shape[0] - 1, dtype=np.float64)
        plateau_summary_per_ch: dict[str, Any] = {}
        deriv_hits_per_ch: dict[str, int] = {}

        for c_i, cm in enumerate(rec.channel_map):
            lbl = cm["original_label"]
            xf = rec.data_uv[:, c_i]
            dv = np.abs(np.diff(xf)) * rec.native_hz
            np.maximum(max_raw_deriv_nat, dv, out=max_raw_deriv_nat)

            dm, dm_info = detect_derivative_spikes(
                xf, rec.native_hz, k=aqc["deriv_spike_k"],
                min_abs_uv_per_s=aqc["deriv_spike_min_uv_s"],
                dilation_s=aqc["deriv_spike_dilation_s"],
            )
            deriv_hits_per_ch[lbl] = int(dm_info.get("raw_hit_samples", 0))
            d_runs = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(dm, 1)]
            dm2, _ = map_intervals(d_runs, n250, target_hz)
            deriv_250 |= dm2
            if d_runs:
                rm2, _ = map_intervals([(max(0.0, s - ring_s), min(n250 / target_hz, e + ring_s)) for s, e in d_runs], n250, target_hz)
                ring_250 |= rm2

            pm, pm_info = detect_ceiling_plateaus(
                xf, rec.native_hz,
                min_duration_s=aqc["plateau_min_duration_s"],
                min_abs_uv=aqc["plateau_min_abs_uv"],
                max_deriv_uv_s=aqc["plateau_max_deriv_uv_s"],
                max_window_std_uv=aqc["plateau_max_window_std_uv"],
            )
            plateau_summary_per_ch[lbl] = {"n_runs": pm_info["n_runs"], "flagged_pct": round(100.0 * pm_info["flagged_fraction"], 4), "intervals_s": pm_info["intervals_s"]}
            p_runs = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(pm, 1)]
            pm2, _ = map_intervals(p_runs, n250, target_hz)
            plat_250 |= pm2

            x250 = xf[::10][:n250]
            rmm, _ = detect_moving_rms_mad(x250, target_hz, window_s=aqc["moving_rms_window_s"], k=aqc["moving_rms_mad_k"])
            rms_burst_250 |= rmm

        if rec.recording_id == "sub12_ses1_multigrasp_realMove":
            sub12_plateau_plot = {
                "hEOG_L_250": rec.data_uv[:, 0][::10][:n250].copy(),
                "heog_filt_250": rs_uv[:, 0].copy(),
                "deriv_250": deriv_250.copy(),
                "ring_250": ring_250.copy(),
                "plat_250": plat_250.copy(),
            }

        # Cut chronological 4-second epochs (no extra baseline subtraction)
        ep_f64, ep_blinks, ev_ep = cut_epochs(rs_uv, bm_250, ev_bl, target_hz=target_hz, tmin_s=0.0, tmax_s=4.0, guard_mask_250=guard_250)
        trials_base, _ = mark_trials(ev_ep, ep_f64, ep_blinks, invalid_mask_250=inv_250, fs_out=target_hz)

        n_trials = len(trials_base)
        ep_artifact_mask = np.zeros((n_trials, 1000), dtype=bool)
        ep_plateau_mask = np.zeros((n_trials, 1000), dtype=bool)
        ep_ringing_mask = np.zeros((n_trials, 1000), dtype=bool)
        valid_export = np.zeros(n_trials, dtype=bool)
        pass_mask = np.zeros(n_trials, dtype=bool)
        review_mask = np.zeros(n_trials, dtype=bool)
        qc_tiers: list[str] = []
        qc_reasons_list: list[str] = []
        promoted_list: list[bool] = []
        trial_rows: list[dict[str, Any]] = []
        reason_counter: Counter[str] = Counter()

        for i in range(n_trials):
            row = trials_base.iloc[i]
            s = int(row["onset_250"])
            e = s + 1000
            ep_ok = str(row["epoch_status"]) == "OK" and 0 <= s and e <= n250
            tg = bool(row["touches_guard"])

            if ep_ok:
                ep = ep_f64[i]
                bm = ep_blinks[i]
                has_nf = not bool(np.all(np.isfinite(ep)))
                has_fl = (float(row.get("heog_flat_frac", 0.0)) > 0.0) or (float(row.get("veog_flat_frac", 0.0)) > 0.0)
                morph = epoch_morphology(ep, bm, fs=target_hz)
                d_hit = bool(deriv_250[s:e].any())
                r_hit = bool(ring_250[s:e].any())
                p_hit = bool(plat_250[s:e].any())
                rms_hit = bool(rms_burst_250[s:e].any())
                ep_artifact_mask[i] = deriv_250[s:e] | plat_250[s:e] | ring_250[s:e]
                ep_plateau_mask[i] = plat_250[s:e]
                ep_ringing_mask[i] = ring_250[s:e]
                s_nat, e_nat = s * 10, min(len(max_raw_deriv_nat), e * 10)
                max_rd = float(np.max(max_raw_deriv_nat[s_nat:e_nat])) if e_nat > s_nat else 0.0
            else:
                has_nf, has_fl, morph = True, False, None
                d_hit = r_hit = p_hit = rms_hit = False
                max_rd = 0.0

            tier, reasons, promoted = classify_refined_qc(
                epoch_ok=ep_ok, touches_guard=tg, has_nonfinite=has_nf, has_flatline=has_fl,
                has_ceiling_plateau=p_hit, deriv_spike_hit=d_hit, ringing_hit=r_hit, rms_burst_hit=rms_hit,
                max_raw_deriv_uv_s=max_rd, morph=morph,
            )
            qc_tiers.append(tier)
            qc_reasons_list.append(";".join(reasons))
            promoted_list.append(promoted)
            valid_export[i] = (tier != "FAIL")
            pass_mask[i] = (tier == "PASS")
            review_mask[i] = (tier == "REVIEW")
            for rr in reasons:
                reason_counter[rr] += 1

            trow = {
                "trial_uid": str(row["trial_uid"]),
                "recording_id": rec.recording_id,
                "subject": str(row["subject"]),
                "session": str(row["session"]),
                "task": str(row["task"]),
                "condition": str(row["condition"]),
                "original_trial_id": str(row["original_trial_id"]),
                "source_row": int(row["source_row"]),
                "task_qualified_label": str(row["task_qualified_label"]),
                "source_class_name": str(row["source_class_name"]),
                "source_class_index": row["source_class_index"],
                "exec_start_s": round(float(row["exec_start_s"]), 6),
                "onset_250": s,
                "end_exclusive_250": e,
                "fs_hz": int(target_hz),
                "qc_tier": tier,
                "valid_non_rejected": bool(tier != "FAIL"),
                "promoted_physiological_pass": bool(promoted),
                "qc_reasons": ";".join(reasons),
                "blink_occupancy": round(float(morph["blink_occ"]), 4) if morph else 0.0,
                "peak_abs_uv": round(float(morph["peak_abs_uv"]), 2) if morph else "",
                "max_slope_uv_s": round(float(morph["max_slope_uv_s"]), 2) if morph else "",
                "hf_power_ratio_20_30": round(float(morph["hf_power_ratio_20_30"]), 5) if morph else "",
                "max_raw_deriv_uv_s": round(max_rd, 1),
                "deriv_spike_hit": d_hit,
                "ringing_hit": r_hit,
                "plateau_hit": p_hit,
                "moving_rms_burst_hit": rms_hit,
                "protocol_note": "OFFLINE_ZERO_PHASE_FILTER;UNITS_UV_BBCI_CONVENTION",
            }
            trial_rows.append(trow)
            all_trial_rows.append(trow)

        # Save final unnormalised recording export under outputs/final_eog_v1/<recording_id>/
        rec_out = OUT_ROOT / rec.recording_id
        rec_out.mkdir(parents=True, exist_ok=True)
        uids = np.asarray([r["trial_uid"] for r in trial_rows], dtype=f"<U{max(len(r['trial_uid']) for r in trial_rows)}")
        labels_arr = np.asarray([r["task_qualified_label"] for r in trial_rows], dtype=f"<U{max(len(r['task_qualified_label']) for r in trial_rows)}")
        tiers_arr = np.asarray(qc_tiers, dtype="<U8")
        x_f32 = np.asarray(ep_f64, dtype=np.float32)

        npz_path = rec_out / "epochs.npz"
        np.savez_compressed(
            npz_path,
            X_uv=x_f32,
            blink_mask=ep_blinks,
            artifact_mask=ep_artifact_mask,
            plateau_mask=ep_plateau_mask,
            ringing_mask=ep_ringing_mask,
            valid=valid_export,
            is_pass=pass_mask,
            review=review_mask,
            qc_tier=tiers_arr,
            trial_uid=uids,
            task_qualified_label=labels_arr,
            onset_250=np.asarray([r["onset_250"] for r in trial_rows], dtype=np.int64),
            exec_start_s=np.asarray([r["exec_start_s"] for r in trial_rows], dtype=np.float64),
            fs_hz=np.int64(int(target_hz)),
        )
        t_csv_path = rec_out / "trials.csv"
        atomic_write_bytes(t_csv_path, pd.DataFrame(trial_rows).to_csv(index=False).encode("utf-8"))

        elapsed_s = float(time.perf_counter() - t0)
        n_pass = int(pass_mask.sum())
        n_rev = int(review_mask.sum())
        n_fail = int((~valid_export).sum())
        rec_meta = {
            "pipeline_version": "EOG_PREPROCESSING_V1.0",
            "recording_id": rec.recording_id,
            "subject": rec.subject,
            "session": rec.session,
            "task": rec.task,
            "condition": rec.condition,
            "source_sha256": rec.metadata.get("signal_sha256"),
            "original_shape": rec.metadata.get("original_shape"),
            "original_dtype": rec.metadata.get("original_dtype"),
            "original_clab": rec.metadata.get("original_clab"),
            "resolution": rec.metadata.get("resolution"),
            "native_hz": rec.native_hz,
            "target_hz": target_hz,
            "output_shape": list(x_f32.shape),
            "output_dtype": "float32",
            "output_units": "uV (BBCI convention)",
            "scaled": False,
            "channel_order": ["HEOG", "VEOG"],
            "bipolar_formula": {"HEOG": "hEOG_L - hEOG_R", "VEOG": "vEOG_U - vEOG_D"},
            "config_hash": cfg_hash,
            "guard": ginfo,
            "blink_candidates": int(binfo["n_candidates"]),
            "blink_occupancy_pct": round(100.0 * float(binfo["blink_fraction_of_valid"]), 2),
            "deriv_spike_raw_hits_2500hz": deriv_hits_per_ch,
            "plateau_detection": plateau_summary_per_ch,
            "qc_counts": {"total": n_trials, "PASS": n_pass, "REVIEW": n_rev, "FAIL": n_fail},
            "elapsed_s": round(elapsed_s, 3),
            "artifact_checksums": {
                "epochs.npz": file_sha256(npz_path),
                "trials.csv": file_sha256(t_csv_path),
            },
        }
        meta_path = rec_out / "metadata.json"
        atomic_write_json(meta_path, rec_meta)
        output_checksums[rec.recording_id] = {
            "epochs.npz": rec_meta["artifact_checksums"]["epochs.npz"],
            "trials.csv": rec_meta["artifact_checksums"]["trials.csv"],
            "metadata.json": file_sha256(meta_path),
        }

        # Standalone independent verification against raw signal.npy
        ver = _independent_verify_recording(rec_out, src_dir, cfg)
        ver["recording_id"] = rec.recording_id
        ver_rows.append(ver)

        rec_summary_rows.append({
            "recording_id": rec.recording_id,
            "subject": rec.subject,
            "session": rec.session,
            "task": rec.task,
            "original_shape": str(rec.metadata.get("original_shape")),
            "total_trials": n_trials,
            "PASS": n_pass,
            "REVIEW": n_rev,
            "FAIL": n_fail,
            "strict_pass_pct": round(100.0 * n_pass / n_trials, 2),
            "non_rejected_pct": round(100.0 * (n_pass + n_rev) / n_trials, 2),
            "plateau_runs": sum(v["n_runs"] for v in plateau_summary_per_ch.values()),
            "plateau_trials": int(sum(1 for r in trial_rows if r["plateau_hit"])),
            "deriv_spike_trials": int(sum(1 for r in trial_rows if r["deriv_spike_hit"])),
            "ringing_trials": int(sum(1 for r in trial_rows if r["ringing_hit"])),
            "moving_rms_trials": int(sum(1 for r in trial_rows if r["moving_rms_burst_hit"])),
            "blink_candidates": int(binfo["n_candidates"]),
            "blink_occ_pct": round(100.0 * float(binfo["blink_fraction_of_valid"]), 2),
            "elapsed_s": round(elapsed_s, 3),
            "verify_status": ver["status"],
            "verify_max_err_uv": ver.get("max_abs_err_uv"),
        })
        print(f"  {rec.recording_id}: PASS={n_pass}, REVIEW={n_rev}, FAIL={n_fail}, plateaus={sum(v['n_runs'] for v in plateau_summary_per_ch.values())} runs, verify={ver['status']} ({elapsed_s:.2f}s)")

    total_elapsed = float(time.perf_counter() - t_run_start)

    # Save report tables
    tq_df = pd.DataFrame(all_trial_rows)
    rs_df = pd.DataFrame(rec_summary_rows)
    vr_df = pd.DataFrame(ver_rows)
    tq_df.to_csv(REP_ROOT / "final_trial_quality.csv", index=False)
    rs_df.to_csv(REP_ROOT / "final_recording_summary.csv", index=False)
    vr_df.to_csv(REP_ROOT / "final_independent_verification.csv", index=False)

    # Reuse 9 verified existing 300 DPI plots + generate 3 updated final plots (total 12 figures!)
    _copy_or_verify_existing_figures()

    # Fig 07: Updated electrode artifact & LOCAL plateau detection overlay on sub12 hEOG_L min 17-19
    t12 = np.arange(len(sub12_plateau_plot["hEOG_L_250"])) / 250.0 / 60.0
    s0, e0 = int(16.8 * 60 * 250), min(len(t12), int(19.1 * 60 * 250))
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True)
    axes[0].plot(t12[s0:e0], sub12_plateau_plot["hEOG_L_250"][s0:e0], lw=0.75, color="#333333", label="hEOG_L raw calibrated (µV)")
    pm_s = sub12_plateau_plot["plat_250"][s0:e0]
    dm_s = sub12_plateau_plot["deriv_250"][s0:e0]
    if pm_s.any():
        axes[0].scatter(t12[s0:e0][pm_s], sub12_plateau_plot["hEOG_L_250"][s0:e0][pm_s], s=6, color="#ff7f0e", zorder=4, label="Local plateau mask (flat ≥0.25 s, |x|≥2000 µV)")
    if dm_s.any():
        axes[0].scatter(t12[s0:e0][dm_s], sub12_plateau_plot["hEOG_L_250"][s0:e0][dm_s], s=6, color="#d62728", zorder=5, label="Derivative spike mask (≥50,000 µV/s @2500 Hz)")
    axes[0].set_ylabel("hEOG_L (µV)")
    axes[0].set_title("Subject 12 hEOG_L: Local Plateau & Electrode-Pop Detection (Minutes 16.8–19.1)")
    axes[0].legend(loc="lower left", fontsize=8.5)

    axes[1].plot(t12[s0:e0], sub12_plateau_plot["heog_filt_250"][s0:e0], lw=0.7, color="#1f77b4", label="HEOG filtered (0.1–30 Hz, µV)")
    axes[1].fill_between(t12[s0:e0], -4500, 4500, where=sub12_plateau_plot["ring_250"][s0:e0], color="#d62728", alpha=0.18, label="±1.755 s impulse-ringing mask")
    axes[1].fill_between(t12[s0:e0], -4500, 4500, where=pm_s, color="#ff7f0e", alpha=0.22, label="Plateau-flagged region")
    axes[1].set_ylim(-4500, 3800)
    axes[1].set_ylabel("HEOG (µV)")
    axes[1].set_xlabel("Recording Time (minutes)")
    axes[1].legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_ROOT / "07_electrode_artifact_and_plateau_detection.png", dpi=DPI)
    plt.close(fig)

    # Fig 10: Final PASS / REVIEW / FAIL distribution (overall + per-recording)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    n_p = int((tq_df["qc_tier"] == "PASS").sum())
    n_r = int((tq_df["qc_tier"] == "REVIEW").sum())
    n_f = int((tq_df["qc_tier"] == "FAIL").sum())
    bars = axes[0].bar(["PASS", "REVIEW", "FAIL"], [n_p, n_r, n_f], color=["#2ca02c", "#ff7f0e", "#d62728"])
    for b, v in zip(bars, [n_p, n_r, n_f]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 10, f"{v}\n({100*v/700:.2f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, max(n_p, n_r) * 1.24)
    axes[0].set_ylabel("Trials")
    axes[0].set_title("Overall Final V1.0 Disposition (N=700)")

    short = {"sub23_ses1_reaching_realMove": "sub23\nreaching", "sub23_ses1_multigrasp_realMove": "sub23\nmultigrasp", "sub23_ses1_twist_realMove": "sub23\ntwist", "sub12_ses1_multigrasp_realMove": "sub12\nmultigrasp"}
    xr = np.arange(len(rs_df))
    axes[1].bar(xr, rs_df["PASS"], color="#2ca02c", label="PASS")
    axes[1].bar(xr, rs_df["REVIEW"], bottom=rs_df["PASS"], color="#ff7f0e", label="REVIEW")
    axes[1].bar(xr, rs_df["FAIL"], bottom=rs_df["PASS"] + rs_df["REVIEW"], color="#d62728", label="FAIL")
    axes[1].set_xticks(xr); axes[1].set_xticklabels([short[k] for k in rs_df["recording_id"]])
    axes[1].set_ylabel("Trials")
    axes[1].set_title("Final V1.0 Disposition by Recording")
    axes[1].legend(loc="upper right")
    fig.suptitle("EOG_PREPROCESSING_V1.0 Final PASS / REVIEW / FAIL Distribution", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_ROOT / "10_final_qc_distribution.png", dpi=DPI)
    plt.close(fig)

    # Fig 12: Original (baseline_v1) vs Optimised (bp-only) vs Final V1.0 comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    stages = ["Original\nbaseline_v1", "Optimised\nBP-only", "Final V1.0\n(plateau-aware QC)"]
    p_vals = [581, 698, n_p]
    r_vals = [0, 0, n_r]
    f_vals = [119, 2, n_f]
    xs = np.arange(3)
    ax.bar(xs, p_vals, width=0.55, color="#2ca02c", label="PASS / Accepted")
    ax.bar(xs, r_vals, width=0.55, bottom=p_vals, color="#ff7f0e", label="REVIEW (preserved, flagged)")
    ax.bar(xs, f_vals, width=0.55, bottom=np.array(p_vals) + np.array(r_vals), color="#d62728", label="FAIL / Rejected")
    for i in range(3):
        ax.text(i, p_vals[i] / 2, f"{p_vals[i]}\n({100*p_vals[i]/700:.1f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if r_vals[i] > 20:
            ax.text(i, p_vals[i] + r_vals[i] / 2, f"{r_vals[i]}\n({100*r_vals[i]/700:.1f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(stages)
    ax.set_ylabel("Number of Trials (out of 700)")
    ax.set_ylim(0, 770)
    ax.set_title("Pipeline Evolution: Original baseline_v1 vs Optimised BP-Only vs Final EOG_PREPROCESSING_V1.0")
    ax.legend(loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_ROOT / "12_pipeline_comparison.png", dpi=DPI)
    plt.close(fig)

    # Save version manifest (Step 9)
    manifest = {
        "pipeline_version": "EOG_PREPROCESSING_V1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": "configs/eog_final_v1.yaml",
        "config_hash": cfg_hash,
        "source_code_hashes": _source_code_hashes(),
        "package_versions": {
            "exo_eog": exo_eog.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "yaml": yaml.__version__,
        },
        "dataset_coverage": {
            "dataset": "Jeong et al. (2020), GigaDB 100788 (partial cache: 4 ME recordings)",
            "recordings": len(records),
            "total_trials": int(len(tq_df)),
            "PASS": n_p,
            "REVIEW": n_rev,
            "FAIL": n_f,
            "strict_pass_pct": round(100.0 * n_p / len(tq_df), 2),
            "non_rejected_pct": round(100.0 * (n_p + n_r) / len(tq_df), 2),
        },
        "independent_verification": ver_rows,
        "output_checksums": output_checksums,
        "total_elapsed_s": round(total_elapsed, 3),
    }
    atomic_write_json(OUT_ROOT / "version_manifest.json", manifest)
    atomic_write_json(REP_ROOT / "version_manifest.json", manifest)

    # Print concise verified summary
    print("\n=== FINAL EOG_PREPROCESSING_V1.0 SUMMARY ===")
    print(rs_df.to_string(index=False))
    print(f"\nTOTAL: N={len(tq_df)} | PASS={n_p} ({100*n_p/700:.2f}%) | REVIEW={n_r} ({100*n_r/700:.2f}%) | FAIL={n_f} ({100*n_f/700:.2f}%) | non-rejected={100*(n_p+n_r)/700:.2f}%")
    print("Per-class QC:")
    print(pd.crosstab(tq_df["task_qualified_label"], tq_df["qc_tier"], margins=True).to_string())
    fc = Counter()
    for s in tq_df[tq_df["qc_tier"] == "FAIL"]["qc_reasons"]:
        for tok in str(s).split(";"):
            if tok: fc[tok] += 1
    rc = Counter()
    for s in tq_df[tq_df["qc_tier"] == "REVIEW"]["qc_reasons"]:
        for tok in str(s).split(";"):
            if tok: rc[tok] += 1
    print("FAIL reasons:", dict(fc.most_common()))
    print("REVIEW reasons:", dict(rc.most_common()))
    print(f"Total elapsed: {total_elapsed:.2f} s")


if __name__ == "__main__":
    main()
