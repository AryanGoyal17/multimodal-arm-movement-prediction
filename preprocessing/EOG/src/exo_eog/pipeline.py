"""End-to-end single-recording and batch orchestration for the EOG preprocessing pipeline."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exo_eog.config import config_hash, guard_output_path, validate_config
from exo_eog.events import baseline_offsets, cut_epochs, detect_blinks, map_intervals
from exo_eog.export import atomic_write_bytes, atomic_write_json, verify_run_independent, write_manifest, write_recording
from exo_eog.io_eog import (
    audit_eeg_alignment,
    discover,
    file_sha256,
    load_recording,
    resolve_markers,
    write_channel_map_csv,
    write_inventory_csv,
)
from exo_eog.plotting import save_all_diagnostic_figures
from exo_eog.quality import mark_trials, raw_quality, welch_summary
from exo_eog.signal import derive_bipolar, design_sos, estimate_guard_length, filter_runs, resample_runs


def process_single_recording(
    source_path: str | Path,
    cfg: dict[str, Any],
    run_dir: str | Path,
    *,
    fig_dir: str | Path | None = None,
    trial_root: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Process exactly one recording end-to-end in float64 uV and export unscaled float32 epochs."""
    t_start = time.perf_counter()
    src_p = Path(source_path).expanduser().resolve()
    guard_output_path(run_dir, src_p.parent)

    # 1. Load & calibrate 4-channel EOG
    rec = load_recording(
        src_p,
        electrode_map=cfg["source"]["electrode_map"],
        units_override=cfg["source"]["units"],
        time_origin_s=cfg["source"]["time_origin"],
    )
    validate_config(cfg, native_hz=rec.native_hz)
    cfg_h = config_hash(cfg)

    # 2. Resolve canonical event ledger
    events_df = resolve_markers(rec, marker_schema=cfg["source"]["marker_schema"])

    # 3. Raw 4-channel quality inspection + Welch PSD
    raw_qc = raw_quality(
        rec.data_uv,
        rec.native_hz,
        ["EOG1", "EOG2", "EOG3", "EOG4"],
        flat_s=cfg["qc"]["flat_s"],
        outlier_k=cfg["qc"]["outlier_k"],
    )
    welch_raw_4 = welch_summary(rec.data_uv, rec.native_hz, ["EOG1", "EOG2", "EOG3", "EOG4"], invalid_mask=raw_qc["hard_invalid_mask"])

    # 4. Bipolar HEOG / VEOG derivation
    bipolar_raw, inv_bipolar = derive_bipolar(rec.data_uv, raw_qc["hard_invalid_mask"])
    welch_raw_bp = welch_summary(bipolar_raw, rec.native_hz, ["HEOG", "VEOG"], invalid_mask=inv_bipolar)

    # 5. Continuous SOS Butterworth bandpass filtering + edge guard estimation
    flt = cfg["filter"]
    sos = design_sos(
        rec.native_hz,
        order=flt["order"],
        low_hz=flt["low_hz"],
        high_hz=flt["high_hz"],
        target_hz=cfg["resample"]["target_hz"],
    )
    guard_info = estimate_guard_length(sos, rec.native_hz, padtype=flt["padtype"])
    filtered_bp, guard_mask_nat, filter_info = filter_runs(
        bipolar_raw,
        rec.native_hz,
        sos,
        invalid_mask=inv_bipolar,
        padtype=flt["padtype"],
        guard_samples=guard_info["guard_samples"],
    )
    welch_filt_bp = welch_summary(filtered_bp, rec.native_hz, ["HEOG", "VEOG"], invalid_mask=inv_bipolar)

    # 6. Adaptive MAD blink-candidate detection on native-rate VEOG (does not modify filtered_bp)
    blk = cfg["blink"]
    blink_mask_nat, blink_cands, blink_info = detect_blinks(
        filtered_bp[:, 1],
        rec.native_hz,
        invalid_mask=np.any(inv_bipolar, axis=1),
        k=blk["k"],
        min_width_s=blk["min_width_s"],
        max_width_s=blk["max_width_s"],
        min_distance_s=blk["min_distance_s"],
        margin_s=blk["margin_s"],
    )

    # 7. Pre-cue resting baseline offsets (provisional + finalized after blink masking)
    bl_cfg = cfg["baseline"]
    events_bl = baseline_offsets(
        filtered_bp,
        events_df,
        rec.native_hz,
        window_s_relative_to_cue=tuple(bl_cfg["window_s_relative_to_cue"]),
        min_clean_fraction=bl_cfg["min_clean_fraction"],
        invalid_mask=inv_bipolar,
        guard_mask=guard_mask_nat,
        blink_mask=blink_mask_nat,
        detector_valid_mask=blink_info["detector_valid_mask"],
    )

    # 8. Anti-aliased polyphase resampling onto global 250 Hz clock
    rs_cfg = cfg["resample"]
    target_hz = float(rs_cfg["target_hz"])
    resampled_uv, inv_250, rs_info = resample_runs(
        filtered_bp,
        rec.native_hz,
        target_hz,
        invalid_mask=inv_bipolar,
        kaiser_beta=rs_cfg["kaiser_beta"],
    )
    n_target = resampled_uv.shape[0]

    # Map blink & guard intervals via Boolean interval overlap (never filter categorical masks)
    blink_ivs_s = [(c["mask_start_s"], c["mask_end_s_excl"]) for c in blink_cands]
    blink_mask_250, mapped_blink_ivs = map_intervals(blink_ivs_s, n_target, target_hz)

    # Also build guard mask at 250 Hz strictly from native guard runs
    from exo_eog.signal import valid_runs_from_mask
    guard_runs_s = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(guard_mask_nat, 1)]
    guard_mask_250, _ = map_intervals(guard_runs_s, n_target, target_hz)

    # 9. Cut chronological 4-second epochs and subtract stored baseline offsets ONCE
    ep_cfg = cfg["epoch"]
    epochs_f64, epoch_blinks, events_ep = cut_epochs(
        resampled_uv,
        blink_mask_250,
        events_bl,
        target_hz=target_hz,
        tmin_s=ep_cfg["tmin_s"],
        tmax_s=ep_cfg["tmax_s"],
        guard_mask_250=guard_mask_250,
    )

    # 10. Finalize trial QC flags (valid vs review separate; never deletes trials)
    trials_final, qc_summary = mark_trials(
        events_ep,
        epochs_f64,
        epoch_blinks,
        invalid_mask_250=inv_250,
        fs_out=target_hz,
        flat_s=cfg["qc"]["flat_s"],
        outlier_k=cfg["qc"]["outlier_k"],
        review_fraction_threshold=cfg["qc"]["review_fraction"],
    )

    # Combine raw QC intervals and blink candidate intervals into intervals.csv
    iv_rows = list(raw_qc["intervals"].to_dict(orient="records"))
    for c in blink_cands:
        ms = int(np.floor(c["mask_start_s"] * target_hz))
        me = int(np.ceil(c["mask_end_s_excl"] * target_hz))
        iv_rows.append(
            {
                "channel": "VEOG",
                "start_sample": c["mask_start_sample"],
                "end_sample_excl": c["mask_end_sample_excl"],
                "start_s": c["mask_start_s"],
                "end_s_excl": c["mask_end_s_excl"],
                "mapped_250_start": ms,
                "mapped_250_end_excl": me,
                "reason": "BLINK_CANDIDATE",
                "severity": "review",
            }
        )
    intervals_df = pd.DataFrame(iv_rows)

    # Optional EEG trial-table alignment audit
    eeg_audit = None
    if trial_root is not None:
        tr = Path(trial_root)
        cand_csv = tr / f"{rec.recording_id}_trials.csv" if tr.is_dir() else tr
        if cand_csv.is_file():
            eeg_df = pd.read_csv(cand_csv, dtype={"trial_uid": str})
            eeg_audit = audit_eeg_alignment(trials_final, eeg_df, eeg_hz=target_hz)

    elapsed_s = float(time.perf_counter() - t_start)
    src_sha = rec.metadata.get("signal_sha256") if src_p.is_dir() else file_sha256(src_p)
    metadata = {
        "recording_id": rec.recording_id,
        "source_path": rec.source_path,
        "source_sha256": src_sha,
        "format": rec.format,
        "subject": rec.subject,
        "session": rec.session,
        "task": rec.task,
        "condition": rec.condition,
        "synthetic_fixture": bool(rec.metadata.get("synthetic_fixture", False)),
        "native_hz": rec.native_hz,
        "target_hz": target_hz,
        "units_raw": rec.units_raw,
        "conversion_to_uv": rec.conversion_factor,
        "original_shape": rec.metadata.get("original_shape"),
        "original_dtype": rec.metadata.get("original_dtype"),
        "original_clab": rec.metadata.get("original_clab"),
        "resolution": rec.metadata.get("resolution"),
        "physical_units_note": rec.metadata.get("physical_units_note"),
        "units_confirmed_in_header": rec.metadata.get("units_confirmed_in_header"),
        "has_explicit_cue_marker": rec.metadata.get("has_explicit_cue_marker"),
        "cue_estimation_rule": rec.metadata.get("cue_estimation_rule"),
        "int16_extreme_pos_counts": rec.metadata.get("int16_extreme_pos_counts"),
        "int16_extreme_neg_counts": rec.metadata.get("int16_extreme_neg_counts"),
        "n_rest_markers": rec.metadata.get("n_rest_markers"),
        "n_movement_markers": rec.metadata.get("n_movement_markers"),
        "time_origin_s": rec.time_origin_s,
        "channel_map": rec.channel_map,
        "bipolar_definition": rec.metadata.get("bipolar_label_formula", {"HEOG": "EOG1 - EOG4", "VEOG": "EOG2 - EOG3"}),
        "config_hash": cfg_h,
        "filter": cfg["filter"],
        "guard": guard_info,
        "filter_blocks": {k: v for k, v in filter_info.items() if k != "guard"},
        "blink_detector": {k: v for k, v in blink_info.items() if k != "detector_valid_mask"},
        "baseline": cfg["baseline"],
        "resample": {k: v for k, v in rs_info.items() if k != "blocks"},
        "resample_blocks": rs_info.get("blocks", []),
        "epoch": cfg["epoch"],
        "qc_summary": qc_summary,
        "welch_freq_resolution_raw_hz": welch_raw_bp.get("freq_resolution_hz"),
        "welch_freq_resolution_filt_hz": welch_filt_bp.get("freq_resolution_hz"),
        "eeg_alignment_audit": eeg_audit,
        "elapsed_s": elapsed_s,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    exp_res = write_recording(
        run_dir,
        recording_id=rec.recording_id,
        epochs_uv_f64=epochs_f64,
        blink_mask=epoch_blinks,
        trials_df=trials_final,
        intervals_df=intervals_df,
        metadata=metadata,
        overwrite=overwrite,
    )

    saved_figs: dict[str, Path] = {}
    if fig_dir is not None:
        raw_lbls = [f"{cm['electrode_identity']} ({cm['original_label']})" for cm in rec.channel_map]
        bp_def = rec.metadata.get("bipolar_label_formula", {"HEOG": "EOG1 - EOG4", "VEOG": "EOG2 - EOG3"})
        bp_lbls = [f"HEOG = {bp_def['HEOG']}", f"VEOG = {bp_def['VEOG']}"]
        saved_figs = save_all_diagnostic_figures(
            fig_dir,
            recording_id=rec.recording_id,
            raw_4ch_uv=rec.data_uv,
            bipolar_raw_uv=bipolar_raw,
            bipolar_filt_uv=filtered_bp,
            native_hz=rec.native_hz,
            sos=sos,
            low_hz=flt["low_hz"],
            high_hz=flt["high_hz"],
            welch_raw=welch_raw_bp,
            welch_filt=welch_filt_bp,
            blink_mask_native=blink_mask_nat,
            blink_candidates=blink_cands,
            resampled_uv=resampled_uv,
            target_hz=target_hz,
            epochs_uv=epochs_f64,
            trials_df=trials_final,
            is_synthetic=bool(rec.metadata.get("synthetic_fixture", False)),
            raw_channel_labels=raw_lbls,
            bipolar_labels=bp_lbls,
        )

    return {
        "recording_id": rec.recording_id,
        "source_path": rec.source_path,
        "source_sha256": metadata["source_sha256"],
        "output_dir": exp_res["output_dir"],
        "epochs_sha256": exp_res["epochs_sha256"],
        "trials_sha256": exp_res["trials_sha256"],
        "config_hash": cfg_h,
        "n_trials": qc_summary["total_trials"],
        "n_valid": qc_summary["valid_trials"],
        "n_invalid": qc_summary["invalid_trials"],
        "n_review": qc_summary["review_trials"],
        "recording_flagged_for_review": qc_summary["recording_flagged_for_review"],
        "status": "OK",
        "failure_detail": "",
        "elapsed_s": elapsed_s,
        "channel_map": rec.channel_map,
        "raw_qc_stats": raw_qc["channel_stats"],
        "welch_raw_4ch": welch_raw_4,
        "welch_raw_bp": welch_raw_bp,
        "welch_filt_bp": welch_filt_bp,
        "guard": guard_info,
        "blink_info": {k: v for k, v in blink_info.items() if k != "detector_valid_mask"},
        "qc_summary": qc_summary,
        "figures": {k: str(v) for k, v in saved_figs.items()},
        "metadata": metadata,
    }


def run_batch(
    source_root: str | Path,
    cfg: dict[str, Any],
    run_dir: str | Path,
    *,
    reports_dir: str | Path | None = None,
    trial_root: str | Path | None = None,
    condition_filter: str = "realMove",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Discover and process every ELIGIBLE recording independently with frozen settings."""
    src_r = Path(source_root).expanduser().resolve()
    out_r = Path(run_dir).expanduser().resolve()
    guard_output_path(out_r, src_r)
    rep_r = Path(reports_dir).expanduser().resolve() if reports_dir is not None else out_r / "reports"
    rep_r.mkdir(parents=True, exist_ok=True)
    out_r.mkdir(parents=True, exist_ok=True)

    records = discover(src_r, condition_filter=condition_filter, electrode_map=cfg["source"]["electrode_map"])
    write_inventory_csv(records, rep_r / "inventory.csv")

    eligible = [r for r in records if r.status == "ELIGIBLE"]
    manifest_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    loaded_recs_for_cmap = []
    failed_count = 0

    for rec in records:
        if rec.status != "ELIGIBLE":
            coverage_rows.append(
                {
                    "recording_id": rec.recording_id,
                    "subject": rec.subject,
                    "session": rec.session,
                    "task": rec.task,
                    "condition": rec.condition,
                    "disposition": rec.status,
                    "n_trials": "",
                    "n_valid": "",
                    "n_invalid": "",
                    "n_review": "",
                    "elapsed_s": "",
                    "detail": rec.reason,
                }
            )
            continue

        try:
            res = process_single_recording(
                rec.path,
                cfg,
                out_r,
                trial_root=trial_root,
                overwrite=overwrite,
            )
            manifest_rows.append(res)
            coverage_rows.append(
                {
                    "recording_id": res["recording_id"],
                    "subject": rec.subject,
                    "session": rec.session,
                    "task": rec.task,
                    "condition": rec.condition,
                    "disposition": "PROCESSED_OK",
                    "n_trials": res["n_trials"],
                    "n_valid": res["n_valid"],
                    "n_invalid": res["n_invalid"],
                    "n_review": res["n_review"],
                    "elapsed_s": f"{res['elapsed_s']:.3f}",
                    "detail": "Synthetic fixture" if res["metadata"].get("synthetic_fixture") else "Real recording",
                }
            )
        except Exception as exc:
            failed_count += 1
            manifest_rows.append(
                {
                    "recording_id": rec.recording_id,
                    "source_path": rec.path,
                    "output_dir": "",
                    "source_sha256": rec.sha256 or "",
                    "epochs_sha256": "",
                    "trials_sha256": "",
                    "config_hash": config_hash(cfg),
                    "n_trials": "",
                    "n_valid": "",
                    "n_invalid": "",
                    "n_review": "",
                    "recording_flagged_for_review": "",
                    "status": "FAILED",
                    "failure_detail": str(exc),
                }
            )
            coverage_rows.append(
                {
                    "recording_id": rec.recording_id,
                    "subject": rec.subject,
                    "session": rec.session,
                    "task": rec.task,
                    "condition": rec.condition,
                    "disposition": "FAILED",
                    "n_trials": "",
                    "n_valid": "",
                    "n_invalid": "",
                    "n_review": "",
                    "elapsed_s": "",
                    "detail": str(exc),
                }
            )

    manifest_p = write_manifest(out_r, manifest_rows, source_root=src_r)
    cov_p = rep_r / "coverage.csv"
    atomic_write_bytes(cov_p, pd.DataFrame(coverage_rows).to_csv(index=False).encode("utf-8"))

    # Independent verification
    ver_df = verify_run_independent(out_r, out_csv=rep_r / "verification.csv") if manifest_rows else pd.DataFrame()
    n_ver_fail = int((ver_df["status"] == "FAIL").sum()) if not ver_df.empty else 0

    return {
        "run_dir": str(out_r),
        "manifest_csv": str(manifest_p),
        "coverage_csv": str(cov_p),
        "inventory_csv": str(rep_r / "inventory.csv"),
        "verification_csv": str(rep_r / "verification.csv"),
        "n_discovered": len(records),
        "n_eligible": len(eligible),
        "n_failed": failed_count,
        "n_verification_failures": n_ver_fail,
    }
