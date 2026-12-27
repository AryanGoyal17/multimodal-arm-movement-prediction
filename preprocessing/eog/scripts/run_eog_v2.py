"""Single-command reproducible runner for EOG_PREPROCESSING_V2.0.

Preserves V1.0 configs, outputs, and reports untouched.
Processes all available ME and MI recordings, fits participant-specific frozen
thresholds from Sessions 1 & 2 only, applies causal sosfilt + trailing RMS +
continuous 250 Hz export (number_of_samples, 2), evaluates 3-tier QC labels
without deleting any trial, reconciles V1.0's 142 REVIEW trials, and generates
essential 300 DPI diagnostic figures.
"""

from __future__ import annotations

import hashlib
import json
import os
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
import yaml
from scipy import signal as sp_signal

from exo_eog.events import map_intervals
from exo_eog.export import atomic_write_bytes, atomic_write_json
from exo_eog.io_eog import discover, resolve_markers
from exo_eog.signal import design_sos, valid_runs_from_mask
from exo_eog.v2_events import (
    detect_blinks_causal_v2,
    detect_horizontal_saccades_causal_v2,
    evaluate_trial_qc_v2,
    fit_subject_thresholds_v2,
)
from exo_eog.v2_signal import (
    causal_filter_runs,
    causal_ringing_mask,
    derive_bipolar_v2,
    detect_causal_rms_bursts,
    downsample_to_250hz_v2,
    estimate_causal_guard_length,
    inspect_raw_artifacts_v2,
    load_recording_v2,
)

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parents[1]
REAL_DATA_ROOT = PROJECT_ROOT / "real_data"
CFG_PATH = BASE_DIR / "configs" / "eog_v2.yaml"
OUT_ROOT = BASE_DIR / "outputs" / "eog_v2"
REP_ROOT = BASE_DIR / "reports" / "eog_v2"
FIG_ROOT = REP_ROOT / "figures"
V1_TRIAL_CSV = BASE_DIR / "reports" / "final_eog_v1" / "final_trial_quality.csv"
DPI = 300


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _discover_me_mi(real_root: Path) -> tuple[list[Any], dict[str, Any]]:
    """Discover all real ME and MI recordings without substituting synthetic data."""
    me_dir = real_root / "ME"
    mi_dir = real_root / "MI"
    records: list[Any] = []
    status: dict[str, Any] = {
        "me_dir_exists": me_dir.is_dir(),
        "mi_dir_exists": mi_dir.is_dir(),
        "me_count": 0,
        "mi_count": 0,
        "missing_paths": [],
    }
    if me_dir.is_dir():
        me_recs = [r for r in discover(me_dir, condition_filter="realMove") if r.status == "ELIGIBLE"]
        status["me_count"] = len(me_recs)
        records.extend(me_recs)
    else:
        status["missing_paths"].append(str(me_dir))

    if mi_dir.is_dir():
        mi_recs = [r for r in discover(mi_dir, condition_filter="motorImagery") if r.status == "ELIGIBLE"]
        status["mi_count"] = len(mi_recs)
        records.extend(mi_recs)
    else:
        status["missing_paths"].append(str(mi_dir))

    return records, status


def _generate_essential_figures(
    *,
    sub12_bundle: dict[str, Any] | None,
    sub23_bundle: dict[str, Any] | None,
    v1_df: pd.DataFrame | None,
    v2_df: pd.DataFrame,
) -> None:
    """Generate essential 300 DPI diagnostic figures in reports/eog_v2/figures/."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    # 1. Causal Butterworth frequency response (single-pass sosfilt)
    if sub23_bundle is not None:
        fs = sub23_bundle["native_hz"]
        sos = sub23_bundle["sos"]
        freqs = np.logspace(-2, np.log10(125.0), 800)
        _, h = sp_signal.sosfreqz(sos, worN=freqs, fs=fs)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        ax.semilogx(freqs, mag_db, lw=1.8, color="#1f77b4", label="Causal single-pass 4th-order SOS (0.1–30 Hz)")
        ax.axvline(0.1, color="#d62728", ls="--", lw=1.1, label="Cutoffs: 0.1 Hz, 30 Hz")
        ax.axvline(30.0, color="#d62728", ls="--", lw=1.1)
        ax.axhline(-3.01, color="#7f7f7f", ls=":", lw=1.0, label="-3 dB")
        ax.set_ylim(-80, 5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_title("V2.0 Causal Butterworth Bandpass Frequency Response (sosfilt)")
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG_ROOT / "01_causal_filter_response.png", dpi=DPI)
        plt.close(fig)

        # 2. Before vs After Causal Filter & PSD
        raw_bp = sub23_bundle["raw_bp"]
        filt_bp = sub23_bundle["filt_bp"]
        n_win = int(min(raw_bp.shape[0], 15.0 * fs))
        t = np.arange(n_win) / fs
        fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True)
        axes[0].plot(t, raw_bp[:n_win, 1] - np.nanmedian(raw_bp[:n_win, 1]), lw=0.8, color="#7f7f7f", label="Unfiltered VEOG (centered for view)")
        axes[0].plot(t, filt_bp[:n_win, 1], lw=1.0, color="#1f77b4", label="Causal sosfilt VEOG (0.1–30 Hz)")
        axes[0].set_ylabel("VEOG (µV)")
        axes[0].set_title("Causal Bandpass Filtering (Before vs After) — sub23_ses1_multigrasp")
        axes[0].legend(loc="upper right")

        f_r, p_r = sp_signal.welch(np.nan_to_num(raw_bp[:, 1]), fs=fs, nperseg=int(4 * fs))
        f_f, p_f = sp_signal.welch(np.nan_to_num(filt_bp[:, 1]), fs=fs, nperseg=int(4 * fs))
        m = (f_r >= 0.05) & (f_r <= 60.0)
        axes[1].semilogy(f_r[m], p_r[m], lw=1.2, color="#7f7f7f", label="Raw VEOG PSD")
        axes[1].semilogy(f_f[m], p_f[m], lw=1.2, color="#1f77b4", label="Causal Filtered VEOG PSD")
        axes[1].set_xlabel("Frequency (Hz)")
        axes[1].set_ylabel("PSD (µV²/Hz)")
        axes[1].legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(FIG_ROOT / "02_causal_waveform_and_psd.png", dpi=DPI)
        plt.close(fig)

        # 3. Blink & Horizontal Saccade overlays at 250 Hz
        rs_250 = sub23_bundle["rs_250"]
        bm_250 = sub23_bundle["blink_250"]
        sm_250 = sub23_bundle["saccade_250"]
        n_v = min(rs_250.shape[0], int(30.0 * 250.0))
        t250 = np.arange(n_v) / 250.0
        fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.4), sharex=True)
        axes[0].plot(t250, rs_250[:n_v, 1], lw=0.9, color="#1f77b4", label="VEOG (250 Hz)")
        axes[0].fill_between(t250, axes[0].get_ylim()[0], axes[0].get_ylim()[1], where=bm_250[:n_v], color="#ff7f0e", alpha=0.25, label="Causal Blink Mask")
        axes[0].set_ylabel("VEOG (µV)")
        axes[0].set_title("V2.0 Causal Blink & Horizontal Saccade Detection Overlays (250 Hz)")
        axes[0].legend(loc="upper right")

        axes[1].plot(t250, rs_250[:n_v, 0], lw=0.9, color="#2ca02c", label="HEOG (250 Hz)")
        axes[1].fill_between(t250, axes[1].get_ylim()[0], axes[1].get_ylim()[1], where=sm_250[:n_v], color="#9467bd", alpha=0.25, label="Causal Saccade Mask")
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("HEOG (µV)")
        axes[1].legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(FIG_ROOT / "03_blink_and_saccade_overlays.png", dpi=DPI)
        plt.close(fig)

    # 4. Subject 12 raw hEOG_L disturbance overlay
    if sub12_bundle is not None:
        raw4 = sub12_bundle["raw_4ch"]
        fs = sub12_bundle["native_hz"]
        plat = sub12_bundle["plateau_4ch"][:, 0]
        runs = valid_runs_from_mask(plat, 1)
        if runs:
            s0, e0 = runs[0]
            pad = int(2.0 * fs)
            ws = max(0, s0 - pad)
            we = min(raw4.shape[0], e0 + pad)
            t = np.arange(ws, we) / fs
            fig, ax = plt.subplots(figsize=(9.5, 4.0))
            ax.plot(t, raw4[ws:we, 0], lw=0.9, color="#1f77b4", label="Raw hEOG_L (µV)")
            ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1], where=plat[ws:we], color="#d62728", alpha=0.25, label="Detected Ceiling Plateau")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude (µV)")
            ax.set_title("Subject 12 Raw hEOG_L Electrode Disturbance (Pre-Filter Inspection)")
            ax.legend(loc="upper right")
            fig.tight_layout()
            fig.savefig(FIG_ROOT / "04_sub12_raw_artifact_overlay.png", dpi=DPI)
            plt.close(fig)

    # 5. V1.0 vs V2.0 QC tier comparison
    if v1_df is not None:
        tiers = ["PASS", "REVIEW", "FAIL"]
        c1 = [int((v1_df["qc_tier"] == t).sum()) for t in tiers]
        c2 = [int((v2_df["quality_label"] == t).sum()) for t in tiers]
        x = np.arange(len(tiers))
        w = 0.35
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        ax.bar(x - w / 2, c1, w, label="V1.0 (Zero-phase, 4s epochs)", color="#7f7f7f")
        ax.bar(x + w / 2, c2, w, label="V2.0 (Causal, Continuous 250 Hz)", color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels(tiers)
        ax.set_ylabel("Trial Count")
        ax.set_title("Trial Quality Label Distribution: V1.0 vs V2.0")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_ROOT / "05_v1_vs_v2_qc_comparison.png", dpi=DPI)
        plt.close(fig)


def main() -> None:
    t0_all = time.perf_counter()
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    cfg_hash = _sha256_text(json.dumps(cfg, sort_keys=True, separators=(",", ":")))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    REP_ROOT.mkdir(parents=True, exist_ok=True)
    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    records, disc_status = _discover_me_mi(REAL_DATA_ROOT)
    print(f"EOG_PREPROCESSING_V2.0 | config_hash={cfg_hash[:16]}... | ME={disc_status['me_count']} | MI={disc_status['mi_count']}")

    flt = cfg["filter"]
    cal = cfg["calibration"]
    blk = cfg["blink"]
    sac = cfg["saccade"]
    aqc = cfg["artifact_qc"]
    rs_cfg = cfg["resample"]
    target_hz = float(rs_cfg["target_hz"])

    # Phase A: Load, pre-filter artifact inspection, bipolar derivation, causal bandpass filtering
    loaded_items: list[dict[str, Any]] = []
    artifact_summary_rows: list[dict[str, Any]] = []

    for sr in records:
        rec, loader_info = load_recording_v2(
            sr.path, project_root=PROJECT_ROOT, expected_channels=cfg["source"]["expected_channels"]
        )
        ev = resolve_markers(rec)
        art = inspect_raw_artifacts_v2(
            rec.data_uv, rec.native_hz, loader_info["channels"],
            flat_s=aqc["flat_s"], outlier_k=aqc["outlier_k"],
            plateau_min_duration_s=aqc["plateau_min_duration_s"],
            plateau_min_abs_uv=aqc["plateau_min_abs_uv"],
            plateau_max_deriv_uv_s=aqc["plateau_max_deriv_uv_s"],
            plateau_max_window_std_uv=aqc["plateau_max_window_std_uv"],
            jump_uv=aqc["jump_uv"],
            deriv_spike_k=aqc["deriv_spike_k"],
            deriv_spike_min_uv_s=aqc["deriv_spike_min_uv_s"],
            deriv_spike_dilation_s=aqc["deriv_spike_dilation_s"],
        )
        for iv in art["intervals"]:
            artifact_summary_rows.append({
                "recording_id": rec.recording_id,
                "subject": rec.subject,
                "session": rec.session,
                "channel": iv["channel"],
                "start_sample": iv["start_sample"],
                "end_sample_excl": iv["end_sample_excl"],
                "start_s": round(float(iv["start_s"]), 4),
                "end_s_excl": round(float(iv["end_s_excl"]), 4),
                "duration_s": round(float(iv["duration_s"]), 4),
                "reason": iv["reason"],
                "severity": iv["severity"],
            })

        bp_raw, inv_bp = derive_bipolar_v2(rec.data_uv, art["hard_invalid_4ch"])
        sos = design_sos(rec.native_hz, order=flt["order"], low_hz=flt["low_hz"], high_hz=flt["high_hz"], target_hz=target_hz)
        ginfo = estimate_causal_guard_length(sos, rec.native_hz)
        filt_bp, startup_bp, flt_info = causal_filter_runs(
            bp_raw, rec.native_hz, sos, invalid_mask=inv_bp,
            guard_samples=ginfo["guard_samples"], zi_init_mode=flt["zi_init_mode"],
        )

        # Clean calibration mask per bipolar channel: valid, settled, and no raw technical artifact
        tech_h = art["technical_artifact_4ch"][:, 0] | art["technical_artifact_4ch"][:, 1]
        tech_v = art["technical_artifact_4ch"][:, 2] | art["technical_artifact_4ch"][:, 3]
        clean_bp = np.column_stack([
            ~inv_bp[:, 0] & ~startup_bp[:, 0] & ~tech_h,
            ~inv_bp[:, 1] & ~startup_bp[:, 1] & ~tech_v,
        ])

        loaded_items.append({
            "rec": rec,
            "loader_info": loader_info,
            "ev": ev,
            "art": art,
            "bp_raw": bp_raw,
            "inv_bp": inv_bp,
            "sos": sos,
            "ginfo": ginfo,
            "filt_bp": filt_bp,
            "startup_bp": startup_bp,
            "clean_bp": clean_bp,
            # For threshold fitting
            "subject": rec.subject,
            "session": rec.session,
            "fs": rec.native_hz,
            "filtered_bp_uv": filt_bp,
            "clean_mask_bp": clean_bp,
        })

    # Phase B: Fit person-specific frozen thresholds from Sessions 1 & 2 ONLY
    subj_thresholds = fit_subject_thresholds_v2(
        loaded_items,
        blink_k=cal["blink_k"],
        saccade_k=cal["saccade_k"],
        rms_k=cal["rms_k"],
        rms_window_s=aqc["moving_rms_window_s"],
    )
    thresh_rows = list(subj_thresholds.values())
    pd.DataFrame(thresh_rows).to_csv(REP_ROOT / "subject_thresholds.csv", index=False)

    # Phase C: Apply causal detectors, causal moving RMS, shared/fallback 250 Hz downsampling,
    # continuous export, and non-destructive trial QC
    rec_summary_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    sub12_bundle = None
    sub23_bundle = None

    for item in loaded_items:
        t_rec = time.perf_counter()
        rec = item["rec"]
        ev = item["ev"]
        art = item["art"]
        inv_bp = item["inv_bp"]
        filt_bp = item["filt_bp"]
        startup_bp = item["startup_bp"]
        ginfo = item["ginfo"]
        th = subj_thresholds[rec.subject]

        inv_any = np.any(inv_bp, axis=1)
        bm_nat, blink_cands, _ = detect_blinks_causal_v2(
            filt_bp[:, 1], rec.native_hz,
            threshold_uv=th["veog_blink_thresh_uv"],
            baseline_uv=th["veog_median_uv"] if np.isfinite(th["veog_median_uv"]) else 0.0,
            invalid_mask=inv_any,
            min_width_s=blk["min_width_s"],
            max_width_s=blk["max_width_s"],
            min_distance_s=blk["min_distance_s"],
            margin_s=blk["margin_s"],
        )
        sm_nat, sdir_nat, sacc_cands, _ = detect_horizontal_saccades_causal_v2(
            filt_bp[:, 0], rec.native_hz,
            amp_thresh_uv=th["heog_saccade_amp_thresh_uv"],
            deriv_thresh_uv_s=th["heog_saccade_deriv_thresh_uv_s"],
            invalid_mask=inv_any,
            min_duration_s=sac["min_duration_s"],
            max_duration_s=sac["max_duration_s"],
            min_distance_s=sac["min_distance_s"],
            margin_s=sac["margin_s"],
        )

        # Causal trailing moving RMS burst detection
        rms_h, _, _ = detect_causal_rms_bursts(
            filt_bp[:, 0], rec.native_hz,
            window_s=aqc["moving_rms_window_s"], k=aqc["moving_rms_mad_k"],
            threshold_rms_uv=th["heog_rms_thresh_uv"] if np.isfinite(th["heog_rms_thresh_uv"]) else None,
        )
        rms_v, _, _ = detect_causal_rms_bursts(
            filt_bp[:, 1], rec.native_hz,
            window_s=aqc["moving_rms_window_s"], k=aqc["moving_rms_mad_k"],
            threshold_rms_uv=th["veog_rms_thresh_uv"] if np.isfinite(th["veog_rms_thresh_uv"]) else None,
        )
        rms_nat = rms_h | rms_v

        # Causal forward-only filter ringing around raw electrode pops/jumps
        pop_any = np.any(art["deriv_spike_4ch"] | art["jump_4ch"], axis=1)
        ring_nat = causal_ringing_mask(pop_any, rec.native_hz, ginfo["impulse_ringing_s"], valid_mask=~inv_any)

        # Downsample continuous recording to 250 Hz
        rs_uv, inv_250, rs_info = downsample_to_250hz_v2(
            filt_bp, rec.native_hz, target_hz=target_hz,
            invalid_mask=inv_bp, kaiser_beta=rs_cfg["kaiser_beta"], project_root=PROJECT_ROOT,
        )
        n250 = rs_uv.shape[0]
        assert rs_uv.shape == (n250, 2), f"Unexpected shape {rs_uv.shape}"

        def _map_nat(mask_nat: np.ndarray) -> np.ndarray:
            ivs = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(mask_nat, 1)]
            m250, _ = map_intervals(ivs, n250, target_hz)
            return m250

        startup_250 = _map_nat(np.any(startup_bp, axis=1))
        flat_250 = _map_nat(np.any(art["raw_quality"]["hard_invalid_mask"], axis=1))
        plat_250 = _map_nat(np.any(art["plateau_4ch"], axis=1))
        dspike_250 = _map_nat(np.any(art["deriv_spike_4ch"], axis=1))
        jump_250 = _map_nat(np.any(art["jump_4ch"], axis=1))
        ring_250 = _map_nat(ring_nat)
        rms_250 = _map_nat(rms_nat)
        blink_250 = _map_nat(bm_nat)
        sacc_250 = _map_nat(sm_nat)

        # Non-destructive trial QC over [0, 4.0) s marker-defined windows
        t_rows = evaluate_trial_qc_v2(
            rs_uv, ev,
            recording_id=rec.recording_id,
            subject=rec.subject,
            session=rec.session,
            task=rec.task,
            condition=rec.condition,
            native_hz=rec.native_hz,
            target_hz=target_hz,
            invalid_250=inv_250,
            startup_250=startup_250,
            flatline_250=flat_250,
            plateau_250=plat_250,
            deriv_spike_250=dspike_250,
            jump_250=jump_250,
            ringing_250=ring_250,
            rms_burst_250=rms_250,
            blink_250=blink_250,
            saccade_250=sacc_250,
            raw_bp_nat=item["bp_raw"],
            window_s=tuple(cfg["qc_evaluation"]["window_s"]),
        )
        trial_rows.extend(t_rows)

        # Save continuous 250 Hz recording + masks + events
        rec_out = OUT_ROOT / rec.recording_id
        rec_out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            rec_out / "continuous_250hz.npz",
            eog_250hz_uv=rs_uv.astype(np.float64),
            channels=np.array(["HEOG", "VEOG"]),
            invalid_mask=inv_250,
            startup_mask=startup_250,
            blink_mask=blink_250,
            saccade_mask=sacc_250,
            plateau_mask=plat_250,
            deriv_spike_mask=dspike_250,
            jump_mask=jump_250,
            ringing_mask=ring_250,
            rms_burst_mask=rms_250,
            event_pos_250hz=np.array([r["pos_250hz"] for r in t_rows], dtype=np.int64),
            event_pos_native=np.array([r["original_event_pos"] for r in t_rows], dtype=np.int64),
        )
        ev.to_csv(rec_out / "events.csv", index=False)
        atomic_write_json(rec_out / "metadata.json", {
            "pipeline_version": cfg["pipeline_version"],
            "recording_id": rec.recording_id,
            "subject": rec.subject,
            "session": rec.session,
            "task": rec.task,
            "condition": rec.condition,
            "native_hz": float(rec.native_hz),
            "target_hz": float(target_hz),
            "continuous_shape": list(rs_uv.shape),
            "duration_s": float(n250 / target_hz),
            "loader_info": item["loader_info"],
            "resample_info": {k: v for k, v in rs_info.items() if k != "blocks"},
            "causal_guard": ginfo,
            "threshold_status": th["status"],
        })

        tc = Counter(r["quality_label"] for r in t_rows)
        miss_pct = float(100.0 * np.mean(inv_250))
        rec_summary_rows.append({
            "recording_id": rec.recording_id,
            "subject": rec.subject,
            "session": rec.session,
            "task": rec.task,
            "condition": rec.condition,
            "native_hz": float(rec.native_hz),
            "target_hz": float(target_hz),
            "native_samples": int(rec.data_uv.shape[0]),
            "continuous_250hz_shape": str(list(rs_uv.shape)),
            "duration_s": round(float(n250 / target_hz), 3),
            "missing_pct": round(miss_pct, 4),
            "blink_candidates": len(blink_cands),
            "saccade_candidates": len(sacc_cands),
            "technical_artifact_intervals": sum(1 for iv in art["intervals"] if iv["severity"] in {"hard", "review"}),
            "total_trials": len(t_rows),
            "PASS": tc.get("PASS", 0),
            "REVIEW": tc.get("REVIEW", 0),
            "FAIL": tc.get("FAIL", 0),
            "loader_status": item["loader_info"]["shared_loader_status"],
            "resampler_status": rs_info["shared_resampler_status"],
            "elapsed_s": round(time.perf_counter() - t_rec, 3),
        })

        if rec.subject == "sub12" and sub12_bundle is None:
            sub12_bundle = {"raw_4ch": rec.data_uv, "native_hz": rec.native_hz, "plateau_4ch": art["plateau_4ch"]}
        if rec.subject == "sub23" and rec.task == "multigrasp" and sub23_bundle is None:
            sub23_bundle = {
                "native_hz": rec.native_hz, "sos": item["sos"], "raw_bp": item["bp_raw"],
                "filt_bp": filt_bp, "rs_250": rs_uv, "blink_250": blink_250, "saccade_250": sacc_250,
            }

    rec_df = pd.DataFrame(rec_summary_rows)
    trial_df = pd.DataFrame(trial_rows)
    art_df = pd.DataFrame(artifact_summary_rows)

    rec_df.to_csv(REP_ROOT / "recording_summary.csv", index=False)
    trial_df.to_csv(REP_ROOT / "trial_quality.csv", index=False)
    art_df.to_csv(REP_ROOT / "artifact_summary.csv", index=False)

    v1_df = pd.read_csv(V1_TRIAL_CSV) if V1_TRIAL_CSV.is_file() else None
    _generate_essential_figures(
        sub12_bundle=sub12_bundle, sub23_bundle=sub23_bundle, v1_df=v1_df, v2_df=trial_df
    )

    atomic_write_json(REP_ROOT / "run_manifest.json", {
        "pipeline_version": cfg["pipeline_version"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": cfg_hash,
        "discovery": disc_status,
        "elapsed_total_s": round(time.perf_counter() - t0_all, 3),
    })
    print(f"V2.0 complete in {time.perf_counter() - t0_all:.2f}s | trials={len(trial_df)} | outputs={OUT_ROOT}")


if __name__ == "__main__":
    main()
