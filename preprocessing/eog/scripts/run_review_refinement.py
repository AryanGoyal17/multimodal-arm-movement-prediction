"""Review-trial deep analysis, adaptive threshold comparison, and refined QC evaluation.

Saves ALL outputs separately under reports/review_refinement/ and reports/figures/review_refinement/.
Uses portable relative paths derived from __file__. Preserves raw data & all prior experiments untouched.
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

from exo_eog.events import cut_epochs, detect_blinks, map_intervals
from exo_eog.io_eog import file_sha256, load_recording, resolve_markers
from exo_eog.optimisation import compute_baseline_variant
from exo_eog.qc_refinement import (
    classify_refined_qc,
    detect_ceiling_plateaus,
    detect_moving_rms_mad,
    epoch_morphology,
)
from exo_eog.quality import mark_trials, raw_quality
from exo_eog.signal import derive_bipolar, design_sos, estimate_guard_length, filter_runs, resample_runs, valid_runs_from_mask
from exo_eog.validation import detect_derivative_spikes, detect_mad_amplitude_artifacts, detect_moving_variance_artifacts

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parents[1]
REAL_ROOT = PROJECT_ROOT / "real_data" / "ME"
PREV_QC_CSV = BASE_DIR / "reports" / "final_validation" / "final_trial_quality.csv"
OUT_REP = BASE_DIR / "reports" / "review_refinement"
OUT_FIG = BASE_DIR / "reports" / "figures" / "review_refinement"
DPI = 300

RECORDINGS = [
    "sub23_ses1_reaching_realMove",
    "sub23_ses1_multigrasp_realMove",
    "sub23_ses1_twist_realMove",
    "sub12_ses1_multigrasp_realMove",
]


def main() -> None:
    OUT_REP.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.3})

    prev_qc = pd.read_csv(PREV_QC_CSV, dtype={"trial_uid": str}).set_index("trial_uid")

    # Preload & compute per-recording arrays ONCE for apples-to-apples adaptive comparisons
    per_rec: dict[str, dict[str, Any]] = {}
    all_ep_h_flat = []
    all_ep_v_flat = []
    t_total_start = time.perf_counter()

    for nm in RECORDINGS:
        t0 = time.perf_counter()
        d = REAL_ROOT / nm
        info = json.loads((d / "info.json").read_text())
        assert file_sha256(d / "signal.npy") == info["files_sha256"]["signal.npy"], f"SHA-256 mismatch on {nm}"

        rec = load_recording(d)
        ev = resolve_markers(rec)
        raw_qc = raw_quality(rec.data_uv, rec.native_hz, ["EOG1", "EOG2", "EOG3", "EOG4"], flat_s=1.0, outlier_k=8.0)
        bp_raw, inv_bp = derive_bipolar(rec.data_uv, raw_qc["hard_invalid_mask"])
        sos = design_sos(rec.native_hz, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
        ginfo = estimate_guard_length(sos, rec.native_hz, padtype="odd")
        ring_s = float(ginfo["impulse_radius_s"])
        filt_bp, guard_nat, _ = filter_runs(bp_raw, rec.native_hz, sos, invalid_mask=inv_bp, padtype="odd", guard_samples=ginfo["guard_samples"])
        bm_nat, cands, binfo = detect_blinks(filt_bp[:, 1], rec.native_hz, invalid_mask=np.any(inv_bp, axis=1), k=4.0, min_width_s=0.06, max_width_s=0.60, min_distance_s=0.20, margin_s=0.05)
        rs_uv, inv_250, _ = resample_runs(filt_bp, rec.native_hz, 250.0, invalid_mask=inv_bp, kaiser_beta=5.0)
        bm_250, _ = map_intervals([(c["mask_start_s"], c["mask_end_s_excl"]) for c in cands], rs_uv.shape[0], 250.0)
        guard_250, _ = map_intervals([(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(guard_nat, 1)], rs_uv.shape[0], 250.0)

        ev_bp = compute_baseline_variant(filt_bp, ev, rec.native_hz, method="none", window_s=0.0, invalid_mask=inv_bp, guard_mask=guard_nat, blink_mask=bm_nat, detector_valid_mask=binfo["detector_valid_mask"])
        ep_bp, ebm_bp, ev_ep = cut_epochs(rs_uv, bm_250, ev_bp, target_hz=250.0, tmin_s=0.0, tmax_s=4.0, guard_mask_250=guard_250)
        trials_bp, _ = mark_trials(ev_ep, ep_bp, ebm_bp, invalid_mask_250=inv_250, fs_out=250.0)

        # Native 2500 Hz raw unipolar artifact detectors
        n250 = rs_uv.shape[0]
        deriv_250 = np.zeros(n250, dtype=bool)
        ring_250 = np.zeros(n250, dtype=bool)
        plat_250 = np.zeros(n250, dtype=bool)
        rms_burst_250 = np.zeros(n250, dtype=bool)
        logvar_250 = np.zeros(n250, dtype=bool)
        ch_mad_250 = np.zeros(n250, dtype=bool)
        max_raw_deriv_nat = np.zeros(rec.data_uv.shape[0] - 1, dtype=np.float64)

        for c_i in range(4):
            xf = rec.data_uv[:, c_i]
            # Max instantaneous raw derivative across channels (for continuity checks)
            dv = np.abs(np.diff(xf)) * rec.native_hz
            np.maximum(max_raw_deriv_nat, dv, out=max_raw_deriv_nat)

            dm, _ = detect_derivative_spikes(xf, rec.native_hz, k=10.0, min_abs_uv_per_s=50000.0, dilation_s=0.05)
            d_runs = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(dm, 1)]
            dm2, _ = map_intervals(d_runs, n250, 250.0)
            deriv_250 |= dm2
            if d_runs:
                rm2, _ = map_intervals([(max(0.0, s - ring_s), min(n250 / 250.0, e + ring_s)) for s, e in d_runs], n250, 250.0)
                ring_250 |= rm2

            pm, _ = detect_ceiling_plateaus(xf, rec.native_hz, min_duration_s=0.25, min_abs_uv=2000.0)
            p_runs = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(pm, 1)]
            pm2, _ = map_intervals(p_runs, n250, 250.0)
            plat_250 |= pm2

            x250 = xf[::10][:n250]
            mm, _ = detect_mad_amplitude_artifacts(x250, k=8.0)
            ch_mad_250 |= mm
            rmm, _ = detect_moving_rms_mad(x250, 250.0, window_s=1.0, k=8.0)
            rms_burst_250 |= rmm
            vm, _ = detect_moving_variance_artifacts(x250, 250.0, window_s=1.0, k=8.0)
            logvar_250 |= vm

        per_rec[nm] = {
            "rec": rec, "trials": trials_bp, "epochs": ep_bp, "ebm": ebm_bp, "rs_uv": rs_uv,
            "deriv_250": deriv_250, "ring_250": ring_250, "plat_250": plat_250,
            "rms_burst_250": rms_burst_250, "logvar_250": logvar_250, "ch_mad_250": ch_mad_250,
            "max_raw_deriv_nat": max_raw_deriv_nat, "elapsed_s": time.perf_counter() - t0,
        }
        fin_mask = np.all(np.isfinite(rs_uv), axis=1)
        all_ep_h_flat.append(rs_uv[fin_mask, 0])
        all_ep_v_flat.append(rs_uv[fin_mask, 1])

    # Global adaptive thresholds (MAD & IQR) across all 4 recordings
    gh = np.concatenate(all_ep_h_flat)
    gv = np.concatenate(all_ep_v_flat)
    glob_mad_h = 1.4826 * float(np.median(np.abs(gh - np.median(gh))))
    glob_mad_v = 1.4826 * float(np.median(np.abs(gv - np.median(gv))))
    glob_iqr_h = float(np.percentile(np.abs(gh), 75) + 3.0 * (np.percentile(np.abs(gh), 75) - np.percentile(np.abs(gh), 25)))
    glob_iqr_v = float(np.percentile(np.abs(gv), 75) + 3.0 * (np.percentile(np.abs(gv), 75) - np.percentile(np.abs(gv), 25)))

    # Subject-specific bipolar MAD (k=6)
    subj_thresh: dict[str, tuple[float, float]] = {}
    for subj in ("sub23", "sub12"):
        sh = np.concatenate([v["rs_uv"][np.all(np.isfinite(v["rs_uv"]), axis=1), 0] for k, v in per_rec.items() if k.startswith(subj)])
        sv = np.concatenate([v["rs_uv"][np.all(np.isfinite(v["rs_uv"]), axis=1), 1] for k, v in per_rec.items() if k.startswith(subj)])
        subj_thresh[subj] = (
            6.0 * 1.4826 * float(np.median(np.abs(sh - np.median(sh)))),
            6.0 * 1.4826 * float(np.median(np.abs(sv - np.median(sv)))),
        )

    # Evaluate every trial + Step 1 review categorisation + Step 2 adaptive comparison
    refined_rows = []
    review_cat_rows = []
    adapt_counts: Counter[str] = Counter()
    adapt_sub23: Counter[str] = Counter()
    adapt_sub12: Counter[str] = Counter()
    example_trials: dict[str, tuple[str, int, np.ndarray, str]] = {}

    for nm in RECORDINGS:
        pr = per_rec[nm]
        trials = pr["trials"]
        ep_bp = pr["epochs"]
        ebm_bp = pr["ebm"]
        n250 = pr["rs_uv"].shape[0]
        subj = "sub12" if nm.startswith("sub12") else "sub23"
        sh_th, sv_th = subj_thresh[subj]

        for i in range(len(trials)):
            row = trials.iloc[i]
            uid = str(row["trial_uid"])
            prev_tier = str(prev_qc.loc[uid, "qc_tier"])
            s = int(row["onset_250"])
            e = s + 1000
            ep_ok = str(row["epoch_status"]) == "OK" and 0 <= s and e <= n250
            tg = bool(row["touches_guard"])

            if ep_ok:
                ep = ep_bp[i]
                bm = ebm_bp[i]
                has_nf = not bool(np.all(np.isfinite(ep)))
                has_fl = (float(row.get("heog_flat_frac", 0.0)) > 0.0) or (float(row.get("veog_flat_frac", 0.0)) > 0.0)
                morph = epoch_morphology(ep, bm, fs=250.0)
                d_hit = bool(pr["deriv_250"][s:e].any())
                r_hit = bool(pr["ring_250"][s:e].any())
                p_hit = bool(pr["plat_250"][s:e].any())
                rms_hit = bool(pr["rms_burst_250"][s:e].any())
                lv_hit = bool(pr["logvar_250"][s:e].any())
                cmad_hit = bool(pr["ch_mad_250"][s:e].mean() > 0.01)
                s_nat, e_nat = s * 10, min(len(pr["max_raw_deriv_nat"]), e * 10)
                max_rd = float(np.max(pr["max_raw_deriv_nat"][s_nat:e_nat])) if e_nat > s_nat else 0.0

                mh = float(np.max(np.abs(ep[0])))
                mv = float(np.max(np.abs(ep[1])))
                # Adaptive detector tally across all 700 trials
                if max(mh, mv) > 500.0: adapt_counts["fixed_500uv"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["fixed_500uv"] += 1
                if mh > 8.0 * glob_mad_h or mv > 8.0 * glob_mad_v: adapt_counts["global_mad_k8"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["global_mad_k8"] += 1
                if mh > glob_iqr_h or mv > glob_iqr_v: adapt_counts["global_iqr_3x"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["global_iqr_3x"] += 1
                if mh > sh_th or mv > sv_th: adapt_counts["subject_adaptive_mad_k6"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["subject_adaptive_mad_k6"] += 1
                if cmad_hit: adapt_counts["channel_adaptive_mad_k8"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["channel_adaptive_mad_k8"] += 1
                if d_hit: adapt_counts["deriv_spike_50k"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["deriv_spike_50k"] += 1
                if rms_hit: adapt_counts["moving_rms_mad_k8"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["moving_rms_mad_k8"] += 1
                if lv_hit: adapt_counts["moving_logvar_mad_k8"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["moving_logvar_mad_k8"] += 1
                if p_hit: adapt_counts["ceiling_plateau"] += 1; (adapt_sub12 if subj=="sub12" else adapt_sub23)["ceiling_plateau"] += 1
            else:
                has_nf, has_fl, morph = True, False, None
                d_hit = r_hit = p_hit = rms_hit = lv_hit = cmad_hit = False
                max_rd = 0.0

            tier, reasons, promoted = classify_refined_qc(
                epoch_ok=ep_ok, touches_guard=tg, has_nonfinite=has_nf, has_flatline=has_fl,
                has_ceiling_plateau=p_hit, deriv_spike_hit=d_hit, ringing_hit=r_hit, rms_burst_hit=rms_hit,
                max_raw_deriv_uv_s=max_rd, morph=morph,
            )

            # Capture representative waveform plots
            if tier == "PASS" and not promoted and "PASS_clean" not in example_trials and ep_ok and morph["peak_abs_uv"] < 350:
                example_trials["PASS_clean"] = (nm, i, ep.copy(), f"{uid}\nPASS (clean, max={morph['peak_abs_uv']:.0f} µV)")
            if promoted and "PASS_promoted" not in example_trials and ep_ok:
                example_trials["PASS_promoted"] = (nm, i, ep.copy(), f"{uid}\nPASS (smooth blink, max={morph['peak_abs_uv']:.0f} µV)")
            if tier == "REVIEW" and "REVIEW" not in example_trials and ep_ok and not d_hit:
                example_trials["REVIEW"] = (nm, i, ep.copy(), f"{uid}\nREVIEW ({reasons[0]})")
            if tier == "FAIL" and "SEVERE_ELECTRODE_POP" in reasons and "FAIL_pop" not in example_trials and ep_ok:
                example_trials["FAIL_pop"] = (nm, i, ep.copy(), f"{uid}\nFAIL ({reasons[0]})")

            # Step 1: Categorise all 287 previous REVIEW trials (overlapping categories)
            if prev_tier == "REVIEW" and morph is not None:
                cats = {
                    "large_physiological_eye_movements": bool(morph["peak_abs_uv"] > 500 and not d_hit and not r_hit and not p_hit and max_rd < 30000 and morph["hf_power_ratio_20_30"] <= 0.05),
                    "normal_blinks": bool(morph["peak_in_blink_mask"] and morph["dominant_channel"] == "VEOG" and morph["peak_sign"] == 1 and 0.06 <= morph["peak_width_s"] <= 0.45 and not d_hit),
                    "possible_saccades": bool((morph["dominant_channel"] == "HEOG" and morph["ptp_heog_uv"] > 200 and max_rd < 50000) or (morph["dominant_channel"] == "VEOG" and morph["peak_sign"] == -1 and morph["peak_abs_uv"] > 200 and max_rd < 50000)),
                    "electrode_pops": bool(d_hit or r_hit),
                    "baseline_instability": bool(morph["max_slope_uv_s"] > 50.0),
                    "excessive_amplitude": bool(morph["peak_abs_uv"] > 500.0),
                    "high_frequency_noise": bool(morph["hf_power_ratio_20_30"] > 0.05),
                    "signal_discontinuities": bool(max_rd >= 50000.0 or p_hit),
                }
                cats["other_unidentified"] = not any(cats.values())
                review_cat_rows.append({
                    "trial_uid": uid,
                    "recording_id": nm,
                    "task_qualified_label": str(row["task_qualified_label"]),
                    "prev_reasons": str(prev_qc.loc[uid, "qc_reasons"]),
                    "refined_tier": tier,
                    "refined_reasons": ";".join(reasons),
                    "promoted_to_pass": promoted,
                    "max_raw_deriv_uv_s": round(max_rd, 1),
                    **{k: v for k, v in cats.items()},
                    **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in morph.items()},
                })

            refined_rows.append({
                "trial_uid": uid,
                "recording_id": nm,
                "subject": subj,
                "session": str(row["session"]),
                "task": str(row["task"]),
                "original_trial_id": str(row["original_trial_id"]),
                "task_qualified_label": str(row["task_qualified_label"]),
                "exec_start_s": round(float(row["exec_start_s"]), 6),
                "onset_250": s,
                "end_exclusive_250": e,
                "prev_qc_tier": prev_tier,
                "refined_qc_tier": tier,
                "promoted_physiological_pass": promoted,
                "refined_qc_reasons": ";".join(reasons),
                "protocol_note": "CUE_MARKER_ESTIMATED_FROM_PROTOCOL;OFFLINE_ZERO_PHASE_FILTER",
                "peak_abs_uv": round(morph["peak_abs_uv"], 2) if morph else "",
                "dominant_channel": morph["dominant_channel"] if morph else "",
                "peak_width_s": round(morph["peak_width_s"], 4) if morph else "",
                "peak_prom_uv": round(morph["peak_prom_uv"], 2) if morph else "",
                "hf_power_ratio_20_30": round(morph["hf_power_ratio_20_30"], 5) if morph else "",
                "max_slope_uv_s": round(morph["max_slope_uv_s"], 2) if morph else "",
                "max_raw_deriv_uv_s": round(max_rd, 1),
                "deriv_spike_hit": d_hit,
                "ringing_hit": r_hit,
                "ceiling_plateau_hit": p_hit,
                "moving_rms_burst_hit": rms_hit,
                "blink_occupancy": round(morph["blink_occ"], 4) if morph else 0.0,
            })

    elapsed_total = time.perf_counter() - t_total_start

    # Save CSVs
    rf_df = pd.DataFrame(refined_rows)
    rf_df.to_csv(OUT_REP / "refined_trial_quality.csv", index=False)

    rc_df = pd.DataFrame(review_cat_rows)
    cat_cols = [
        "large_physiological_eye_movements", "normal_blinks", "possible_saccades",
        "electrode_pops", "baseline_instability", "excessive_amplitude",
        "high_frequency_noise", "signal_discontinuities", "other_unidentified",
    ]
    breakdown_rows = []
    for c in cat_cols:
        cnt_all = int(rc_df[c].sum())
        cnt_sub23 = int(rc_df[rc_df["recording_id"].str.startswith("sub23")][c].sum())
        cnt_sub12 = int(rc_df[rc_df["recording_id"].str.startswith("sub12")][c].sum())
        breakdown_rows.append({
            "category": c,
            "count_of_287_review": cnt_all,
            "pct_of_287_review": round(100.0 * cnt_all / len(rc_df), 2),
            "sub23_count": cnt_sub23,
            "sub12_count": cnt_sub12,
        })
    bd_df = pd.DataFrame(breakdown_rows)
    bd_df.to_csv(OUT_REP / "review_reason_breakdown.csv", index=False)
    rc_df.to_csv(OUT_REP / "review_trials_detailed.csv", index=False)

    # Adaptive threshold comparison table
    adapt_specs = [
        ("fixed_500uv", "Fixed 500 uV", "Global fixed", 500.0),
        ("global_mad_k8", "Global MAD k=8", "Global robust", round(8.0 * max(glob_mad_h, glob_mad_v), 1)),
        ("global_iqr_3x", "Global IQR 3x fence", "Global robust", round(max(glob_iqr_h, glob_iqr_v), 1)),
        ("subject_adaptive_mad_k6", "Subject MAD k=6", "Per-subject robust", round(subj_thresh["sub23"][1], 1)),
        ("channel_adaptive_mad_k8", "Channel MAD k=8 (prev.)", "Per-channel unipolar", None),
        ("deriv_spike_50k", "1st-Deriv Spike (2500 Hz)", "Per-channel discontinuity", 50000.0),
        ("moving_rms_mad_k8", "Moving 1s RMS MAD k=8", "Per-channel linear RMS", None),
        ("moving_logvar_mad_k8", "Moving 1s log10(var) k=8", "Per-channel log var", None),
        ("ceiling_plateau", "Ceiling Plateau >=0.25s", "Per-channel saturation", 2000.0),
    ]
    ad_rows = []
    for key, label, scope, thr in adapt_specs:
        ad_rows.append({
            "detector": key,
            "label": label,
            "scope": scope,
            "example_threshold": thr if thr is not None else "per-channel",
            "trials_flagged_total": int(adapt_counts[key]),
            "pct_of_700": round(100.0 * adapt_counts[key] / 700.0, 2),
            "sub23_flagged": int(adapt_sub23[key]),
            "sub12_flagged": int(adapt_sub12[key]),
        })
    ad_df = pd.DataFrame(ad_rows)
    ad_df.to_csv(OUT_REP / "adaptive_threshold_comparison.csv", index=False)

    # QC transition matrix
    tm = pd.crosstab(rf_df["prev_qc_tier"], rf_df["refined_qc_tier"], margins=True)
    tm.to_csv(OUT_REP / "qc_transition_matrix.csv")

    # === 300 DPI FIGURES ===
    # Fig 1: Review reason breakdown (overlapping)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bd_s = bd_df.sort_values("count_of_287_review")
    ax.barh(bd_s["category"], bd_s["sub23_count"], color="#1f77b4", label="sub23 (3 recordings)")
    ax.barh(bd_s["category"], bd_s["sub12_count"], left=bd_s["sub23_count"], color="#d62728", label="sub12 (multigrasp)")
    for i, (_, r) in enumerate(bd_s.iterrows()):
        ax.text(r["count_of_287_review"] + 3, i, f"{int(r['count_of_287_review'])} ({r['pct_of_287_review']:.1f}%)", va="center", fontsize=8.5)
    ax.set_xlabel("Number of Trials (overlapping categories out of 287 previous REVIEW)")
    ax.set_title("Breakdown of All 287 Previously Flagged REVIEW Trials")
    ax.set_xlim(0, max(bd_s["count_of_287_review"]) * 1.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_review_reason_breakdown.png", dpi=DPI)
    plt.close(fig)

    # Fig 2: Adaptive artifact detection comparison
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    ad_s = ad_df.sort_values("trials_flagged_total")
    ax.barh(ad_s["label"], ad_s["sub23_flagged"], color="#1f77b4", label="sub23 (n=550)")
    ax.barh(ad_s["label"], ad_s["sub12_flagged"], left=ad_s["sub23_flagged"], color="#d62728", label="sub12 (n=150)")
    for i, (_, r) in enumerate(ad_s.iterrows()):
        ax.text(r["trials_flagged_total"] + 3, i, f"{int(r['trials_flagged_total'])} ({r['pct_of_700']:.1f}%)", va="center", fontsize=8.5)
    ax.set_xlabel("Trials Flagged (out of 700 total)")
    ax.set_title("Comparison of Fixed vs Adaptive Artifact Detection Methods")
    ax.set_xlim(0, max(ad_s["trials_flagged_total"]) * 1.22)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "02_adaptive_threshold_comparison.png", dpi=DPI)
    plt.close(fig)

    # Fig 3: Before vs After QC distribution (overall + per-recording)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    prev_c = rf_df["prev_qc_tier"].value_counts()
    ref_c = rf_df["refined_qc_tier"].value_counts()
    tiers = ["PASS", "REVIEW", "FAIL"]
    x = np.arange(3)
    axes[0].bar(x - 0.18, [int(prev_c.get(t, 0)) for t in tiers], width=0.35, color="#7f7f7f", label="Previous QC")
    axes[0].bar(x + 0.18, [int(ref_c.get(t, 0)) for t in tiers], width=0.35, color=["#2ca02c", "#ff7f0e", "#d62728"], label="Refined QC")
    for i, t in enumerate(tiers):
        axes[0].text(i - 0.18, int(prev_c.get(t, 0)) + 8, str(int(prev_c.get(t, 0))), ha="center", fontsize=8.5)
        axes[0].text(i + 0.18, int(ref_c.get(t, 0)) + 8, str(int(ref_c.get(t, 0))), ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(tiers); axes[0].set_ylabel("Trials"); axes[0].set_ylim(0, 520)
    axes[0].set_title("Overall Transition (N=700)")
    axes[0].legend()

    short = {"sub23_ses1_reaching_realMove": "sub23\nreaching", "sub23_ses1_multigrasp_realMove": "sub23\nmultigrasp", "sub23_ses1_twist_realMove": "sub23\ntwist", "sub12_ses1_multigrasp_realMove": "sub12\nmultigrasp"}
    xr = np.arange(len(RECORDINGS))
    pv = [int(((rf_df["recording_id"]==nm)&(rf_df["refined_qc_tier"]=="PASS")).sum()) for nm in RECORDINGS]
    rv = [int(((rf_df["recording_id"]==nm)&(rf_df["refined_qc_tier"]=="REVIEW")).sum()) for nm in RECORDINGS]
    fv = [int(((rf_df["recording_id"]==nm)&(rf_df["refined_qc_tier"]=="FAIL")).sum()) for nm in RECORDINGS]
    axes[1].bar(xr, pv, color="#2ca02c", label="PASS")
    axes[1].bar(xr, rv, bottom=pv, color="#ff7f0e", label="REVIEW")
    axes[1].bar(xr, fv, bottom=np.array(pv)+np.array(rv), color="#d62728", label="FAIL")
    axes[1].set_xticks(xr); axes[1].set_xticklabels([short[nm] for nm in RECORDINGS]); axes[1].set_ylabel("Trials")
    axes[1].set_title("Refined QC by Recording")
    axes[1].legend()
    fig.suptitle("Quality Control Before vs After Refinement (N=700 Real ME Trials)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_before_after_qc_distribution.png", dpi=DPI)
    plt.close(fig)

    # Fig 4: Representative waveforms (PASS clean, PASS promoted smooth blink, REVIEW ambiguous, FAIL pop)
    keys_show = [k for k in ("PASS_clean", "PASS_promoted", "REVIEW", "FAIL_pop") if k in example_trials]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.0), sharex=True)
    t_ep = np.arange(1000) / 250.0
    for ax, key in zip(axes.ravel(), keys_show):
        _, _, ep_ex, title_ex = example_trials[key]
        ax.plot(t_ep, ep_ex[0], color="#1f77b4", lw=1.0, label="HEOG (µV)")
        ax.plot(t_ep, ep_ex[1], color="#d62728", lw=1.0, label="VEOG (µV)")
        ax.set_title(title_ex, fontsize=8.8)
        ax.set_ylabel("µV")
        ax.legend(loc="upper right", fontsize=8)
    axes[1, 0].set_xlabel("Time relative to execution onset (s)")
    axes[1, 1].set_xlabel("Time relative to execution onset (s)")
    fig.suptitle("Representative Trials: PASS, Promoted Physiological PASS, REVIEW, and FAIL", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "04_representative_qc_waveforms.png", dpi=DPI)
    plt.close(fig)

    # Print full numerical summary
    print("=== TRANSITION MATRIX (Previous vs Refined QC) ===")
    print(tm.to_string())
    print("\n=== REVIEW REASON BREAKDOWN (out of 287) ===")
    print(bd_df.to_string(index=False))
    print("\n=== ADAPTIVE THRESHOLD COMPARISON (out of 700) ===")
    print(ad_df.to_string(index=False))
    print("\n=== REFINED QC BY RECORDING ===")
    print(pd.crosstab(rf_df["recording_id"], rf_df["refined_qc_tier"], margins=True).to_string())
    print("\n=== REFINED QC BY CLASS ===")
    print(pd.crosstab(rf_df["task_qualified_label"], rf_df["refined_qc_tier"], margins=True).to_string())
    print("\n=== REFINED REVIEW REASONS ===")
    rc = Counter()
    for s in rf_df[rf_df["refined_qc_tier"] == "REVIEW"]["refined_qc_reasons"]:
        for tok in str(s).split(";"):
            if tok: rc[tok] += 1
    print(dict(rc.most_common()))
    print("\n=== REFINED FAIL REASONS ===")
    fc = Counter()
    for s in rf_df[rf_df["refined_qc_tier"] == "FAIL"]["refined_qc_reasons"]:
        for tok in str(s).split(";"):
            if tok: fc[tok] += 1
    print(dict(fc.most_common()))
    print(f"\nPromoted REVIEW -> PASS (smooth physiological ocular): {int(rf_df['promoted_physiological_pass'].sum())}")
    print(f"Moved REVIEW -> FAIL (ceiling plateau / severe pop): {int(((rf_df['prev_qc_tier']=='REVIEW')&(rf_df['refined_qc_tier']=='FAIL')).sum())}")
    print(f"Total elapsed time: {elapsed_total:.2f} s")


if __name__ == "__main__":
    main()
