"""Run baseline & blink optimisation experiments on the 4 real ME recordings.

Leaves baseline_v1 (configs/eog.yaml, outputs/real_batch_run/, reports/real/) completely untouched.
Stores all outputs separately under reports/optimisation/ and reports/figures/optimisation/.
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
from exo_eog.io_eog import load_recording, resolve_markers
from exo_eog.optimisation import compute_baseline_variant
from exo_eog.quality import mark_trials, raw_quality
from exo_eog.signal import derive_bipolar, design_sos, estimate_guard_length, filter_runs, resample_runs, valid_runs_from_mask

DPI = 300
BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parents[1]
REAL_ROOT = PROJECT_ROOT / "real_data" / "ME"
REP_DIR = BASE_DIR / "reports" / "optimisation"
FIG_DIR = BASE_DIR / "reports" / "figures" / "optimisation"
RECORDINGS = [
    "sub23_ses1_reaching_realMove",
    "sub23_ses1_multigrasp_realMove",
    "sub23_ses1_twist_realMove",
    "sub12_ses1_multigrasp_realMove",
]


def _band_powers(epochs: np.ndarray, fs: float = 250.0) -> dict[str, float]:
    """Mean PSD band power across epochs & channels in (0.1-4, 4-12, 12-30 Hz)."""
    f, pxx = sp_signal.welch(epochs, fs=fs, window="hann", nperseg=min(500, epochs.shape[-1]), axis=-1)
    def _bp(lo: float, hi: float) -> float:
        m = (f >= lo) & (f <= hi)
        return float(np.mean(np.trapezoid(pxx[..., m], f[m], axis=-1)))
    return {"0.1_4hz": _bp(0.1, 4.0), "4_12hz": _bp(4.0, 12.0), "12_30hz": _bp(12.0, 30.0)}


def _drift_and_corr(ep_test: np.ndarray, ep_ref: np.ndarray, fs: float = 250.0) -> dict[str, float]:
    """Residual slope (|uV/s|), |median|, Pearson r, and RMS diff vs reference on common epochs."""
    n, ch, tlen = ep_test.shape
    t = np.arange(tlen, dtype=np.float64) / fs
    tc = t - t.mean()
    denom = float(np.sum(tc ** 2))
    slopes = np.abs(np.sum(ep_test * tc[None, None, :], axis=-1) / denom)
    meds = np.abs(np.median(ep_test, axis=-1))
    # Flatten common epochs per channel for waveform correlation
    r_vals = []
    for c in range(ch):
        a = ep_test[:, c, :].ravel()
        b = ep_ref[:, c, :].ravel()
        r_vals.append(float(np.corrcoef(a, b)[0, 1]))
    rms_diff = float(np.sqrt(np.mean((ep_test - ep_ref) ** 2)))
    return {
        "mean_abs_slope_uv_s": float(np.mean(slopes)),
        "mean_abs_epoch_median_uv": float(np.mean(meds)),
        "pearson_r_heog": r_vals[0],
        "pearson_r_veog": r_vals[1],
        "rms_diff_vs_none_uv": rms_diff,
    }


def _primary_reasons(df: pd.DataFrame) -> dict[str, int]:
    cnt: Counter[str] = Counter()
    ignore = {"MISSING_BASELINE_PLACEHOLDER", "HEOG_NONFINITE_GAP", "HEOG_UNUSABLE_CHANNEL", "VEOG_NONFINITE_GAP", "VEOG_UNUSABLE_CHANNEL"}
    for s in df[~df["valid"]]["hard_reasons"].dropna():
        for tok in str(s).split(";"):
            if tok and tok not in ignore:
                cnt[tok] += 1
    return dict(cnt)


def _preload_recording(name: str) -> dict[str, Any]:
    """Load, calibrate, bipolar-derive, filter, and resample one real recording ONCE (identical upstream)."""
    t0 = time.perf_counter()
    rec = load_recording(REAL_ROOT / name)
    ev = resolve_markers(rec)
    raw_qc = raw_quality(rec.data_uv, rec.native_hz, ["EOG1", "EOG2", "EOG3", "EOG4"], flat_s=1.0, outlier_k=8.0)
    bp_raw, inv_bp = derive_bipolar(rec.data_uv, raw_qc["hard_invalid_mask"])
    sos = design_sos(rec.native_hz, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
    ginfo = estimate_guard_length(sos, rec.native_hz, padtype="odd")
    filt_bp, guard_nat, _ = filter_runs(bp_raw, rec.native_hz, sos, invalid_mask=inv_bp, padtype="odd", guard_samples=ginfo["guard_samples"])
    rs_uv, inv_250, _ = resample_runs(filt_bp, rec.native_hz, 250.0, invalid_mask=inv_bp, kaiser_beta=5.0)
    guard_runs_s = [(s / rec.native_hz, e / rec.native_hz) for s, e in valid_runs_from_mask(guard_nat, 1)]
    guard_250, _ = map_intervals(guard_runs_s, rs_uv.shape[0], 250.0)
    # Precompute blink masks for k = 3, 4, 5, 6
    blinks: dict[float, tuple[np.ndarray, list[dict[str, Any]], dict[str, Any], np.ndarray]] = {}
    for k in (3.0, 4.0, 5.0, 6.0):
        tb = time.perf_counter()
        bm_nat, cands, binfo = detect_blinks(filt_bp[:, 1], rec.native_hz, invalid_mask=np.any(inv_bp, axis=1), k=k, min_width_s=0.06, max_width_s=0.60, min_distance_s=0.20, margin_s=0.05)
        b_ivs_s = [(c["mask_start_s"], c["mask_end_s_excl"]) for c in cands]
        bm_250, _ = map_intervals(b_ivs_s, rs_uv.shape[0], 250.0)
        binfo = dict(binfo)
        binfo["blink_elapsed_s"] = time.perf_counter() - tb
        blinks[k] = (bm_nat, cands, binfo, bm_250)
    return {
        "name": name,
        "rec": rec,
        "ev": ev,
        "filt_bp": filt_bp,
        "inv_bp": inv_bp,
        "guard_nat": guard_nat,
        "rs_uv": rs_uv,
        "inv_250": inv_250,
        "guard_250": guard_250,
        "blinks": blinks,
        "guard_info": ginfo,
        "preload_s": time.perf_counter() - t0,
    }


def _eval_config(pre: dict[str, Any], method: str, win_s: float, k: float, min_cf: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    bm_nat, cands, binfo, bm_250 = pre["blinks"][k]
    ev_bl = compute_baseline_variant(
        pre["filt_bp"],
        pre["ev"],
        pre["rec"].native_hz,
        method=method,
        window_s=win_s,
        min_clean_fraction=min_cf,
        invalid_mask=pre["inv_bp"],
        guard_mask=pre["guard_nat"],
        blink_mask=bm_nat,
        detector_valid_mask=binfo["detector_valid_mask"],
    )
    ep, ebm, ev_ep = cut_epochs(pre["rs_uv"], bm_250, ev_bl, target_hz=250.0, tmin_s=0.0, tmax_s=4.0, guard_mask_250=pre["guard_250"])
    trials, qc = mark_trials(ev_ep, ep, ebm, invalid_mask_250=pre["inv_250"], fs_out=250.0)
    elapsed_s = (time.perf_counter() - t0) + binfo["blink_elapsed_s"]
    return {
        "trials": trials,
        "epochs": ep,
        "qc": qc,
        "binfo": binfo,
        "cands": cands,
        "elapsed_s": elapsed_s,
        "reasons": _primary_reasons(trials),
    }


def main() -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Preloading all 4 real ME recordings (read-only)...")
    cache = {nm: _preload_recording(nm) for nm in RECORDINGS}

    # === STEP 1: BASELINE CORRECTION COMPARISON (k=4.0, min_clean_fraction=0.80) ===
    baseline_specs = [
        ("none", "none", 0.0),
        ("med_1.0s_v1", "med_fixed", 1.0),
        ("med_0.5s", "med_fixed", 0.5),
        ("med_1.5s", "med_fixed", 1.5),
        ("adaptive_clean_rest_1.0s", "adaptive_clean_rest", 1.0),
    ]
    bl_rows = []
    bl_results: dict[tuple[str, str], dict[str, Any]] = {}
    for nm, pre in cache.items():
        for label, method, win_s in baseline_specs:
            res = _eval_config(pre, method, win_s, k=4.0, min_cf=0.80)
            bl_results[(nm, label)] = res

        # Common evaluable set across ALL baseline strategies (intersection of valid)
        common_mask = np.ones(len(pre["ev"]), dtype=bool)
        for label, _, _ in baseline_specs:
            common_mask &= bl_results[(nm, label)]["trials"]["valid"].to_numpy(dtype=bool)
        n_common = int(common_mask.sum())
        ep_none_c = bl_results[(nm, "none")]["epochs"][common_mask]
        bp_none = _band_powers(ep_none_c)

        for label, method, win_s in baseline_specs:
            res = bl_results[(nm, label)]
            t = res["trials"]
            ep_c = res["epochs"][common_mask]
            dq = _drift_and_corr(ep_c, ep_none_c)
            bp = _band_powers(ep_c)
            off_h = t.loc[common_mask, "baseline_heog_uv"].to_numpy(dtype=np.float64)
            off_v = t.loc[common_mask, "baseline_veog_uv"].to_numpy(dtype=np.float64)
            per_cls = t.groupby("task_qualified_label")["valid"].mean().round(3).to_dict()
            bl_rows.append({
                "recording_id": nm,
                "baseline_config": label,
                "method": method,
                "window_s": win_s,
                "total_trials": len(t),
                "valid_trials": int(t["valid"].sum()),
                "invalid_trials": int((~t["valid"]).sum()),
                "retention_pct": round(100.0 * t["valid"].mean(), 2),
                "common_eval_n": n_common,
                "blink_base_rejects": res["reasons"].get("BASELINE_INSUFFICIENT_AFTER_BLINKS", 0),
                "missing_cue_rejects": res["reasons"].get("MISSING_CUE_MARKER", 0),
                "guard_rejects": res["reasons"].get("FILTER_GUARD_CONTAMINATED", 0),
                "offset_std_heog_uv": round(float(np.std(off_h)), 2),
                "offset_std_veog_uv": round(float(np.std(off_v)), 2),
                "offset_mad_heog_uv": round(float(np.median(np.abs(off_h - np.median(off_h)))), 2),
                "offset_mad_veog_uv": round(float(np.median(np.abs(off_v - np.median(off_v)))), 2),
                "residual_slope_uv_s": round(dq["mean_abs_slope_uv_s"], 3),
                "residual_abs_median_uv": round(dq["mean_abs_epoch_median_uv"], 3),
                "pearson_r_heog_vs_none": round(dq["pearson_r_heog"], 6),
                "pearson_r_veog_vs_none": round(dq["pearson_r_veog"], 6),
                "rms_diff_vs_none_uv": round(dq["rms_diff_vs_none_uv"], 3),
                "psd_ratio_0.1_4hz": round(bp["0.1_4hz"] / bp_none["0.1_4hz"], 6) if bp_none["0.1_4hz"] > 0 else np.nan,
                "psd_ratio_4_12hz": round(bp["4_12hz"] / bp_none["4_12hz"], 6) if bp_none["4_12hz"] > 0 else np.nan,
                "psd_ratio_12_30hz": round(bp["12_30hz"] / bp_none["12_30hz"], 6) if bp_none["12_30hz"] > 0 else np.nan,
                "blink_occ_pct": round(100.0 * res["binfo"]["blink_fraction_of_valid"], 2),
                "elapsed_s": round(res["elapsed_s"], 3),
                "per_class_retention": json.dumps(per_cls),
            })

    bl_df = pd.DataFrame(bl_rows)
    bl_df.to_csv(REP_DIR / "baseline_comparison.csv", index=False)
    print("Saved baseline_comparison.csv")

    # === STEP 2: BLINK THRESHOLD x MIN_CLEAN_FRACTION GRID ===
    bk_rows = []
    for nm, pre in cache.items():
        for k in (3.0, 4.0, 5.0, 6.0):
            bm_nat, cands, binfo, bm_250 = pre["blinks"][k]
            signs = np.array([c["sign"] for c in cands], dtype=int) if cands else np.array([], dtype=int)
            widths = np.array([c["width_s"] for c in cands], dtype=float) if cands else np.array([], dtype=float)
            pos_pct = float(100.0 * (signs == 1).mean()) if signs.size else 0.0
            med_w = float(np.median(widths)) if widths.size else 0.0
            thresh_uv = float(binfo["blocks"][0]["threshold_uv"])
            for method_lbl, method in [("med_1.0s_v1", "med_fixed"), ("adaptive_clean_rest_1.0s", "adaptive_clean_rest")]:
                for min_cf in (0.60, 0.70, 0.80):
                    res = _eval_config(pre, method, 1.0, k=k, min_cf=min_cf)
                    t = res["trials"]
                    bk_rows.append({
                        "recording_id": nm,
                        "baseline_config": method_lbl,
                        "blink_k": k,
                        "threshold_uv": round(thresh_uv, 2),
                        "min_clean_fraction": min_cf,
                        "n_blink_candidates": len(cands),
                        "pos_blink_pct": round(pos_pct, 1),
                        "med_blink_width_s": round(med_w, 3),
                        "blink_occ_pct": round(100.0 * binfo["blink_fraction_of_valid"], 2),
                        "total_trials": len(t),
                        "valid_trials": int(t["valid"].sum()),
                        "invalid_trials": int((~t["valid"]).sum()),
                        "retention_pct": round(100.0 * t["valid"].mean(), 2),
                        "blink_base_rejects": res["reasons"].get("BASELINE_INSUFFICIENT_AFTER_BLINKS", 0),
                        "elapsed_s": round(res["elapsed_s"], 3),
                    })

    bk_df = pd.DataFrame(bk_rows)
    bk_df.to_csv(REP_DIR / "blink_threshold_comparison.csv", index=False)
    print("Saved blink_threshold_comparison.csv")

    # === PLOTS (300 DPI) ===
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.3})

    # Plot 1: Baseline retention comparison across all 4 recordings
    fig, ax = plt.subplots(figsize=(11, 5.0))
    order = ["none", "med_0.5s", "med_1.0s_v1", "med_1.5s", "adaptive_clean_rest_1.0s"]
    short_names = {"sub23_ses1_reaching_realMove": "sub23 reaching", "sub23_ses1_multigrasp_realMove": "sub23 multigrasp", "sub23_ses1_twist_realMove": "sub23 twist", "sub12_ses1_multigrasp_realMove": "sub12 multigrasp"}
    x = np.arange(len(RECORDINGS))
    w = 0.16
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#9467bd", "#2ca02c"]
    for bi, bname in enumerate(order):
        vals = [float(bl_df[(bl_df["recording_id"] == nm) & (bl_df["baseline_config"] == bname)]["retention_pct"].iloc[0]) for nm in RECORDINGS]
        bars = ax.bar(x + (bi - 2) * w, vals, width=w, color=colors[bi], label=bname)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels([short_names[nm] for nm in RECORDINGS])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Valid Trial Retention (%)")
    ax.set_title("Baseline Correction Comparison: Trial Retention Across Real ME Recordings (k=4, clean≥80%)")
    ax.legend(ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_baseline_retention_comparison.png", dpi=DPI)
    plt.close(fig)

    # Plot 2: Signal quality on common evaluable trials (residual median & waveform r vs none)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    sub_b = bl_df.groupby("baseline_config")[["residual_abs_median_uv", "pearson_r_heog_vs_none", "pearson_r_veog_vs_none", "rms_diff_vs_none_uv"]].mean().reindex(order)
    axes[0].bar(range(len(order)), sub_b["residual_abs_median_uv"], color=colors)
    axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels(order, rotation=20, ha="right")
    axes[0].set_ylabel("Mean |Epoch Median| (µV)")
    axes[0].set_title("Residual Baseline Offset (Common Trials)")
    axes[1].bar(range(len(order)), sub_b["rms_diff_vs_none_uv"], color=colors)
    axes[1].set_xticks(range(len(order))); axes[1].set_xticklabels(order, rotation=20, ha="right")
    axes[1].set_ylabel("RMS Shift vs Uncorrected (µV)")
    axes[1].set_title("Waveform Offset Magnitude (Common Trials)")
    fig.suptitle("Baseline Correction Signal Quality on Common Evaluable Trials (Mean Across 4 Recordings)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_baseline_signal_quality_common_set.png", dpi=DPI)
    plt.close(fig)

    # Plot 3: Blink threshold heatmap (med_1.0s_v1 vs adaptive_clean_rest_1.0s) — total retention % across 700 trials
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True, constrained_layout=True)
    for ax_i, bcfg in enumerate(["med_1.0s_v1", "adaptive_clean_rest_1.0s"]):
        sub = bk_df[bk_df["baseline_config"] == bcfg].groupby(["blink_k", "min_clean_fraction"])["valid_trials"].sum().unstack()
        pct = 100.0 * sub / 700.0
        im = axes[ax_i].imshow(pct.to_numpy(), vmin=65, vmax=100, cmap="YlGn", aspect="auto")
        axes[ax_i].set_xticks(range(len(pct.columns))); axes[ax_i].set_xticklabels([f"{int(c*100)}%" for c in pct.columns])
        axes[ax_i].set_yticks(range(len(pct.index))); axes[ax_i].set_yticklabels([f"k={k:.0f}" for k in pct.index])
        axes[ax_i].set_xlabel("Min Clean Baseline Fraction")
        if ax_i == 0:
            axes[ax_i].set_ylabel("Adaptive MAD Multiplier (k)")
        axes[ax_i].set_title(f"{bcfg} (Total / 700)")
        for r in range(pct.shape[0]):
            for c in range(pct.shape[1]):
                val = pct.iloc[r, c]
                nv = int(sub.iloc[r, c])
                axes[ax_i].text(c, r, f"{val:.1f}%\n({nv}/700)", ha="center", va="center", fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Retention (%)", shrink=0.85)
    fig.suptitle("Blink Threshold (k) × Clean Fraction Sensitivity Across All 700 Real Trials", fontweight="bold")
    fig.savefig(FIG_DIR / "03_blink_threshold_heatmap.png", dpi=DPI)
    plt.close(fig)

    # Plot 4: Blink morphology — positive vs negative polarity across k=3..6 on sub23 reaching
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    reach = cache["sub23_ses1_reaching_realMove"]
    ks = [3.0, 4.0, 5.0, 6.0]
    pos_cnts = [sum(1 for c in reach["blinks"][k][1] if c["sign"] == 1) for k in ks]
    neg_cnts = [sum(1 for c in reach["blinks"][k][1] if c["sign"] == -1) for k in ks]
    axes[0].bar(ks, pos_cnts, width=0.55, color="#1f77b4", label="Positive (+, blink-like)")
    axes[0].bar(ks, neg_cnts, width=0.55, bottom=pos_cnts, color="#d62728", label="Negative (−, possible saccade/rebound)")
    axes[0].set_xticks(ks); axes[0].set_xticklabels([f"k={int(k)}" for k in ks])
    axes[0].set_ylabel("Detected Candidates")
    axes[0].set_title("Polarity Breakdown (sub23 reaching)")
    axes[0].legend()
    # Right: Up vs Down blink peak counts at k=4
    cands4 = reach["blinks"][4.0][1]
    ev_r = reach["ev"]
    cls_list = ["reaching::Up", "reaching::Down", "reaching::Left", "reaching::Right", "reaching::Forward", "reaching::Backward"]
    p_cls, n_cls = [], []
    for cl in cls_list:
        sub_ev = ev_r[ev_r["task_qualified_label"] == cl]
        pc = nc = 0
        for _, row in sub_ev.iterrows():
            s0, e0 = float(row["exec_start_s"]), float(row["exec_start_s"]) + 4.0
            for c in cands4:
                if s0 <= c["peak_s"] < e0:
                    if c["sign"] == 1: pc += 1
                    else: nc += 1
        p_cls.append(pc); n_cls.append(nc)
    xc = np.arange(len(cls_list))
    axes[1].bar(xc, p_cls, color="#1f77b4", label="Positive (+)")
    axes[1].bar(xc, n_cls, bottom=p_cls, color="#d62728", label="Negative (−)")
    axes[1].set_xticks(xc); axes[1].set_xticklabels([c.split("::")[1] for c in cls_list], rotation=20)
    axes[1].set_ylabel("Candidates inside [0, 4 s) epochs")
    axes[1].set_title("Up vs Down Class Polarity (k=4)")
    axes[1].legend()
    fig.suptitle("Blink vs Vertical Eye-Movement Polarity Analysis (sub23_ses1_reaching_realMove)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_blink_morphology_up_vs_down.png", dpi=DPI)
    plt.close(fig)

    # Plot 5: Subject 12 forensics — 5-minute RMS by channel showing transient hEOG_L artifact
    pre12 = cache["sub12_ses1_multigrasp_realMove"]
    uv12_f = pre12["rs_uv"]
    seg = 300 * 250
    n_blocks = int(np.ceil(len(uv12_f) / seg))
    mins = np.arange(n_blocks) * 5 + 2.5
    s12_raw = np.load(REAL_ROOT / "sub12_ses1_multigrasp_realMove" / "signal.npy", allow_pickle=False)[::10].astype(np.float64) * np.array(pre12["rec"].metadata["resolution"])
    sos250 = design_sos(250.0, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
    s12_f = sp_signal.sosfiltfilt(sos250, s12_raw, axis=0, padtype="odd")
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    for c, (nm_c, col) in enumerate(zip(["hEOG_L (res=0.112)", "hEOG_R (res=0.022)", "vEOG_U (res=0.048)", "vEOG_D (res=0.018)"], ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e"])):
        rms_b = [float(np.sqrt(np.mean(s12_f[i*seg : min(len(s12_f),(i+1)*seg), c] ** 2))) for i in range(n_blocks)]
        ax.plot(mins, rms_b, "o-", color=col, lw=1.8, label=nm_c)
    ax.set_xlabel("Recording Time (minutes)")
    ax.set_ylabel("Filtered RMS (µV, 0.1–30 Hz)")
    ax.set_title("Subject 12 Multigrasp: Per-Channel 5-Minute RMS (Transient hEOG_L Artifact at 15–20 min)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_subject12_forensics.png", dpi=DPI)
    plt.close(fig)

    # Plot 6: baseline_v1 vs recommended (adaptive_clean_rest_1.0s, k=4.0, clean>=80%)
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    v1_vals = [int(bl_df[(bl_df["recording_id"] == nm) & (bl_df["baseline_config"] == "med_1.0s_v1")]["valid_trials"].iloc[0]) for nm in RECORDINGS]
    rec_vals = [int(bl_df[(bl_df["recording_id"] == nm) & (bl_df["baseline_config"] == "adaptive_clean_rest_1.0s")]["valid_trials"].iloc[0]) for nm in RECORDINGS]
    tot_vals = [int(bl_df[(bl_df["recording_id"] == nm) & (bl_df["baseline_config"] == "med_1.0s_v1")]["total_trials"].iloc[0]) for nm in RECORDINGS]
    xr = np.arange(len(RECORDINGS))
    ax.bar(xr - 0.19, v1_vals, width=0.36, color="#1f77b4", label="baseline_v1 (med_1.0s, k=4, clean≥80%)")
    ax.bar(xr + 0.19, rec_vals, width=0.36, color="#2ca02c", label="Recommended (adaptive_clean_rest 1.0 s, k=4, clean≥80%)")
    for i in range(len(RECORDINGS)):
        ax.text(i - 0.19, v1_vals[i] + 3, f"{v1_vals[i]}/{tot_vals[i]}\n({100*v1_vals[i]/tot_vals[i]:.1f}%)", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.19, rec_vals[i] + 3, f"{rec_vals[i]}/{tot_vals[i]}\n({100*rec_vals[i]/tot_vals[i]:.1f}%)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(xr); ax.set_xticklabels([short_names[nm] for nm in RECORDINGS])
    ax.set_ylim(0, 345)
    ax.set_ylabel("Valid Trials Retained")
    ax.set_title(f"baseline_v1 ({sum(v1_vals)}/700, {100*sum(v1_vals)/700:.1f}%) vs Recommended ({sum(rec_vals)}/700, {100*sum(rec_vals)/700:.1f}%)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_baseline_v1_vs_recommended.png", dpi=DPI)
    plt.close(fig)

    # Summary print for terminal inspection
    print("\n=== AGGREGATE BASELINE COMPARISON (4 real recordings, 700 total trials) ===")
    agg = bl_df.groupby("baseline_config")[["valid_trials", "invalid_trials", "blink_base_rejects", "offset_std_heog_uv", "offset_std_veog_uv", "residual_abs_median_uv", "rms_diff_vs_none_uv", "elapsed_s"]].agg({
        "valid_trials": "sum", "invalid_trials": "sum", "blink_base_rejects": "sum",
        "offset_std_heog_uv": "mean", "offset_std_veog_uv": "mean",
        "residual_abs_median_uv": "mean", "rms_diff_vs_none_uv": "mean", "elapsed_s": "sum",
    })
    agg["retention_pct"] = (100.0 * agg["valid_trials"] / 700.0).round(2)
    print(agg.reindex(order).to_string())

    print("\n=== BLINK GRID SUMMARY (med_1.0s_v1 vs adaptive_clean_rest_1.0s, total / 700) ===")
    print(bk_df.groupby(["baseline_config", "blink_k", "min_clean_fraction"])[["valid_trials", "blink_base_rejects", "blink_occ_pct"]].agg({
        "valid_trials": "sum", "blink_base_rejects": "sum", "blink_occ_pct": "mean",
    }).to_string())


if __name__ == "__main__":
    main()
