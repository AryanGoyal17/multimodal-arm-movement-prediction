"""Publication-quality 300 DPI visualisations for EOG preprocessing verification (Phase 4 & 7).

Every figure includes descriptive titles, legends, labelled axes, and physical units (s, uV, Hz, uV^2/Hz).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure matplotlib has a writable config/cache directory inside sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/exo_eog_mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from exo_eog.signal import sos_double_pass_response

DPI = 300
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_all_diagnostic_figures(
    fig_dir: str | Path,
    *,
    recording_id: str,
    raw_4ch_uv: np.ndarray,
    bipolar_raw_uv: np.ndarray,
    bipolar_filt_uv: np.ndarray,
    native_hz: float,
    sos: np.ndarray,
    low_hz: float,
    high_hz: float,
    welch_raw: dict[str, Any],
    welch_filt: dict[str, Any],
    blink_mask_native: np.ndarray,
    blink_candidates: list[dict[str, Any]],
    resampled_uv: np.ndarray,
    target_hz: float,
    epochs_uv: np.ndarray,
    trials_df: pd.DataFrame,
    is_synthetic: bool = False,
    raw_channel_labels: list[str] | None = None,
    bipolar_labels: list[str] | None = None,
) -> dict[str, Path]:
    """Generate and save all 10 required publication-quality figures at 300 DPI."""
    _style()
    out = Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = " [SYNTHETIC FIXTURE]" if is_synthetic else ""
    saved: dict[str, Path] = {}

    t_nat = np.arange(raw_4ch_uv.shape[0], dtype=np.float64) / native_hz
    t_rs = np.arange(resampled_uv.shape[0], dtype=np.float64) / target_hz

    # 1. Raw four-channel EOG signals (20 s window)
    w_end = min(raw_4ch_uv.shape[0], int(round(20.0 * native_hz)))
    fig, axes = plt.subplots(4, 1, figsize=(11, 7.5), sharex=True)
    r_labels = raw_channel_labels or ["EOG1 (H+)", "EOG2 (V+)", "EOG3 (V-)", "EOG4 (H-)"]
    for c, lbl in enumerate(r_labels):
        axes[c].plot(t_nat[:w_end], raw_4ch_uv[:w_end, c], color=COLORS[c], lw=0.8, label=lbl)
        axes[c].set_ylabel("µV")
        axes[c].legend(loc="upper right")
    axes[0].set_title(f"Raw 4-Channel EOG Signals (0–20 s) — {recording_id}{tag}")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    p = out / "01_raw_4ch_eog.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["raw_4ch"] = p

    # 2. Bipolar HEOG and VEOG derivation (0-60 s)
    w60 = min(bipolar_raw_uv.shape[0], int(round(60.0 * native_hz)))
    b_labels = bipolar_labels or ["HEOG = EOG1 − EOG4", "VEOG = EOG2 − EOG3"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    axes[0].plot(t_nat[:w60], bipolar_raw_uv[:w60, 0], color="#1f77b4", lw=0.8, label=b_labels[0])
    axes[1].plot(t_nat[:w60], bipolar_raw_uv[:w60, 1], color="#d62728", lw=0.8, label=b_labels[1])
    axes[0].set_ylabel("HEOG (µV)")
    axes[1].set_ylabel("VEOG (µV)")
    axes[0].legend(loc="upper right")
    axes[1].legend(loc="upper right")
    axes[0].set_title(f"Derived Bipolar HEOG and VEOG Signals — {recording_id}{tag}")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    p = out / "02_bipolar_heog_veog.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["bipolar"] = p

    # 3. Before-and-after Butterworth filtering (15-45 s to show interior)
    s30, e30 = int(round(15.0 * native_hz)), min(bipolar_raw_uv.shape[0], int(round(45.0 * native_hz)))
    if e30 <= s30:
        s30, e30 = 0, bipolar_raw_uv.shape[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0), sharex=True)
    for c, name in enumerate(("HEOG", "VEOG")):
        axes[c].plot(t_nat[s30:e30], bipolar_raw_uv[s30:e30, c], color="0.55", lw=0.8, label=f"{name} Raw Bipolar")
        axes[c].plot(t_nat[s30:e30], bipolar_filt_uv[s30:e30, c], color=COLORS[c], lw=0.9, label=f"{name} Filtered ({low_hz}–{high_hz} Hz)")
        axes[c].set_ylabel(f"{name} (µV)")
        axes[c].legend(loc="upper right")
    axes[0].set_title(f"Before vs After 4th-Order Zero-Phase Butterworth SOS Filter — {recording_id}{tag}")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    p = out / "03_before_after_butterworth.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["before_after_filter"] = p

    # 4. Filter double-pass frequency response
    freqs = np.logspace(-2, np.log10(min(native_hz, target_hz) / 2.0 * 0.99), 1500)
    gains_sq = sos_double_pass_response(sos, freqs, native_hz)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.semilogx(freqs, gains_sq, color="#1f77b4", lw=2.0, label="Double-pass |H(f)|² (sosfiltfilt)")
    ax.axvline(low_hz, color="#d62728", ls="--", lw=1.2, label=f"Low cutoff ({low_hz} Hz, gain≈0.50)")
    ax.axvline(high_hz, color="#2ca02c", ls="--", lw=1.2, label=f"High cutoff ({high_hz} Hz, gain≈0.50)")
    ax.axhline(0.5, color="0.5", ls=":", lw=1.0, label="Gain = 0.50 (−3 dB single-pass squared)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude Gain |H(f)|² (linear)")
    ax.set_ylim(-0.04, 1.08)
    ax.set_title(f"4th-Order Butterworth Bandpass SOS Frequency Response (fs={native_hz:.0f} Hz){tag}")
    ax.legend(loc="lower center")
    fig.tight_layout()
    p = out / "04_filter_frequency_response.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["filter_response"] = p

    # 5. Power spectral density comparison (Welch)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for c, name in enumerate(("HEOG", "VEOG")):
        if welch_raw.get("status") == "OK":
            f = welch_raw["freqs_hz"]
            m = (f >= 0.05) & (f <= 80.0)
            axes[c].semilogy(f[m], welch_raw["psd_uv2_per_hz"][m, c], color="0.55", lw=1.2, label="Raw Bipolar")
        if welch_filt.get("status") == "OK":
            f2 = welch_filt["freqs_hz"]
            m2 = (f2 >= 0.05) & (f2 <= 80.0)
            axes[c].semilogy(f2[m2], welch_filt["psd_uv2_per_hz"][m2, c], color=COLORS[c], lw=1.4, label="Filtered (0.1–30 Hz)")
        axes[c].axvline(low_hz, color="#d62728", ls=":", lw=1.0)
        axes[c].axvline(high_hz, color="#2ca02c", ls=":", lw=1.0)
        axes[c].set_title(f"{name} Welch PSD")
        axes[c].set_xlabel("Frequency (Hz)")
        axes[c].legend(loc="upper right")
    axes[0].set_ylabel("PSD (µV²/Hz)")
    fig.suptitle(f"Welch PSD Comparison (4 s Hann, 50% overlap) — {recording_id}{tag}", fontweight="bold")
    fig.tight_layout()
    p = out / "05_psd_comparison.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["psd"] = p

    # 6. Pre-cue baseline correction visualization (first valid trial)
    valid_rows = trials_df[trials_df["valid"].astype(bool)] if "valid" in trials_df.columns else trials_df
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    if not valid_rows.empty and pd.notna(valid_rows.iloc[0].get("rest_start_s")):
        r0 = valid_rows.iloc[0]
        tid = r0["trial_uid"]
        rs0 = float(r0["rest_start_s"])
        cs0 = float(r0["cue_start_s"])
        es0 = float(r0["exec_start_s"])
        ee0 = float(es0 + 4.0)
        b0 = float(r0["baseline_start_s"])
        b1 = float(r0["baseline_end_s"])
        s_i = max(0, int(round(rs0 * native_hz)))
        e_i = min(bipolar_filt_uv.shape[0], int(round(ee0 * native_hz)))
        ax.plot(t_nat[s_i:e_i], bipolar_filt_uv[s_i:e_i, 0], color="#1f77b4", lw=0.9, label="HEOG (filtered, uncorrected)")
        ax.plot(t_nat[s_i:e_i], bipolar_filt_uv[s_i:e_i, 0] - float(r0["baseline_heog_uv"]), color="#2ca02c", lw=0.9, ls="--", label=f"HEOG (baseline-corrected, offset={float(r0['baseline_heog_uv']):.2f} µV)")
        ax.axvspan(b0, b1, color="#ffd166", alpha=0.35, label="Pre-cue baseline [cue−1, cue)")
        ax.axvspan(cs0, es0, color="#a8dadc", alpha=0.25, label="Instruction period")
        ax.axvspan(es0, ee0, color="#f4a261", alpha=0.20, label="Execution [0, 4 s)")
        ax.set_title(f"Pre-Cue Resting Baseline Correction — {tid}{tag}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("HEOG (µV)")
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "No valid trial with rest/cue markers available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"Pre-Cue Baseline Correction — {recording_id}{tag}")
    fig.tight_layout()
    p = out / "06_baseline_correction.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["baseline"] = p

    # 7. Detected blink events and blink mask overlay on VEOG
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w_blk = min(bipolar_filt_uv.shape[0], int(round(125.0 * native_hz)))
    ax.plot(t_nat[:w_blk], bipolar_filt_uv[:w_blk, 1], color="#1f77b4", lw=0.8, label="Filtered VEOG (µV)")
    # Shade blink mask intervals
    m_sub = blink_mask_native[:w_blk]
    if np.any(m_sub):
        ax.fill_between(
            t_nat[:w_blk],
            np.nanmin(bipolar_filt_uv[:w_blk, 1]),
            np.nanmax(bipolar_filt_uv[:w_blk, 1]),
            where=m_sub,
            color="#d62728",
            alpha=0.25,
            label="Blink-candidate mask",
        )
    # Mark detected peaks
    for cand in blink_candidates:
        if cand["peak_s"] <= t_nat[w_blk - 1]:
            ax.scatter([cand["peak_s"]], [cand["amplitude_uv"]], color="#d62728", s=28, zorder=5)
    ax.set_title(f"Adaptive MAD Blink-Candidate Detection ({len(blink_candidates)} candidates) — {recording_id}{tag}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("VEOG (µV)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    p = out / "07_blink_detection_mask.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["blinks"] = p

    # 8. Before-and-after downsampling overlay (zoom 2 s window around a blink/movement)
    z0_s = float(blink_candidates[0]["peak_s"] - 1.0) if blink_candidates else 20.0
    z0_s = max(0.0, z0_s)
    z1_s = min(t_nat[-1], z0_s + 2.0)
    in0, in1 = int(round(z0_s * native_hz)), int(round(z1_s * native_hz))
    rs0, rs1 = int(round(z0_s * target_hz)), min(resampled_uv.shape[0], int(round(z1_s * target_hz)))
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.plot(t_nat[in0:in1], bipolar_filt_uv[in0:in1, 1], color="#1f77b4", lw=1.2, alpha=0.8, label=f"Native VEOG ({native_hz:.0f} Hz)")
    ax.plot(t_rs[rs0:rs1], resampled_uv[rs0:rs1, 1], "o-", color="#d62728", ms=2.2, lw=0.9, label=f"Resampled VEOG ({target_hz:.0f} Hz, Kaiser β=5)")
    ax.set_title(f"Polyphase Resampling Overlay ({native_hz:.0f} Hz → {target_hz:.0f} Hz) — {recording_id}{tag}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("VEOG (µV)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    p = out / "08_before_after_downsampling.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["downsampling"] = p

    # 9. Movement epoch segmentation (first up to 4 valid epochs)
    valid_idxs = np.flatnonzero(trials_df["valid"].to_numpy(dtype=bool)) if "valid" in trials_df.columns else np.array([], dtype=int)
    t_ep = np.arange(epochs_uv.shape[2], dtype=np.float64) / target_hz
    show_idx = valid_idxs[:4]
    fig, axes = plt.subplots(max(1, len(show_idx)), 1, figsize=(10.5, max(3.5, 2.0 * len(show_idx))), sharex=True)
    if len(show_idx) == 0:
        axes = [axes]
        axes[0].text(0.5, 0.5, "No valid epochs to display", ha="center", va="center", transform=axes[0].transAxes)
    else:
        if len(show_idx) == 1:
            axes = [axes]
        for ax_i, ti in enumerate(show_idx):
            lbl = str(trials_df.iloc[ti].get("task_qualified_label", trials_df.iloc[ti]["trial_uid"]))
            axes[ax_i].plot(t_ep, epochs_uv[ti, 0], color="#1f77b4", lw=1.0, label="HEOG")
            axes[ax_i].plot(t_ep, epochs_uv[ti, 1], color="#d62728", lw=1.0, label="VEOG")
            axes[ax_i].set_ylabel("µV")
            axes[ax_i].set_title(f"{trials_df.iloc[ti]['trial_uid']} ({lbl})", fontsize=9.5, loc="left")
            axes[ax_i].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Time relative to execution onset (s)")
    fig.suptitle(f"4-Second Baseline-Corrected Execution Epochs — {recording_id}{tag}", fontweight="bold")
    fig.tight_layout()
    p = out / "09_movement_epochs.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["epochs"] = p

    # 10. Signal quality and flagged/invalid trial statistics
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    n_tot = len(trials_df)
    n_valid = int(trials_df["valid"].sum()) if n_tot else 0
    n_invalid = n_tot - n_valid
    n_rev_only = int((trials_df["valid"] & trials_df["review"]).sum()) if n_tot else 0
    cats = ["Valid\n(clean)", "Valid\n(review)", "Invalid\n(hard flag)"]
    vals = [n_valid - n_rev_only, n_rev_only, n_invalid]
    bars = axes[0].bar(cats, vals, color=["#2ca02c", "#ff7f0e", "#d62728"])
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, str(v), ha="center", va="bottom", fontweight="bold")
    axes[0].set_ylabel("Number of trials")
    axes[0].set_title("Trial QC Disposition")

    # Right panel: blink occupancy distribution across trials
    if "blink_occupancy" in trials_df.columns and n_tot > 0:
        axes[1].hist(trials_df["blink_occupancy"].to_numpy(dtype=np.float64) * 100.0, bins=12, color="#1f77b4", edgecolor="white")
        axes[1].set_xlabel("Blink occupancy per epoch (%)")
        axes[1].set_ylabel("Number of trials")
        axes[1].set_title("Blink-Candidate Occupancy")
    fig.suptitle(f"Signal Quality & Trial Flag Statistics — {recording_id}{tag}", fontweight="bold")
    fig.tight_layout()
    p = out / "10_qc_statistics.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    saved["qc_stats"] = p

    return saved
