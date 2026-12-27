"""Raw signal quality inspection, Welch PSD summary, and trial-level QC flagging (P2.1, P5.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

MAD_SCALE = 1.4826


def _bool_runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Return half-open [start, end) index runs where boolean mask is True and length >= min_len."""
    if mask.size == 0 or not np.any(mask):
        return []
    m = np.asarray(mask, dtype=bool)
    padded = np.concatenate(([False], m, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def _flatline_runs(x: np.ndarray, min_samples: int) -> list[tuple[int, int]]:
    """Find exact constant finite runs lasting at least min_samples samples (half-open)."""
    n = x.shape[0]
    if n < min_samples or min_samples < 2:
        return []
    finite = np.isfinite(x)
    # Two adjacent samples are equal iff both finite and x[i+1] == x[i]
    same = finite[:-1] & finite[1:] & (x[:-1] == x[1:])
    runs = _bool_runs(same, min_len=min_samples - 1)
    return [(s, e + 1) for s, e in runs]


def raw_quality(
    data_uv: np.ndarray,
    fs: float,
    channel_names: list[str],
    *,
    flat_s: float = 1.0,
    outlier_k: float = 8.0,
    clip_abs_uv: float | None = None,
) -> dict[str, Any]:
    """Compute per-channel summary stats and half-open hard/review QC intervals.

    Hard intervals (severity='hard'): NONFINITE_GAP, FLATLINE, CONFIRMED_CLIP
    Review intervals (severity='review'): OUTLIER_REVIEW (never deletes a trial on its own)
    """
    arr = np.asarray(data_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(channel_names):
        raise ValueError(f"Expected shape (samples, {len(channel_names)}), got {arr.shape}")
    n_samples, n_ch = arr.shape
    min_flat_samples = max(2, int(round(flat_s * fs)))

    channel_stats: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    hard_invalid_mask = np.zeros((n_samples, n_ch), dtype=bool)
    review_mask = np.zeros((n_samples, n_ch), dtype=bool)

    for c, name in enumerate(channel_names):
        x = arr[:, c]
        fin = np.isfinite(x)
        n_fin = int(fin.sum())
        fin_frac = float(n_fin / n_samples) if n_samples > 0 else 0.0

        # Non-finite gap runs (hard)
        for s, e in _bool_runs(~fin, min_len=1):
            hard_invalid_mask[s:e, c] = True
            intervals.append(
                {
                    "channel": name,
                    "start_sample": s,
                    "end_sample_excl": e,
                    "start_s": s / fs,
                    "end_s_excl": e / fs,
                    "reason": "NONFINITE_GAP",
                    "severity": "hard",
                }
            )

        # Flatline runs (hard)
        for s, e in _flatline_runs(x, min_flat_samples):
            hard_invalid_mask[s:e, c] = True
            intervals.append(
                {
                    "channel": name,
                    "start_sample": s,
                    "end_sample_excl": e,
                    "start_s": s / fs,
                    "end_s_excl": e / fs,
                    "reason": "FLATLINE",
                    "severity": "hard",
                }
            )

        # Documented hard clipping (optional)
        if clip_abs_uv is not None:
            clip_m = fin & (np.abs(x) >= clip_abs_uv)
            for s, e in _bool_runs(clip_m, min_len=1):
                hard_invalid_mask[s:e, c] = True
                intervals.append(
                    {
                        "channel": name,
                        "start_sample": s,
                        "end_sample_excl": e,
                        "start_s": s / fs,
                        "end_s_excl": e / fs,
                        "reason": "CONFIRMED_CLIP",
                        "severity": "hard",
                    }
                )

        if n_fin == 0:
            channel_stats.append(
                {
                    "channel": name,
                    "n_samples": n_samples,
                    "finite_fraction": 0.0,
                    "min_uv": float("nan"),
                    "max_uv": float("nan"),
                    "ptp_uv": float("nan"),
                    "std_uv": float("nan"),
                    "median_uv": float("nan"),
                    "mad_uv": float("nan"),
                    "robust_sigma_uv": float("nan"),
                    "zero_mad": True,
                    "diagnostic": "ALL_NONFINITE",
                    "outlier_fraction": 0.0,
                    "flat_fraction": 0.0,
                }
            )
            continue

        xv = x[fin]
        med = float(np.median(xv))
        mad = float(np.median(np.abs(xv - med)))
        sigma = MAD_SCALE * mad
        zero_mad = (mad == 0.0)
        diag = "ZERO_MAD" if zero_mad else "OK"

        outlier_frac = 0.0
        if not zero_mad:
            out_m = fin & (np.abs(x - med) > outlier_k * sigma)
            outlier_frac = float(out_m.sum() / n_samples)
            review_mask[:, c] |= out_m
            for s, e in _bool_runs(out_m, min_len=1):
                intervals.append(
                    {
                        "channel": name,
                        "start_sample": s,
                        "end_sample_excl": e,
                        "start_s": s / fs,
                        "end_s_excl": e / fs,
                        "reason": "OUTLIER_REVIEW",
                        "severity": "review",
                    }
                )

        flat_frac = float(
            sum(iv["end_sample_excl"] - iv["start_sample"] for iv in intervals if iv["channel"] == name and iv["reason"] == "FLATLINE")
            / n_samples
        )

        channel_stats.append(
            {
                "channel": name,
                "n_samples": n_samples,
                "finite_fraction": fin_frac,
                "min_uv": float(np.min(xv)),
                "max_uv": float(np.max(xv)),
                "ptp_uv": float(np.ptp(xv)),
                "std_uv": float(np.std(xv, ddof=0)),
                "median_uv": med,
                "mad_uv": mad,
                "robust_sigma_uv": sigma,
                "zero_mad": zero_mad,
                "diagnostic": diag,
                "outlier_fraction": outlier_frac,
                "flat_fraction": flat_frac,
            }
        )

    intervals_df = pd.DataFrame(
        intervals,
        columns=["channel", "start_sample", "end_sample_excl", "start_s", "end_s_excl", "reason", "severity"],
    )
    return {
        "channel_stats": channel_stats,
        "intervals": intervals_df,
        "hard_invalid_mask": hard_invalid_mask,
        "review_mask": review_mask,
        "flat_s": flat_s,
        "outlier_k": outlier_k,
        "fs_hz": float(fs),
    }


def welch_summary(
    data_uv: np.ndarray,
    fs: float,
    channel_names: list[str],
    *,
    invalid_mask: np.ndarray | None = None,
    window_s: float = 4.0,
    overlap_fraction: float = 0.5,
) -> dict[str, Any]:
    """Compute Welch PSD in uV^2/Hz on valid continuous stretches using 4 s Hann windows, 50% overlap.

    Returns sample-weighted average PSD across valid stretches plus actual frequency resolution.
    """
    arr = np.asarray(data_uv, dtype=np.float64)
    n_samples, n_ch = arr.shape
    nperseg = int(round(window_s * fs))
    noverlap = int(round(nperseg * overlap_fraction))

    if invalid_mask is None:
        valid_base = np.all(np.isfinite(arr), axis=1)
    else:
        valid_base = np.all(np.isfinite(arr), axis=1) & ~np.any(np.asarray(invalid_mask, dtype=bool), axis=1)

    runs = _bool_runs(valid_base, min_len=nperseg)
    if not runs:
        # Try shortest valid finite stretch if recording itself is shorter than 4 s
        all_runs = _bool_runs(valid_base, min_len=16)
        if not all_runs:
            return {
                "freqs_hz": np.array([], dtype=np.float64),
                "psd_uv2_per_hz": np.empty((0, n_ch), dtype=np.float64),
                "freq_resolution_hz": None,
                "nperseg": nperseg,
                "noverlap": noverlap,
                "runs_used": 0,
                "status": "NO_VALID_STRETCH",
            }
        max_len = max(e - s for s, e in all_runs)
        nperseg = min(nperseg, max_len)
        noverlap = int(round(nperseg * overlap_fraction))
        runs = [(s, e) for s, e in all_runs if (e - s) >= nperseg]

    weighted_psd: np.ndarray | None = None
    total_weight = 0.0
    freqs_out = np.array([], dtype=np.float64)

    for s, e in runs:
        seg = arr[s:e, :]
        w = float(e - s)
        f, pxx = sp_signal.welch(
            seg,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            axis=0,
            scaling="density",
            detrend="constant",
        )
        freqs_out = f
        if weighted_psd is None:
            weighted_psd = w * pxx
        else:
            weighted_psd += w * pxx
        total_weight += w

    assert weighted_psd is not None and total_weight > 0.0
    avg_psd = weighted_psd / total_weight
    df = float(freqs_out[1] - freqs_out[0]) if freqs_out.size > 1 else None
    return {
        "freqs_hz": freqs_out,
        "psd_uv2_per_hz": avg_psd,
        "freq_resolution_hz": df,
        "nperseg": nperseg,
        "noverlap": noverlap,
        "runs_used": len(runs),
        "status": "OK",
    }


def mark_trials(
    trials_df: pd.DataFrame,
    epochs_uv: np.ndarray,
    blink_mask: np.ndarray,
    *,
    invalid_mask_250: np.ndarray | None = None,
    fs_out: float = 250.0,
    flat_s: float = 1.0,
    outlier_k: float = 8.0,
    review_fraction_threshold: float = 0.15,
    high_amp_review_uv: float = 500.0,
    blink_review_fraction: float = 0.50,
    clip_abs_uv: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-trial QC metrics and finalize separate valid (hard) and review flags.

    Never deletes a trial. A natural blink alone never invalidates a movement trial.
    """
    n_trials, n_ch, n_samp = epochs_uv.shape
    if len(trials_df) != n_trials:
        raise ValueError(f"trials_df length ({len(trials_df)}) != epochs count ({n_trials})")

    out = trials_df.copy().reset_index(drop=True)
    min_flat_samples = max(2, int(round(flat_s * fs_out)))

    # Robust reference scale per channel computed only from finite epoch samples (for outlier review)
    chan_med = np.full(n_ch, np.nan, dtype=np.float64)
    chan_sigma = np.full(n_ch, np.nan, dtype=np.float64)
    for c in range(n_ch):
        vals = epochs_uv[:, c, :]
        fin = vals[np.isfinite(vals)]
        if fin.size > 0:
            m = float(np.median(fin))
            chan_med[c] = m
            chan_sigma[c] = MAD_SCALE * float(np.median(np.abs(fin - m)))

    valid_arr = np.zeros(n_trials, dtype=bool)
    review_arr = np.zeros(n_trials, dtype=bool)
    hard_reasons_col: list[str] = []
    review_reasons_col: list[str] = []

    metrics: dict[str, list[float]] = {
        "heog_ptp_uv": [], "veog_ptp_uv": [],
        "heog_max_abs_uv": [], "veog_max_abs_uv": [],
        "heog_finite_frac": [], "veog_finite_frac": [],
        "heog_flat_frac": [], "veog_flat_frac": [],
        "blink_occupancy": [],
    }

    for i in range(n_trials):
        row = out.iloc[i]
        hard_r: list[str] = []
        rev_r: list[str] = []

        # Preserve any upstream hard/review flags from marker, baseline, guard, or epoching
        if str(row.get("epoch_status", "OK")) != "OK":
            hard_r.append(str(row.get("epoch_status")))
        if not bool(row.get("baseline_valid", False)):
            b_reason = str(row.get("baseline_reason", "MISSING_BASELINE"))
            if b_reason and b_reason != "OK":
                hard_r.append(b_reason)
            else:
                hard_r.append("MISSING_BASELINE")
        if bool(row.get("touches_guard", False)):
            hard_r.append("FILTER_GUARD_CONTAMINATED")
        if bool(row.get("cue_spillover_review", False)):
            rev_r.append("POSSIBLE_VISUAL_CUE_SPILLOVER")
        if bool(row.get("cue_estimated_from_protocol", False)):
            rev_r.append("CUE_MARKER_ESTIMATED_FROM_PROTOCOL")
        if bool(row.get("detector_unavailable", False)):
            rev_r.append("BLINK_DETECTOR_UNAVAILABLE")
        if str(row.get("timing_status", "direct_execution_onset")) == "unresolved_cue_to_exec":
            hard_r.append("UNRESOLVED_TIMING")
        if bool(row.get("extends_into_rest", False)):
            rev_r.append("EXTENDS_INTO_CONFIRMED_REST")

        # Per-channel waveform metrics
        ep = epochs_uv[i]  # (2, 1000)
        bm = blink_mask[i]  # (1000,)
        for c, prefix in enumerate(("heog", "veog")):
            x = ep[c]
            fin = np.isfinite(x)
            fin_frac = float(fin.sum() / n_samp) if n_samp > 0 else 0.0
            metrics[f"{prefix}_finite_frac"].append(fin_frac)

            if fin_frac < 1.0:
                hard_r.append(f"{prefix.upper()}_NONFINITE_GAP")

            if fin.any():
                xv = x[fin]
                ptp = float(np.ptp(xv))
                mabs = float(np.max(np.abs(xv)))
                flat_runs = _flatline_runs(x, min_flat_samples)
                flat_frac = float(sum(e - s for s, e in flat_runs) / n_samp)
                if flat_runs:
                    hard_r.append(f"{prefix.upper()}_FLATLINE")
                if clip_abs_uv is not None and mabs >= clip_abs_uv:
                    hard_r.append(f"{prefix.upper()}_CONFIRMED_CLIP")
                if mabs > high_amp_review_uv:
                    rev_r.append(f"{prefix.upper()}_EXTREME_AMP_REVIEW")
                elif np.isfinite(chan_sigma[c]) and chan_sigma[c] > 0:
                    if float(np.max(np.abs(xv - chan_med[c]))) > outlier_k * chan_sigma[c]:
                        rev_r.append(f"{prefix.upper()}_MAD_OUTLIER_REVIEW")
            else:
                ptp = float("nan")
                mabs = float("nan")
                flat_frac = 0.0
                hard_r.append(f"{prefix.upper()}_UNUSABLE_CHANNEL")

            metrics[f"{prefix}_ptp_uv"].append(ptp)
            metrics[f"{prefix}_max_abs_uv"].append(mabs)
            metrics[f"{prefix}_flat_frac"].append(flat_frac)

        # Blink occupancy (review flag only if unusually high; blink alone NEVER invalidates!)
        b_occ = float(np.mean(bm)) if bm.size > 0 else 0.0
        metrics["blink_occupancy"].append(b_occ)
        if b_occ > blink_review_fraction:
            rev_r.append("HIGH_BLINK_OCCUPANCY")

        # Hard check against external 250 Hz invalid mask if provided
        if invalid_mask_250 is not None and "onset_250" in row and int(row["onset_250"]) >= 0:
            s = int(row["onset_250"])
            e = s + n_samp
            if 0 <= s and e <= invalid_mask_250.shape[0]:
                if np.any(invalid_mask_250[s:e]):
                    hard_r.append("HARD_INVALID_OVERLAP")

        # Deduplicate preserving order
        hard_u = list(dict.fromkeys(hard_r))
        rev_u = list(dict.fromkeys(rev_r))

        is_valid = len(hard_u) == 0
        is_review = len(rev_u) > 0
        valid_arr[i] = is_valid
        review_arr[i] = is_review
        hard_reasons_col.append(";".join(hard_u))
        review_reasons_col.append(";".join(rev_u))

    for k, vals in metrics.items():
        out[k] = vals
    out["valid"] = valid_arr
    out["review"] = review_arr
    out["hard_reasons"] = hard_reasons_col
    out["review_reasons"] = review_reasons_col

    union_flagged = (~valid_arr) | review_arr
    review_fraction = float(np.mean(union_flagged)) if n_trials > 0 else 0.0
    summary = {
        "total_trials": n_trials,
        "valid_trials": int(valid_arr.sum()),
        "invalid_trials": int((~valid_arr).sum()),
        "review_trials": int(review_arr.sum()),
        "union_invalid_or_review": int(union_flagged.sum()),
        "review_fraction": review_fraction,
        "review_threshold": review_fraction_threshold,
        "recording_flagged_for_review": bool(review_fraction > review_fraction_threshold),
    }
    return out, summary
