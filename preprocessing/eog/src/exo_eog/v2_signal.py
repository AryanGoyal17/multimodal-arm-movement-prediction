"""EOG_PREPROCESSING_V2.0 core signal processing primitives.

Implements:
- Shared loader integration hook (tools.load_data) with fallback to lossless BBCI loader
- Pre-filter 4-channel raw artifact inspection (nonfinite, flatline, plateau, jump/pop, deriv spike)
- Bipolar EOG derivation (HEOG = hEOG_L - hEOG_R, VEOG = vEOG_U - vEOG_D)
- Causal forward-only Butterworth SOS bandpass filtering (scipy.signal.sosfilt)
- Causal filter settling / startup transient & forward-only ringing estimation
- Trailing-window causal moving RMS & MAD anomaly detection
- Shared downsampling integration hook (preprocessing.to_250hz) with conservative mask mapping
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as sp_signal

from exo_eog.io_eog import BBCI_ELECTRODE_ALIASES, LoadedRecording, load_recording
from exo_eog.qc_refinement import detect_ceiling_plateaus
from exo_eog.quality import raw_quality, welch_summary
from exo_eog.signal import design_sos, resample_runs, valid_runs_from_mask
from exo_eog.validation import detect_derivative_spikes

EXPECTED_EOG_CHANNELS = ["hEOG_L", "hEOG_R", "vEOG_U", "vEOG_D"]
MAD_SCALE = 1.4826


def _ensure_project_on_path(project_root: Path | None) -> None:
    if project_root is not None:
        root_str = str(project_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)


def load_recording_v2(
    src_dir: Path | str,
    *,
    project_root: Path | None = None,
    expected_channels: list[str] | None = None,
) -> tuple[LoadedRecording, dict[str, Any]]:
    """Load calibrated EOG recording in uV using shared tools/load_data.py if available.

    Never applies duplicate resolution scaling or whole-recording mean subtraction.
    Verifies and reorders channels to [hEOG_L, hEOG_R, vEOG_U, vEOG_D] using metadata.
    """
    _ensure_project_on_path(project_root)
    exp_ch = list(expected_channels or EXPECTED_EOG_CHANNELS)
    src_path = Path(src_dir)

    shared_loader_available = False
    shared_loader_error: str | None = None
    rec_channels: list[str] | None = None

    try:
        mod = importlib.import_module("tools.load_data")
        load_fn = getattr(mod, "load_data", None)
        if callable(load_fn):
            shared_loader_available = True
            loaded = load_fn(str(src_path))
            if isinstance(loaded, LoadedRecording):
                rec = loaded
            elif isinstance(loaded, dict):
                data_uv = np.asarray(loaded["data"], dtype=np.float64)
                fs = float(loaded["fs"])
                rec_channels = list(loaded.get("channels", exp_ch))
                rec = LoadedRecording(
                    recording_id=src_path.name,
                    source_path=str(src_path),
                    format="shared_tools_load_data",
                    subject=str(loaded.get("subject", src_path.name.split("_")[0])),
                    session=str(loaded.get("session", "ses1")),
                    task=str(loaded.get("task", "unknown")),
                    condition=str(loaded.get("condition", "realMove")),
                    data_uv=data_uv,
                    native_hz=fs,
                    time_origin_s=float(loaded.get("time_origin_s", 0.0)),
                    units_raw=str(loaded.get("units", "uV")),
                    conversion_factor=1.0,
                    channel_map=list(loaded.get("channel_map", [])),
                    raw_markers=list(loaded.get("raw_markers", [])),
                    metadata=dict(loaded.get("metadata", {})),
                )
            else:
                raise TypeError(f"Unsupported return type from tools.load_data: {type(loaded).__name__}")
        else:
            shared_loader_error = "tools.load_data module found but load_data() callable is missing"
            rec = load_recording(src_path)
    except ImportError as exc:
        shared_loader_error = f"tools.load_data unavailable ({exc})"
        rec = load_recording(src_path)

    if rec_channels is None:
        # Resolve channel labels from channel_map (original_label or electrode_identity)
        rec_channels = []
        for entry in rec.channel_map:
            lbl = str(entry.get("original_label", ""))
            if not lbl:
                eid = str(entry.get("electrode_identity", ""))
                lbl = BBCI_ELECTRODE_ALIASES.get(eid, eid)
            rec_channels.append(lbl)
        if len(rec_channels) != 4:
            rec_channels = ["hEOG_L", "vEOG_U", "vEOG_D", "hEOG_R"]

    if not set(exp_ch).issubset(set(rec_channels)):
        raise ValueError(f"Recording {rec.recording_id} channels {rec_channels} do not contain {exp_ch}")

    ch_map = [rec_channels.index(ch) for ch in exp_ch]
    if ch_map != [0, 1, 2, 3]:
        data_ordered = np.asarray(rec.data_uv[:, ch_map], dtype=np.float64)
        rec = LoadedRecording(
            recording_id=rec.recording_id,
            source_path=rec.source_path,
            format=rec.format,
            subject=rec.subject,
            session=rec.session,
            task=rec.task,
            condition=rec.condition,
            data_uv=data_ordered,
            native_hz=rec.native_hz,
            time_origin_s=rec.time_origin_s,
            units_raw=rec.units_raw,
            conversion_factor=rec.conversion_factor,
            channel_map=[rec.channel_map[i] for i in ch_map] if len(rec.channel_map) == 4 else rec.channel_map,
            raw_markers=rec.raw_markers,
            metadata=rec.metadata,
        )

    loader_info = {
        "shared_loader_available": shared_loader_available,
        "shared_loader_status": "SHARED_LOADER_USED" if shared_loader_available else "BLOCKED_BY_MISSING_SHARED_UTILITY",
        "shared_loader_note": shared_loader_error or "Loaded via tools.load_data",
        "fallback_used": not shared_loader_available,
        "units": "uV",
        "native_hz": float(rec.native_hz),
        "shape": list(rec.data_uv.shape),
        "channels": list(exp_ch),
        "double_calibration_prevented": True,
        "mean_subtracted": False,
    }
    return rec, loader_info


def detect_electrode_jumps(
    x_uv: np.ndarray,
    fs: float,
    *,
    jump_uv: float = 400.0,
    max_step_samples: int = 2,
    dilation_s: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect sudden electrode jumps / pops (>= jump_uv within <= max_step_samples) on raw data."""
    x = np.asarray(x_uv, dtype=np.float64)
    n = x.size
    mask = np.zeros(n, dtype=bool)
    if n <= max_step_samples:
        return mask, {"available": False, "n_jumps": 0, "flagged_samples": 0}

    hits = np.zeros(n, dtype=bool)
    for step in range(1, max_step_samples + 1):
        fin = np.isfinite(x[:-step]) & np.isfinite(x[step:])
        diff = np.zeros(n - step, dtype=np.float64)
        diff[fin] = np.abs(x[step:][fin] - x[:-step][fin])
        idx = np.flatnonzero(fin & (diff >= float(jump_uv)))
        if idx.size > 0:
            hits[idx] = True
            hits[idx + step] = True

    dil = max(1, int(round(dilation_s * fs)))
    hit_idx = np.flatnonzero(hits)
    for h in hit_idx:
        s = max(0, int(h) - dil)
        e = min(n, int(h) + dil + 1)
        mask[s:e] = True

    return mask, {
        "available": True,
        "jump_uv": float(jump_uv),
        "max_step_samples": int(max_step_samples),
        "raw_hit_samples": int(hit_idx.size),
        "flagged_samples": int(mask.sum()),
        "flagged_fraction": float(mask.mean()),
    }


def inspect_raw_artifacts_v2(
    data_4ch_uv: np.ndarray,
    fs: float,
    channel_names: list[str] | None = None,
    *,
    flat_s: float = 1.0,
    outlier_k: float = 8.0,
    plateau_min_duration_s: float = 0.25,
    plateau_min_abs_uv: float = 2000.0,
    plateau_max_deriv_uv_s: float = 500.0,
    plateau_max_window_std_uv: float = 25.0,
    jump_uv: float = 400.0,
    deriv_spike_k: float = 10.0,
    deriv_spike_min_uv_s: float = 50000.0,
    deriv_spike_dilation_s: float = 0.05,
) -> dict[str, Any]:
    """Perform pre-filter, pre-bipolar artifact inspection on the 4 calibrated channels.

    Never deletes or interpolates the underlying signal.
    """
    ch_names = list(channel_names or EXPECTED_EOG_CHANNELS)
    arr = np.asarray(data_4ch_uv, dtype=np.float64)
    n_samples, n_ch = arr.shape

    rqc = raw_quality(arr, fs, ch_names, flat_s=flat_s, outlier_k=outlier_k)
    psd = welch_summary(arr, fs, ch_names)

    plateau_mask = np.zeros((n_samples, n_ch), dtype=bool)
    jump_mask = np.zeros((n_samples, n_ch), dtype=bool)
    deriv_mask = np.zeros((n_samples, n_ch), dtype=bool)
    raw_ivs = rqc["intervals"]
    if hasattr(raw_ivs, "to_dict"):
        intervals: list[dict[str, Any]] = list(raw_ivs.to_dict("records"))
    else:
        intervals = list(raw_ivs)

    for c, name in enumerate(ch_names):
        x = arr[:, c]
        pm, _ = detect_ceiling_plateaus(
            x, fs,
            min_duration_s=plateau_min_duration_s,
            min_abs_uv=plateau_min_abs_uv,
            max_deriv_uv_s=plateau_max_deriv_uv_s,
            max_window_std_uv=plateau_max_window_std_uv,
        )
        plateau_mask[:, c] = pm
        for s, e in valid_runs_from_mask(pm, 1):
            intervals.append({
                "channel": name,
                "start_sample": s,
                "end_sample_excl": e,
                "start_s": s / fs,
                "end_s_excl": e / fs,
                "duration_s": (e - s) / fs,
                "reason": "CEILING_PLATEAU",
                "severity": "hard",
            })

        jm, _ = detect_electrode_jumps(x, fs, jump_uv=jump_uv, dilation_s=deriv_spike_dilation_s)
        jump_mask[:, c] = jm
        for s, e in valid_runs_from_mask(jm, 1):
            intervals.append({
                "channel": name,
                "start_sample": s,
                "end_sample_excl": e,
                "start_s": s / fs,
                "end_s_excl": e / fs,
                "duration_s": (e - s) / fs,
                "reason": "ELECTRODE_JUMP",
                "severity": "review",
            })

        dm, _ = detect_derivative_spikes(
            x, fs, k=deriv_spike_k, min_abs_uv_per_s=deriv_spike_min_uv_s, dilation_s=deriv_spike_dilation_s
        )
        deriv_mask[:, c] = dm
        for s, e in valid_runs_from_mask(dm, 1):
            intervals.append({
                "channel": name,
                "start_sample": s,
                "end_sample_excl": e,
                "start_s": s / fs,
                "end_s_excl": e / fs,
                "duration_s": (e - s) / fs,
                "reason": "DERIVATIVE_SPIKE",
                "severity": "review",
            })

    # Normalize duration_s on raw_quality intervals too
    for iv in intervals:
        if "duration_s" not in iv:
            iv["duration_s"] = (iv["end_sample_excl"] - iv["start_sample"]) / fs

    hard_invalid_4ch = rqc["hard_invalid_mask"] | plateau_mask
    technical_artifact_4ch = hard_invalid_4ch | jump_mask | deriv_mask

    return {
        "raw_quality": rqc,
        "welch_psd": psd,
        "hard_invalid_4ch": hard_invalid_4ch,
        "plateau_4ch": plateau_mask,
        "jump_4ch": jump_mask,
        "deriv_spike_4ch": deriv_mask,
        "technical_artifact_4ch": technical_artifact_4ch,
        "intervals": intervals,
    }


def derive_bipolar_v2(
    data_4ch_uv: np.ndarray,
    invalid_4ch: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bipolar derivation on calibrated [hEOG_L, hEOG_R, vEOG_U, vEOG_D]:
    HEOG = hEOG_L - hEOG_R (col 0 - col 1)
    VEOG = vEOG_U - vEOG_D (col 2 - col 3)
    Propagates invalid parent samples to the derived bipolar channels.
    """
    arr = np.asarray(data_4ch_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected (samples, 4) array in [hEOG_L, hEOG_R, vEOG_U, vEOG_D] order, got {arr.shape}")
    if invalid_4ch is None:
        inv4 = ~np.isfinite(arr)
    else:
        inv4 = np.asarray(invalid_4ch, dtype=bool) | ~np.isfinite(arr)
        if inv4.shape != arr.shape:
            raise ValueError(f"invalid_4ch shape {inv4.shape} != data shape {arr.shape}")

    heog = arr[:, 0] - arr[:, 1]
    veog = arr[:, 2] - arr[:, 3]
    bipolar = np.column_stack([heog, veog]).astype(np.float64, copy=False)
    inv_bipolar = np.column_stack([inv4[:, 0] | inv4[:, 1], inv4[:, 2] | inv4[:, 3]])
    bipolar[inv_bipolar] = np.nan
    return bipolar, inv_bipolar


def estimate_causal_guard_length(
    sos: np.ndarray,
    fs: float,
    *,
    energy_fraction: float = 0.999,
    step_residual_fraction: float = 0.01,
) -> dict[str, Any]:
    """Quantify forward-only causal filter startup transient & impulse ringing duration."""
    # 1. Forward-only impulse response
    length = max(32768, int(round(fs * 60.0)))
    length = min(length, 262144)
    imp = np.zeros(length, dtype=np.float64)
    imp[0] = 1.0
    y_imp = sp_signal.sosfilt(sos, imp)
    e = y_imp ** 2
    total = float(np.sum(e))
    if total > 0.0:
        cum = np.cumsum(e)
        hits = np.flatnonzero(cum >= energy_fraction * total)
        imp_dur = int(hits[0]) + 1 if hits.size > 0 else length
    else:
        imp_dur = 0

    # 2. Forward-only unit-step settling time (with zero initial state)
    step = np.ones(length, dtype=np.float64)
    y_step = sp_signal.sosfilt(sos, step)
    idx_settle = np.flatnonzero(np.abs(y_step) >= step_residual_fraction)
    step_settle = int(idx_settle[-1]) + 1 if idx_settle.size > 0 else 0

    guard_samples = max(imp_dur, step_settle)
    return {
        "guard_samples": int(guard_samples),
        "guard_s": float(guard_samples / fs),
        "impulse_ringing_samples": int(imp_dur),
        "impulse_ringing_s": float(imp_dur / fs),
        "step_settle_samples": int(step_settle),
        "step_settle_s": float(step_settle / fs),
        "method": "causal_max(forward_99.9pct_impulse_duration, forward_1pct_step_settling)",
    }


def causal_filter_runs(
    bipolar_uv: np.ndarray,
    fs: float,
    sos: np.ndarray,
    *,
    invalid_mask: np.ndarray | None = None,
    guard_samples: int | None = None,
    zi_init_mode: str = "steady_step",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply causal forward-only scipy.signal.sosfilt per contiguous valid run.

    - Never uses future samples (zero filtfilt/sosfiltfilt).
    - Resets filter state at genuine recording boundaries and missing-data gaps.
    - Marks causal startup transients [s, min(e, s + guard_samples)) after each reset.
    """
    arr = np.asarray(bipolar_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (samples, 2) array, got {arr.shape}")
    n_samples, n_ch = arr.shape

    if invalid_mask is None:
        valid_ch = np.isfinite(arr)
    else:
        inv = np.asarray(invalid_mask, dtype=bool)
        if inv.ndim == 1:
            inv = np.column_stack([inv, inv])
        valid_ch = np.isfinite(arr) & ~inv

    if guard_samples is None:
        ginfo = estimate_causal_guard_length(sos, fs)
        g = ginfo["guard_samples"]
    else:
        g = int(guard_samples)
        ginfo = {"guard_samples": g, "guard_s": g / fs, "method": "supplied"}

    filtered = np.full_like(arr, np.nan, dtype=np.float64)
    startup_mask = np.ones((n_samples, n_ch), dtype=bool)
    zi_template = sp_signal.sosfilt_zi(sos)  # shape (n_sections, 2)

    block_reports: list[dict[str, Any]] = []
    for c in range(n_ch):
        runs = valid_runs_from_mask(valid_ch[:, c], min_len=1)
        for idx, (s, e) in enumerate(runs):
            seg = arr[s:e, c]
            if zi_init_mode == "steady_step":
                zi = zi_template * seg[0]
            else:
                zi = np.zeros_like(zi_template)
            y, _ = sp_signal.sosfilt(sos, seg, zi=zi)
            filtered[s:e, c] = y

            clean_s = min(e, s + g)
            if clean_s < e:
                startup_mask[clean_s:e, c] = False
            block_reports.append({
                "channel_idx": c,
                "block_id": idx,
                "start_sample": s,
                "end_sample_excl": e,
                "length_samples": e - s,
                "startup_end_sample_excl": clean_s,
                "has_settled_interior": bool(clean_s < e),
            })

    return filtered, startup_mask, {"guard": ginfo, "blocks": block_reports}


def causal_moving_rms(
    x_uv: np.ndarray,
    fs: float,
    *,
    window_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal trailing-window RMS:
    RMS[t] = sqrt(mean(x[t-W+1 : t+1]^2)) for contiguous valid runs of length >= W.
    Returns (rms, valid_rms_mask, insufficient_history_mask).
    """
    x = np.asarray(x_uv, dtype=np.float64)
    n = x.size
    win = max(2, int(round(window_s * fs)))
    rms = np.full(n, np.nan, dtype=np.float64)
    valid_rms = np.zeros(n, dtype=bool)
    insuff_mask = np.zeros(n, dtype=bool)

    fin = np.isfinite(x)
    runs = valid_runs_from_mask(fin, min_len=1)
    for s, e in runs:
        blen = e - s
        hist_end = min(e, s + win - 1)
        insuff_mask[s:hist_end] = True
        if blen < win:
            continue
        seg = x[s:e]
        cs2 = np.concatenate(([0.0], np.cumsum(seg ** 2)))
        # For index k in [win-1, blen-1], window is [k-win+1 : k+1] -> cs2[k+1] - cs2[k+1-win]
        mean_sq = (cs2[win:] - cs2[:-win]) / float(win)
        vals = np.sqrt(np.maximum(0.0, mean_sq))
        rms[s + win - 1 : e] = vals
        valid_rms[s + win - 1 : e] = True

    return rms, valid_rms, insuff_mask


def detect_causal_rms_bursts(
    x_uv: np.ndarray,
    fs: float,
    *,
    window_s: float = 1.0,
    k: float = 8.0,
    threshold_rms_uv: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Detect abnormal trailing RMS bursts using either a frozen training threshold or MAD."""
    rms, valid_rms, insuff_mask = causal_moving_rms(x_uv, fs, window_s=window_s)
    if not np.any(valid_rms):
        return np.zeros(x_uv.shape, dtype=bool), insuff_mask, {"available": False, "flagged_samples": 0}

    rv = rms[valid_rms]
    med = float(np.median(rv))
    sig = MAD_SCALE * float(np.median(np.abs(rv - med)))
    if threshold_rms_uv is None:
        if sig <= 0.0 or not math.isfinite(sig):
            return np.zeros(x_uv.shape, dtype=bool), insuff_mask, {"available": False, "flagged_samples": 0}
        thresh = med + float(k) * sig
        source = "local_mad"
    else:
        thresh = float(threshold_rms_uv)
        source = "frozen_subject_threshold"

    burst_mask = valid_rms & (rms > thresh)
    return burst_mask, insuff_mask, {
        "available": True,
        "window_s": float(window_s),
        "k": float(k),
        "threshold_source": source,
        "threshold_rms_uv": thresh,
        "median_rms_uv": med,
        "sigma_rms_uv": sig,
        "flagged_samples": int(burst_mask.sum()),
        "flagged_fraction": float(burst_mask.mean()),
    }


def causal_ringing_mask(
    pop_mask: np.ndarray,
    fs: float,
    ringing_s: float,
    *,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mark forward-only causal filter ringing [pop_s, pop_e + ringing_samples) without crossing gaps."""
    pm = np.asarray(pop_mask, dtype=bool)
    n = pm.size
    out = np.zeros(n, dtype=bool)
    ring_samp = max(1, int(round(ringing_s * fs)))
    val = np.ones(n, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)

    for s, e in valid_runs_from_mask(pm, 1):
        # Stop ringing propagation at next invalid gap
        end_target = min(n, e + ring_samp)
        # Clip at first invalid sample after s if any
        inv_after = np.flatnonzero(~val[s:end_target])
        if inv_after.size > 0:
            end_target = min(end_target, s + int(inv_after[0]))
        out[s:end_target] = True
    return out


def downsample_to_250hz_v2(
    filtered_uv: np.ndarray,
    native_hz: float,
    *,
    target_hz: float = 250.0,
    invalid_mask: np.ndarray | None = None,
    kaiser_beta: float = 5.0,
    project_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Downsample to 250 Hz using shared preprocessing/to_250hz.py if available."""
    _ensure_project_on_path(project_root)
    shared_available = False
    shared_note: str | None = None

    try:
        mod = importlib.import_module("preprocessing.to_250hz")
        fn = getattr(mod, "to_250hz", None) or getattr(mod, "resample_to_250hz", None)
        if callable(fn):
            shared_available = True
            rs_uv = np.asarray(fn(filtered_uv, fs=native_hz), dtype=np.float64)
            inv_250 = ~np.all(np.isfinite(rs_uv), axis=1)
            return rs_uv, inv_250, {
                "shared_resampler_available": True,
                "shared_resampler_status": "SHARED_RESAMPLER_USED",
                "shared_resampler_note": "Resampled via preprocessing.to_250hz",
                "native_hz": float(native_hz),
                "target_hz": float(target_hz),
                "n_out": int(rs_uv.shape[0]),
            }
        shared_note = "preprocessing.to_250hz found but callable missing"
    except ImportError as exc:
        shared_note = f"preprocessing.to_250hz unavailable ({exc})"

    rs_uv, inv_250, rs_info = resample_runs(
        filtered_uv, native_hz, target_hz, invalid_mask=invalid_mask, kaiser_beta=kaiser_beta
    )
    rs_info["shared_resampler_available"] = shared_available
    rs_info["shared_resampler_status"] = "BLOCKED_BY_MISSING_SHARED_UTILITY"
    rs_info["shared_resampler_note"] = shared_note
    rs_info["fallback_used"] = True
    return rs_uv, inv_250, rs_info
