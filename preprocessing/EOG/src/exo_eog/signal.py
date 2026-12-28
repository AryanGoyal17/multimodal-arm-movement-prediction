"""Signal processing primitives: bipolar derivation, SOS Butterworth filtering,
filter edge guard estimation, and global-clock anti-aliased polyphase resampling.

Implements P2.2, P3.1, P3.2, and P5.1 strictly in float64 microvolts.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
from scipy import signal as sp_signal


def valid_runs_from_mask(valid_mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Return half-open [start, end) runs where 1D boolean valid_mask is True."""
    m = np.asarray(valid_mask, dtype=bool)
    if m.ndim != 1 or m.size == 0 or not np.any(m):
        return []
    padded = np.concatenate(([False], m, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def derive_bipolar(
    data_4ch_uv: np.ndarray,
    invalid_4ch: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive bipolar EOG channels in float64 uV: HEOG = EOG1 - EOG4, VEOG = EOG2 - EOG3.

    Propagates invalid flags from either parent electrode to the derived channel.
    Does not assign anatomical left/right signs without calibration.
    """
    arr = np.asarray(data_4ch_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected (samples, 4) array in [EOG1, EOG2, EOG3, EOG4] order, got {arr.shape}")

    if invalid_4ch is None:
        inv4 = ~np.isfinite(arr)
    else:
        inv4 = np.asarray(invalid_4ch, dtype=bool) | ~np.isfinite(arr)
        if inv4.shape != arr.shape:
            raise ValueError(f"invalid_4ch shape {inv4.shape} != data shape {arr.shape}")

    heog = arr[:, 0] - arr[:, 3]
    veog = arr[:, 1] - arr[:, 2]
    bipolar = np.column_stack([heog, veog]).astype(np.float64, copy=False)

    inv_heog = inv4[:, 0] | inv4[:, 3]
    inv_veog = inv4[:, 1] | inv4[:, 2]
    inv_bipolar = np.column_stack([inv_heog, inv_veog])
    # Force non-finite wherever parent invalid mask propagates
    bipolar[inv_bipolar] = np.nan
    return bipolar, inv_bipolar


def design_sos(
    native_hz: float,
    *,
    order: int = 4,
    low_hz: float = 0.1,
    high_hz: float = 30.0,
    target_hz: float | None = 250.0,
) -> np.ndarray:
    """Design double-precision second-order sections Butterworth bandpass filter."""
    fs = float(native_hz)
    if fs <= 0 or not math.isfinite(fs):
        raise ValueError(f"Invalid native_hz: {native_hz}")
    nyq_limit = fs / 2.0 if target_hz is None else min(fs, float(target_hz)) / 2.0
    if not (0.0 < low_hz < high_hz < nyq_limit):
        raise ValueError(
            f"Require 0 < low_hz ({low_hz}) < high_hz ({high_hz}) < Nyquist limit ({nyq_limit} Hz)"
        )
    sos = sp_signal.butter(int(order), [float(low_hz), float(high_hz)], btype="bandpass", fs=fs, output="sos")
    return np.asarray(sos, dtype=np.float64)


def sos_double_pass_response(sos: np.ndarray, freqs_hz: np.ndarray, fs: float) -> np.ndarray:
    """Evaluate exact forward-backward amplitude gain |H(f)|^2 at explicit frequencies."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    _, h = sp_signal.sosfreqz(sos, worN=freqs, fs=float(fs))
    return (np.abs(h) ** 2).astype(np.float64)


def _impulse_guard_radius(
    sos: np.ndarray,
    padtype: str | None,
    energy_fraction: float = 0.999,
    init_len: int = 16384,
    max_len: int = 524288,
) -> tuple[int, int]:
    """Smallest symmetric radius enclosing >= energy_fraction of filtered centered impulse energy."""
    length = init_len
    prev_radius = -1
    radius = 0
    while length <= max_len:
        x = np.zeros(length, dtype=np.float64)
        center = length // 2
        x[center] = 1.0
        y = sp_signal.sosfiltfilt(sos, x, padtype=padtype)
        e = y ** 2
        total = float(np.sum(e))
        if total <= 0.0:
            radius = 0
            break
        # Vectorized symmetric energy accumulation around center
        max_r = min(center, length - 1 - center)
        sym = e[center - 1 : center - max_r - 1 : -1] + e[center + 1 : center + max_r + 1]
        cum = np.concatenate(([e[center]], e[center] + np.cumsum(sym)))
        hits = np.flatnonzero(cum >= energy_fraction * total)
        radius = int(hits[0]) if hits.size > 0 else max_r
        if prev_radius >= 0 and abs(radius - prev_radius) <= 1:
            break
        prev_radius = radius
        length *= 2
    return radius, length


def _step_settle_samples(
    sos: np.ndarray,
    padtype: str | None,
    fs: float,
    residual_fraction: float = 0.01,
) -> int:
    """Samples after a unit step (away from outer edges) until residual stays < residual_fraction."""
    # Scale array length with lowest pole period so outer edges do not interfere
    length = max(32768, int(round(fs * 60.0)))
    # Keep runtime practical for high fs while covering multiple 0.1 Hz cycles
    length = min(length, 262144)
    center = length // 2
    step = np.zeros(length, dtype=np.float64)
    step[center:] = 1.0
    y = sp_signal.sosfiltfilt(sos, step, padtype=padtype)
    # Ignore outermost 10% on each end to isolate step transient from array boundaries
    outer = max(100, length // 10)
    idx_left = np.flatnonzero(np.abs(y[outer:center]) >= residual_fraction)
    idx_right = np.flatnonzero(np.abs(y[center : length - outer]) >= residual_fraction)
    r_left = int(center - (outer + idx_left[0])) if idx_left.size > 0 else 0
    r_right = int(idx_right[-1]) if idx_right.size > 0 else 0
    return max(r_left, r_right)


def estimate_guard_length(
    sos: np.ndarray,
    fs: float,
    *,
    padtype: str | None = "odd",
    energy_fraction: float = 0.999,
    step_residual_fraction: float = 0.01,
) -> dict[str, Any]:
    """Quantify zero-phase filter edge guard as max(99.9% impulse radius, 1% step settling time)."""
    imp_radius, imp_len = _impulse_guard_radius(sos, padtype=padtype, energy_fraction=energy_fraction)
    step_settle = _step_settle_samples(sos, padtype=padtype, fs=fs, residual_fraction=step_residual_fraction)
    guard_samples = max(imp_radius, step_settle)
    return {
        "guard_samples": int(guard_samples),
        "guard_s": float(guard_samples / fs),
        "impulse_radius_samples": int(imp_radius),
        "impulse_radius_s": float(imp_radius / fs),
        "impulse_array_len": int(imp_len),
        "impulse_energy_fraction": float(energy_fraction),
        "step_settle_samples": int(step_settle),
        "step_settle_s": float(step_settle / fs),
        "step_residual_fraction": float(step_residual_fraction),
        "method": "max(symmetric_99.9pct_impulse_radius, 1pct_unit_step_settling)",
    }


def filter_runs(
    bipolar_uv: np.ndarray,
    fs: float,
    sos: np.ndarray,
    *,
    invalid_mask: np.ndarray | None = None,
    padtype: str | None = "odd",
    guard_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply zero-phase SOS bandpass filter independently per valid uninterrupted block.

    Never filters across NaNs, acquisition gaps, or file boundaries.
    Returns (filtered_uv, guard_mask, info).
    """
    arr = np.asarray(bipolar_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (samples, 2) array, got {arr.shape}")
    n_samples, _ = arr.shape

    if invalid_mask is None:
        valid_any = np.all(np.isfinite(arr), axis=1)
    else:
        inv = np.asarray(invalid_mask, dtype=bool)
        if inv.ndim == 2:
            valid_any = np.all(np.isfinite(arr), axis=1) & ~np.any(inv, axis=1)
        else:
            valid_any = np.all(np.isfinite(arr), axis=1) & ~inv

    # Minimum required length by scipy.signal.sosfiltfilt is 3 * (2 * n_sections + 1 - min(zeros))
    n_sections = sos.shape[0]
    padlen = 3 * (2 * n_sections + 1)

    if guard_samples is None:
        guard_info = estimate_guard_length(sos, fs, padtype=padtype)
        g = guard_info["guard_samples"]
    else:
        g = int(guard_samples)
        guard_info = {"guard_samples": g, "guard_s": g / fs, "method": "supplied"}

    filtered = np.full_like(arr, np.nan, dtype=np.float64)
    guard_mask = np.ones(n_samples, dtype=bool)  # True where sample is invalid OR inside edge guard

    runs = valid_runs_from_mask(valid_any, min_len=1)
    block_reports: list[dict[str, Any]] = []
    short_no_filter = 0
    short_no_clean = 0

    for idx, (s, e) in enumerate(runs):
        blen = e - s
        if blen <= padlen:
            short_no_filter += 1
            block_reports.append(
                {
                    "block_id": idx,
                    "start_sample": s,
                    "end_sample_excl": e,
                    "length_samples": blen,
                    "status": "SHORT_BLOCK_NO_FILTER",
                    "has_clean_interior": False,
                }
            )
            continue

        seg = arr[s:e, :]
        y = sp_signal.sosfiltfilt(sos, seg, axis=0, padtype=padtype)
        filtered[s:e, :] = y

        # Mark edge guard zones inside the block
        clean_s = s + g
        clean_e = e - g
        has_clean = clean_s < clean_e
        if has_clean:
            guard_mask[clean_s:clean_e] = False
        else:
            short_no_clean += 1
            # Entire block remains guard-flagged (conservative)

        block_reports.append(
            {
                "block_id": idx,
                "start_sample": s,
                "end_sample_excl": e,
                "length_samples": blen,
                "status": "OK" if has_clean else "SHORT_BLOCK_NO_CLEAN_INTERIOR",
                "has_clean_interior": bool(has_clean),
                "clean_start_sample": int(clean_s) if has_clean else None,
                "clean_end_sample_excl": int(clean_e) if has_clean else None,
            }
        )

    info = {
        "n_blocks": len(runs),
        "short_blocks_no_filter": short_no_filter,
        "short_blocks_no_clean_interior": short_no_clean,
        "padlen_samples": int(padlen),
        "guard": guard_info,
        "blocks": block_reports,
    }
    return filtered, guard_mask, info


def resample_ratio(native_hz: float, target_hz: float) -> tuple[int, int]:
    """Reduce target_hz / native_hz to coprime integer (up, down) factors."""
    if native_hz <= 0 or target_hz <= 0:
        raise ValueError(f"Sample rates must be positive, got native={native_hz}, target={target_hz}")
    if native_hz < target_hz:
        raise ValueError(
            f"Native rate ({native_hz} Hz) is lower than target rate ({target_hz} Hz); upsampling is blocked pending review."
        )
    frac = Fraction(float(target_hz) / float(native_hz)).limit_denominator(10000)
    return int(frac.numerator), int(frac.denominator)


def resample_runs(
    filtered_uv: np.ndarray,
    native_hz: float,
    target_hz: float = 250.0,
    *,
    invalid_mask: np.ndarray | None = None,
    kaiser_beta: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Anti-aliased polyphase resampling per valid block aligned to the global target grid.

    Never joins across gaps. Preserves global sample clock:
      output_length = floor(n_native * up / down) (or exact n_native when native_hz == target_hz)
      For a block starting at s not divisible by down (when up==1), aligns forward to next
      shared grid point and logs trimmed leading/trailing samples.
    """
    arr = np.asarray(filtered_uv, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (samples, channels), got {arr.shape}")
    n_native, n_ch = arr.shape
    up, down = resample_ratio(native_hz, target_hz)

    if invalid_mask is None:
        valid_any = np.all(np.isfinite(arr), axis=1)
    else:
        inv = np.asarray(invalid_mask, dtype=bool)
        if inv.ndim == 2:
            valid_any = np.all(np.isfinite(arr), axis=1) & ~np.any(inv, axis=1)
        else:
            valid_any = np.all(np.isfinite(arr), axis=1) & ~inv

    # Exact identity shortcut at verified 250 Hz
    if up == 1 and down == 1:
        out = arr.copy()
        out[~valid_any, :] = np.nan
        out_invalid = ~valid_any
        return out, out_invalid, {
            "mode": "identity",
            "up": 1,
            "down": 1,
            "native_hz": float(native_hz),
            "target_hz": float(target_hz),
            "kaiser_beta": float(kaiser_beta),
            "n_blocks": len(valid_runs_from_mask(valid_any, 1)),
            "blocks": [],
        }

    # Global output grid length: integer ceil/floor consistent with exact duration
    n_out = int(math.floor(n_native * up / down))
    out = np.full((n_out, n_ch), np.nan, dtype=np.float64)
    out_invalid = np.ones(n_out, dtype=bool)

    runs = valid_runs_from_mask(valid_any, min_len=1)
    block_logs: list[dict[str, Any]] = []

    for idx, (s, e) in enumerate(runs):
        # Align block start forward to next shared integer grid point on native clock
        if up == 1:
            aligned_s = int(math.ceil(s / down) * down)
            aligned_e = int(math.floor(e / down) * down)
            trim_head = aligned_s - s
            trim_tail = e - aligned_e
            out_s = aligned_s // down
            out_e = aligned_e // down
        else:
            # General rational case: align to multiples of down
            aligned_s = int(math.ceil(s / down) * down)
            aligned_e = int(math.floor(e / down) * down)
            trim_head = aligned_s - s
            trim_tail = e - aligned_e
            out_s = (aligned_s // down) * up
            out_e = (aligned_e // down) * up

        if aligned_e <= aligned_s or out_s >= n_out:
            block_logs.append(
                {
                    "block_id": idx,
                    "native_start": s,
                    "native_end_excl": e,
                    "aligned_start": aligned_s,
                    "aligned_end_excl": aligned_e,
                    "trim_head_samples": trim_head,
                    "trim_tail_samples": trim_tail,
                    "status": "SKIPPED_TOO_SHORT_AFTER_ALIGNMENT",
                }
            )
            continue

        seg = arr[aligned_s:aligned_e, :]
        rs = sp_signal.resample_poly(seg, up=up, down=down, axis=0, window=("kaiser", float(kaiser_beta)))
        expected_len = out_e - out_s
        rs = rs[:expected_len, :]
        actual_e = min(n_out, out_s + rs.shape[0])
        out[out_s:actual_e, :] = rs[: actual_e - out_s, :]
        out_invalid[out_s:actual_e] = False

        # If head was trimmed, mark the aligned boundary sample explicitly for visibility
        block_logs.append(
            {
                "block_id": idx,
                "native_start": s,
                "native_end_excl": e,
                "aligned_start": aligned_s,
                "aligned_end_excl": aligned_e,
                "trim_head_samples": trim_head,
                "trim_tail_samples": trim_tail,
                "out_start": out_s,
                "out_end_excl": actual_e,
                "status": "OK",
            }
        )

    return out, out_invalid, {
        "mode": "resample_poly",
        "up": up,
        "down": down,
        "native_hz": float(native_hz),
        "target_hz": float(target_hz),
        "kaiser_beta": float(kaiser_beta),
        "n_native": n_native,
        "n_out": n_out,
        "n_blocks": len(runs),
        "blocks": block_logs,
    }
