"""Causal filters for EEG preprocessing v1 (scipy.signal.sosfilt only; no zero-phase filtering anywhere).

highpass_sos / band_sos     Butterworth designs from config.yaml
settling_samples            last sample where |step response| (high-pass) or |impulse-response tail| >= tolerance
causal_filter               sosfilt along time with the state started from the first sample (zi = sosfilt_zi * x[0])
causal_filter_runs          the same, NaN-aware: every contiguous finite run is filtered on its own, started from
                            its first sample; NaN stays NaN; returns a mask of each run's settling samples
"""
from __future__ import annotations

import numpy as np
import scipy.signal as ss


def highpass_sos(cfg: dict, fs: float) -> np.ndarray:
    hp = cfg["highpass"]
    return ss.butter(int(hp["order"]), float(hp["cutoff_hz"]), btype="highpass", fs=fs, output="sos")


def band_sos(spec: dict, fs: float) -> np.ndarray:
    kind = spec["kind"]
    if kind not in ("lowpass", "bandpass", "highpass"):
        raise ValueError(f"unknown band kind {kind!r}")
    return ss.butter(int(spec["order"]), spec["hz"], btype=kind, fs=fs, output="sos")


def settling_samples(sos: np.ndarray, fs: float, tol: float, search_s: float, response: str = "step") -> int:
    """Number of samples after which |response| stays below tol (relative to a unit step or unit impulse sum).

    step:     unit step from rest (zero state); high-pass output decays from 1 towards 0.
    impulse:  unit impulse from rest, normalised by the largest |value|; used for low/band-pass filters.
    """
    n = int(round(search_s * fs))
    x = np.ones(n) if response == "step" else np.r_[1.0, np.zeros(n - 1)]
    y = ss.sosfilt(sos, x)
    if response == "step":
        # Low-pass and band-pass step responses settle to their DC gain; high-pass to 0.
        dc = float(np.prod(sos[:, :3].sum(axis=1) / sos[:, 3:].sum(axis=1)))   # gain at z = 1
        dev = np.abs(y - dc)
    else:
        dev = np.abs(y) / np.max(np.abs(y))
    above = np.nonzero(dev >= tol)[0]
    settle = int(above[-1]) + 1 if above.size else 0
    if settle > n - int(fs):
        raise RuntimeError(f"settling not reached within {search_s} s")
    return settle


def causal_filter(x: np.ndarray, sos: np.ndarray, init: str = "first_sample") -> np.ndarray:
    """sosfilt along axis 0 of a finite (T,) or (T, C) array; state from the first sample or zero."""
    a = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("causal_filter: non-finite input (use causal_filter_runs)")
    if init == "zero":
        return ss.sosfilt(sos, a, axis=0)
    if init != "first_sample":
        raise ValueError(f"unknown init {init!r}")
    zi0 = ss.sosfilt_zi(sos)                                   # (n_sections, 2), steady state for a unit step
    zi = zi0[:, :, None] * a[0][None, None, :] if a.ndim == 2 else zi0 * a[0]
    y, _ = ss.sosfilt(sos, a, axis=0, zi=zi)
    return y


def finite_runs(valid: np.ndarray):
    """[(start, stop)] of contiguous True runs in a 1-D bool array (stop exclusive)."""
    v = np.asarray(valid, dtype=np.int8)
    d = np.diff(np.r_[0, v, 0])
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def causal_filter_runs(x: np.ndarray, sos: np.ndarray, settle: int, init: str = "first_sample"):
    """NaN-aware causal filter of a (T,) array: (y, settling_mask). Each finite run restarts the filter."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("causal_filter_runs expects a 1-D array")
    y = np.full(a.shape, np.nan)
    settling = np.zeros(a.shape, dtype=bool)
    for s0, s1 in finite_runs(np.isfinite(a)):
        y[s0:s1] = causal_filter(a[s0:s1], sos, init=init)
        settling[s0:min(s1, s0 + settle)] = True
    return y, settling
