"""Step 6: eye-removal weights (learned per subject; never applied to the saved EEG).

    H, V, available, settling = eye_signals(cfg, rid, n_samples)      # from the EOG cache, 250 Hz, high-passed
    clean, available = apply_eye_removal(eeg61, H, V, weights)        # weights: (3, 61) rows intercept, H, V

EOG: tools/load_data.load_recording (float64 uV, NaN where missing) -> to_250hz -> the EEG's 0.1 Hz high-pass,
started from the first sample of every contiguous valid run (NaN-aware) -> H = hEOG_L - hEOG_R, V = vEOG_U - vEOG_D.
Missing EOG is never filled: H/V are NaN there, and apply_eye_removal returns NaN with available = False.

Fit: least squares y_c = a_c + bH_c H + bV_c V for each of the 61 channels, from accumulated cross-products of
Z = [1, H, V, y_0..y_60] over the included samples (settling, spike windows and missing EOG excluded), sessions 1-2
pooled. The intercept only absorbs offsets during the fit; apply_eye_removal subtracts bH H + bV V.
"""
from __future__ import annotations

import numpy as np

import eeg_io
import filters
from load_data import load_recording
from to_250hz import to_250hz


def load_eog_250(cfg: dict, rid: str, n_samples: int):
    """EOG of a recording at 250 Hz (T, 4), float64 uV, NaN where missing; plus provenance info."""
    eeg_io.assert_allowed(cfg, rid)
    rec = load_recording(eeg_io.eog_dir(cfg, rid))
    if list(rec.channels) != list(cfg["input"]["eog_channels"]):
        raise eeg_io.InputError(f"{rid}: EOG channels {rec.channels}")
    if float(rec.fs) != float(cfg["input"]["fs_eog"]):
        raise eeg_io.InputError(f"{rid}: EOG fs {rec.fs}")
    e250 = to_250hz(rec.signal, fs_in=rec.fs)
    if e250.shape[0] != n_samples:
        raise eeg_io.InputError(f"{rid}: EOG at 250 Hz has {e250.shape[0]} samples, EEG has {n_samples}")
    info = {"eog_signal_sha256": rec.info["files_sha256"]["signal.npy"],
            "eog_missing_samples_2500": [int((~rec.valid[:, c]).sum()) for c in range(rec.valid.shape[1])],
            "eog_missing_samples_250": [int(np.isnan(e250[:, c]).sum()) for c in range(e250.shape[1])]}
    return e250, info


def hv_from_250(e250: np.ndarray, sos: np.ndarray, settle: int):
    """High-pass every EOG channel (NaN-aware, started from each run's first sample); H, V, available, settling."""
    hp = np.empty_like(e250)
    sett = np.zeros(e250.shape, dtype=bool)
    for c in range(e250.shape[1]):
        hp[:, c], sett[:, c] = filters.causal_filter_runs(e250[:, c], sos, settle)
    H = hp[:, 0] - hp[:, 1]
    V = hp[:, 2] - hp[:, 3]
    available = np.isfinite(H) & np.isfinite(V)
    return H, V, available, sett.any(axis=1)


def eye_signals(cfg: dict, rid: str, n_samples: int, sos: np.ndarray, settle: int):
    """H, V, available, settling (all length n_samples at 250 Hz) for a recording, from the EOG cache."""
    e250, _ = load_eog_250(cfg, rid, n_samples)
    return hv_from_250(e250, sos, settle)


def apply_eye_removal(eeg61: np.ndarray, H: np.ndarray, V: np.ndarray, weights: np.ndarray):
    """(clean, eye_clean_available). clean = eeg - bH*H - bV*V; NaN wherever H or V is missing."""
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (3, eeg61.shape[1]) or H.shape != (eeg61.shape[0],) or V.shape != H.shape:
        raise ValueError("apply_eye_removal: shape mismatch")
    available = np.isfinite(H) & np.isfinite(V)
    clean = eeg61 - H[:, None] * w[1][None, :] - V[:, None] * w[2][None, :]
    clean[~available] = np.nan
    return clean, available


# ------------------------------------------------------------------------------------------------ cross-products
def gram(H: np.ndarray, V: np.ndarray, Y: np.ndarray, include: np.ndarray, chunk: int = 131072) -> np.ndarray:
    """Z.T @ Z over the included samples, Z = [1, H, V, Y]; built and accumulated in fixed chunks
    (deterministic, bounded memory)."""
    k = 3 + Y.shape[1]
    G = np.zeros((k, k))
    idx = np.nonzero(include)[0]
    for s in range(0, idx.size, chunk):
        ii = idx[s: s + chunk]
        blk = np.empty((ii.size, k))
        blk[:, 0] = 1.0
        blk[:, 1] = H[ii]
        blk[:, 2] = V[ii]
        blk[:, 3:] = Y[ii]
        G += blk.T @ blk
    return G


def solve_weights(G: np.ndarray) -> np.ndarray:
    """(3, n_y) least-squares weights [intercept; H; V] from G over Z = [1, H, V, y...]."""
    A, B = G[:3, :3], G[:3, 3:]
    if np.linalg.cond(A) > 1e12:
        raise ValueError("eye regression is ill-conditioned (H and V nearly collinear or missing)")
    return np.linalg.solve(A, B)


def _cov(G: np.ndarray) -> np.ndarray:
    n = G[0, 0]
    m = G[0] / n
    return G / n - np.outer(m, m)


def evaluate(G_test: np.ndarray, w: np.ndarray, chans: list) -> dict:
    """corr with V/H before/after and variance for channels (indices into y) of a test Gram over [1,H,V,y...]."""
    S = _cov(G_test)
    out = {}
    for c in chans:
        yi = 3 + c
        wv = np.zeros(S.shape[0])
        wv[yi], wv[1], wv[2] = 1.0, -w[1, c], -w[2, c]
        va_b, va_a = S[yi, yi], wv @ S @ wv
        out[c] = {"r_V_before": S[yi, 2] / np.sqrt(S[yi, yi] * S[2, 2]),
                  "r_V_after": (wv @ S[:, 2]) / np.sqrt(va_a * S[2, 2]),
                  "r_H_before": S[yi, 1] / np.sqrt(S[yi, yi] * S[1, 1]),
                  "r_H_after": (wv @ S[:, 1]) / np.sqrt(va_a * S[1, 1]),
                  "var_removed_pct": 100.0 * (1.0 - va_a / va_b)}
    return out


def band_variance_removed(Gb: np.ndarray, wH: np.ndarray, wV: np.ndarray) -> np.ndarray:
    """Gb over [1, Hb, Vb, yb_0..]; weights for those y; returns % variance removed per y."""
    S = _cov(Gb)
    out = []
    for j in range(wH.size):
        yi = 3 + j
        wv = np.zeros(S.shape[0])
        wv[yi], wv[1], wv[2] = 1.0, -wH[j], -wV[j]
        out.append(100.0 * (1.0 - (wv @ S @ wv) / S[yi, yi]))
    return np.array(out)
