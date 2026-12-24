"""Step 3: mark huge spikes (the signal is never changed).

Windows: non-overlapping, window_s long, from sample 0; the last window may be partial (it is masked like the
others but never used in statistics). Per window and channel: log10 of the peak-to-peak value (floored).
Limit per subject and channel: median + k * mad_to_sd * MAD of log-ptp over the usable windows of the subject's
settings recordings (sessions 1-2 pooled). A window/channel cell is flagged when log-ptp > limit.
"""
from __future__ import annotations

import numpy as np


def window_length(cfg: dict, fs: float) -> int:
    w = cfg["spikes"]["window_s"] * fs
    if abs(w - round(w)) > 1e-9:
        raise ValueError("spike window is not a whole number of samples")
    return int(round(w))


def n_windows(T: int, win: int) -> int:
    return -(-T // win)


def window_stats(x: np.ndarray, win: int, floor: float):
    """(log10 ptp, SD) per window and channel, shape (n_windows, C); the last window may be partial."""
    T, C = x.shape
    nf = T // win
    nw = n_windows(T, win)
    logptp = np.empty((nw, C))
    sd = np.empty((nw, C))
    xw = x[: nf * win].reshape(nf, win, C)
    logptp[:nf] = np.log10(np.maximum(xw.max(axis=1) - xw.min(axis=1), floor))
    sd[:nf] = xw.std(axis=1)
    if nw > nf:
        tail = x[nf * win:]
        logptp[nf] = np.log10(np.maximum(tail.max(axis=0) - tail.min(axis=0), floor))
        sd[nf] = tail.std(axis=0)
    return logptp, sd


def usable_windows(T: int, win: int, settle: int, kept: tuple | None) -> np.ndarray:
    """Windows usable for statistics: full length, not overlapping [0, settle), inside the KEPT segment."""
    nw = n_windows(T, win)
    start = np.arange(nw, dtype=np.int64) * win
    stop = start + win                                   # exclusive
    ok = (stop <= T) & (start >= settle)
    if kept is not None:
        k0, k1 = kept
        ok &= (start >= k0) & (stop <= k1)
    return ok


def limits(logptp_usable: np.ndarray, k: float, mad_to_sd: float):
    """median, MAD and limit per channel from pooled usable windows (n, C)."""
    if logptp_usable.shape[0] == 0:
        raise ValueError("no usable windows for spike limits")
    med = np.median(logptp_usable, axis=0)
    mad = np.median(np.abs(logptp_usable - med), axis=0)
    if np.any(mad <= 0):
        raise ValueError("MAD of log peak-to-peak is zero for some channel")
    return med, mad, med + k * mad_to_sd * mad


def windows_overlapping(start: int, stop: int, win: int, nw: int):
    """Window index range [w0, w1) overlapping samples [start, stop) (clipped to the recording)."""
    if stop <= start:
        return 0, 0
    w0 = max(start // win, 0)
    w1 = min((stop - 1) // win + 1, nw)
    return (w0, w1) if w1 > w0 else (0, 0)


def trial_flags(cues: np.ndarray, mask: np.ndarray, good: np.ndarray, win: int, fs: float, period_s):
    """Per trial: (any flagged good channel in a window overlapping the period, number of such channels)."""
    nw = mask.shape[0]
    a, b = (int(round(p * fs)) for p in period_s)
    flag = np.zeros(cues.size, dtype=bool)
    nch = np.zeros(cues.size, dtype=np.int64)
    mg = mask[:, good]
    for i, c in enumerate(cues):
        w0, w1 = windows_overlapping(int(c) + a, int(c) + b, win, nw)
        if w1 > w0:
            n = int(mg[w0:w1].any(axis=0).sum())
            nch[i] = n
            flag[i] = n > 0
    return flag, nch
