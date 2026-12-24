"""EEG preprocessing v1, stage 2 Part B: compare eye-removal methods on sessions 1-2 (all subjects).

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\eye_compare.py run [--subjects 1 2 ...]
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\eye_compare.py summarize

Session 3 is never opened: config part_b.forbidden_sessions makes eeg_io refuse its recording ids before touching
the disk, the audit hook refuses to open any of its files, and at the end every data file opened is checked
(asserted; the run fails otherwise). Nothing is saved except the comparison results: no eye weights, no cleaned EEG.

Inputs: Part A outputs of sessions 1-2 (eeg.npy after steps 1-5, spike_mask.npy, subject settings; every file's
sha256 checked first) and the EOG cache: H = hEOG_L - hEOG_R, V = vEOG_U - vEOG_D as in stage 1
(eye.load_eog_250 + eye.hv_from_250). Regressors x = [1, H, V]; only the H and V terms are subtracted.

Methods
  none    no removal
  A       fixed weights, one set for all frequencies (stage 1 method): least squares on the other session
  B       fixed weights per band: EEG and EOG filtered first with the same causal band filter (slow: Butterworth
          low-pass 3 Hz; rhythm: 8-30 Hz band-pass; config eye.bands), least squares per band on the other session
  C_<N>s  running weights, as A, updated by recursive least squares (memory N s)
  D_<N>s  running weights, as B, per band
Fixed weights are fitted on the stage 1 sample set (usable windows: KEPT segment, after the high-pass settling;
no spike window, EOG present and settled; for B also after the band filter's settling).

Running weights (C, D), for every recording separately (reset at each recording; the recording order is unknown):
  - start: the other session's fixed weights W0 (A or B) with information matrix R0 = N x the other session's
    second-moment matrix of x (as if the recursion had run on N samples of the other session);
  - recursion over the update samples only: R <- lam R + x x', r <- lam r + x y', lam = 1 - 1/N,
    N = memory_s x fs; W = R^-1 r. This is exactly recursive least squares with exponential forgetting
    (P = R^-1); it is computed in its information form with a first-order recursive filter (scipy lfilter, exact)
    because a sample-by-sample Python loop is too slow;
  - no update during spike windows (any good channel), the high-pass settling time, the EOG settling time after
    every EOG gap, the band filter's settling time (D) or missing EOG; no labels are used;
  - causality: spike windows are known only when their 1 s window has ended, so the weights used inside window w
    are those after all update samples of windows < w (they change at window boundaries). The output at time t
    therefore uses only weights learned from samples before t (tested: full recording vs its first 60 %).
Evaluation: learn on session 1, test on session 2, and the reverse (cross-session); the in-sample variant (start
or fit on the test session itself) is reported separately and is never evidence. Test samples = the fixed-weight
sample set of the test session, minus the band filter's settling. Metrics per band (slow, 8-30 Hz):
  1-2  mean |r| of the cleaned EEG with V and with H (both in the same band), frontal channels and C3/Cz/C4
  3    % variance removed at C3/Cz/C4 (mean over the three channels; per subject, mean of the two directions)
  4    Fp1 blink amplitude left: peak-to-peak of the blink-locked average (blinks: V peaks, prominence >=
       part_b.blink.prominence_uv), after / before x 100
  5    signal safety (slow band): a known slow wave (part_b.safety_wave) is added at C3 at every cue in both
       sessions (the training session too); % of its cue-locked amplitude that survives = projection of the
       average surviving wave on the average added wave. Computed exactly through linearity: every method is
       linear in the EEG for fixed EOG, so the output for (EEG + wave) minus the output for EEG equals the method
       applied to the wave alone, which is what is computed (wave channel = a 11th target channel).
Per subject: mean of the two directions. Reported: median and worst subject over all subjects, and sub03.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_io  # noqa: E402
import eye  # noqa: E402
import filters  # noqa: E402
import pipeline  # noqa: E402
import spikes  # noqa: E402
import stage2  # noqa: E402

IU = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


# ------------------------------------------------------------------------------------------------ setup
class PartB:
    def __init__(self):
        _, self.cfg_a, self.cfg = stage2.load_configs()
        pb = self.cfg["part_b"]
        self.pb = pb
        self.forbidden = set(pb["forbidden_sessions"])
        eeg_io.install_session_guard(self.cfg)                   # audit hook: forbidden = part_b.forbidden_sessions
        if eeg_io._GUARD["forbidden"] != frozenset(self.forbidden):
            raise RuntimeError("session guard not set to part_b.forbidden_sessions")
        self.s2a = stage2.Stage2(self.cfg_a)                     # Part A outputs and settings (config hash check)
        self.ctx = self.s2a.ctx
        self.config_hash = eeg_io.config_hash(self.cfg)
        self.sessions = sorted(pb["sessions"])
        ctx, ey = self.ctx, self.cfg["eye"]
        self.fr = list(ey["frontal_channels"])
        self.vc = list(ey["variance_channels"])
        self.eval_ch = self.fr + self.vc                         # 10 evaluated channels, then the wave channel
        self.sel = [ctx.channels61.index(c) for c in self.eval_ch]
        self.k = len(self.eval_ch) + 1
        self.i_fp1 = self.eval_ch.index(pb["blink"]["channel"])
        self.i_central = [self.eval_ch.index(c) for c in self.vc]
        self.i_frontal = [self.eval_ch.index(c) for c in self.fr]
        sw = pb["safety_wave"]
        if sw["channel"] not in self.vc or sw["shape"] != "hann":
            raise eeg_io.InputError("safety_wave: channel must be one of the variance channels, shape hann")
        L = int(round(sw["duration_s"] * ctx.fs))
        self.wave_kernel = sw["polarity"] * sw["amplitude_uv"] * np.hanning(L)
        self.wave_start = int(round(sw["start_s"] * ctx.fs))
        self.wave_off = np.arange(int(round(sw["epoch_s"][0] * ctx.fs)), int(round(sw["epoch_s"][1] * ctx.fs)))
        bl = pb["blink"]
        self.blink_off = np.arange(int(round(bl["epoch_s"][0] * ctx.fs)), int(round(bl["epoch_s"][1] * ctx.fs)))
        self.memories = [float(m) for m in pb["running"]["memory_s"]]
        if pb["running"]["prior_samples"] != "memory":
            raise eeg_io.InputError("part_b.running.prior_samples: only 'memory' is implemented")
        self.bands = list(ctx.band_sos)
        self.methods = ["none", "A", "B"] + [f"C_{int(m)}s" for m in self.memories] + \
                       [f"D_{int(m)}s" for m in self.memories]
        if sorted(pb["selection"]["simplicity_order"]) != sorted(self.methods):
            raise eeg_io.InputError("selection.simplicity_order must list every method once")
        self.results = eeg_io.ROOT / pb["results"]

    def assert_no_forbidden_opened(self, opened) -> dict:
        ses = stage2.sessions_of_paths(opened)
        bad = {s: n for s, n in ses.items() if s in self.forbidden}
        if bad:
            raise RuntimeError(f"Part B opened files of forbidden sessions: {bad}")
        return ses


# ------------------------------------------------------------------------------------------------ signals
def wave_signal(pb: PartB, T: int, cues: np.ndarray) -> np.ndarray:
    s = np.zeros(T)
    L = pb.wave_kernel.size
    for c in cues:
        a = int(c) + pb.wave_start
        lo, hi = max(a, 0), min(a + L, T)
        if hi > lo:
            s[lo:hi] += pb.wave_kernel[lo - a: hi - a]
    return s


def eog_part(pb: PartB, e250: np.ndarray) -> dict:
    """H, V (stage 1), availability, settling, band versions and blink peaks, from the EOG at 250 Hz."""
    ctx = pb.ctx
    H, V, avail, esett = eye.hv_from_250(e250, ctx.sos, ctx.settle)
    T = H.size
    runs = filters.finite_runs(avail)
    bands = {}
    for b, sos in ctx.band_sos.items():
        sb = ctx.band_settle[b]
        Hb, hs = filters.causal_filter_runs(H, sos, sb, init="zero")
        Vb, vs = filters.causal_filter_runs(V, sos, sb, init="zero")
        as_ = np.zeros(T, dtype=bool)
        for s0, s1 in runs:
            as_[s0:min(s1, s0 + sb)] = True
        bands[b] = {"H": Hb, "V": Vb, "settle": hs | vs | as_}
    bl = pb.pb["blink"]
    peaks = []
    for s0, s1 in filters.finite_runs(np.isfinite(V)):
        p, _ = ss.find_peaks(V[s0:s1], prominence=bl["prominence_uv"],
                             distance=max(1, int(round(bl["min_distance_s"] * ctx.fs))))
        peaks.append(p + s0)
    return {"H": H, "V": V, "avail": avail, "esett": esett, "runs": runs, "bands": bands,
            "peaks": np.concatenate(peaks) if peaks else np.zeros(0, dtype=np.int64)}


def masks(pb: PartB, T: int, spike_mask: np.ndarray, good: np.ndarray, usable_w: np.ndarray, ep: dict) -> dict:
    ctx = pb.ctx
    wf = np.repeat(spike_mask[:, good].any(axis=1), ctx.win)[:T]
    us = np.repeat(usable_w, ctx.win)[:T]
    post = np.arange(T) >= ctx.settle
    upd = post & ~wf & ep["avail"] & ~ep["esett"]               # running-weight updates (no labels)
    train = upd & us                                            # = stage 1 eye-fit samples
    m = {"train": train, "upd": upd, "eval": {}, "upd_b": {}, "fin": {}}
    for b, d in ep["bands"].items():
        m["eval"][b] = train & ~d["settle"]
        m["upd_b"][b] = upd & ~d["settle"]
        m["fin"][b] = post & ep["avail"] & ~ep["esett"] & ~d["settle"]
    return m


def eeg_part(pb: PartB, Ysel: np.ndarray, cues: np.ndarray):
    T = Ysel.shape[0]
    Y = np.empty((T, pb.k))
    Y[:, :-1] = Ysel
    Y[:, -1] = wave_signal(pb, T, cues)
    Yb = {b: filters.causal_filter(Y, sos, init="zero") for b, sos in pb.ctx.band_sos.items()}
    return Y, Yb


# ------------------------------------------------------------------------------------------------ running weights
def rls_run(X: np.ndarray, Y: np.ndarray, U: np.ndarray, R0: np.ndarray, W0: np.ndarray, lam: float, win: int):
    """Recursive least squares with exponential forgetting, information form, readout at window boundaries.

    X (T, 3) regressors [1, H, V] (NaN allowed where U is False); Y (T, k) targets; U (T,) update samples;
    R0 (3, 3) starting information matrix; W0 (3, k) starting weights; lam forgetting factor; win window length.
    Recursion over the update samples i: R_i = lam R_{i-1} + x_i x_i', r_i = lam r_{i-1} + x_i y_i' (R_-1 = R0,
    r_-1 = R0 W0), W_i = R_i^-1 r_i. Inside window w the weights after the last update sample before w*win are
    used. Returns E (T, k) = Y - H W_H - V W_V (NaN where H or V is NaN) and the weights per window (nw, 3, k).
    """
    T, k = Y.shape
    nw = -(-T // win)
    idx = np.flatnonzero(U)
    n = idx.size
    cum = np.zeros(T + 1, dtype=np.int64)
    np.cumsum(U, out=cum[1:])
    sel = cum[np.arange(nw) * win] - 1                          # last update sample before each window start
    has = sel >= 0
    a = np.array([1.0, -lam])

    def recur(P, init):
        out = np.repeat(init[None, :], nw, axis=0)
        if n and has.any():
            S, _ = ss.lfilter([1.0], a, P, axis=0, zi=(lam * init)[None, :])
            out[has] = S[sel[has]]
        return out

    Xs = X[idx]
    P = np.stack([Xs[:, i] * Xs[:, j] for i, j in IU], axis=1) if n else np.zeros((0, 6))
    Rv = recur(P, np.array([R0[i, j] for i, j in IU]))
    R = np.empty((nw, 3, 3))
    for c, (i, j) in enumerate(IU):
        R[:, i, j] = Rv[:, c]
        R[:, j, i] = Rv[:, c]
    r0 = R0 @ W0
    r = np.empty((nw, 3, k))
    for c0 in range(0, k, 4):
        c1 = min(k, c0 + 4)
        if n:
            Ys = Y[idx, c0:c1]
            P = (Xs[:, :, None] * Ys[:, None, :]).reshape(n, 3 * (c1 - c0))
        else:
            P = np.zeros((0, 3 * (c1 - c0)))
        r[:, :, c0:c1] = recur(P, r0[:, c0:c1].reshape(-1)).reshape(nw, 3, c1 - c0)
    W = np.linalg.solve(R, r)
    widx = np.arange(T) // win
    E = Y - X[:, 1:2] * W[widx, 1, :] - X[:, 2:3] * W[widx, 2, :]
    return E, W


def band_filter_runs(pb: PartB, E: np.ndarray, runs, b: str) -> np.ndarray:
    """Causal band filter of a broadband output, restarted (zero state) in every EOG-available run."""
    out = np.full(E.shape, np.nan)
    for s0, s1 in runs:
        out[s0:s1] = filters.causal_filter(E[s0:s1], pb.ctx.band_sos[b], init="zero")
    return out


def method_outputs(pb: PartB, Y, Yb, ep, m, W, prior: int):
    """Yield (method, band, output in that band (T, k)) for every method except none, starting weights / fixed
    weights from session `prior`."""
    T = Y.shape[0]
    ones = np.ones(T)
    H, V = ep["H"], ep["V"]
    wA = W["A"][prior]
    E = Y - H[:, None] * wA[1][None, :] - V[:, None] * wA[2][None, :]
    for b in pb.bands:
        yield "A", b, band_filter_runs(pb, E, ep["runs"], b)
    X = np.column_stack([ones, H, V])
    for mem in pb.memories:
        N = mem * pb.ctx.fs
        E, _ = rls_run(X, Y, m["upd"], N * W["Cxx"][prior], wA, 1.0 - 1.0 / N, pb.ctx.win)
        for b in pb.bands:
            yield f"C_{int(mem)}s", b, band_filter_runs(pb, E, ep["runs"], b)
    for b in pb.bands:
        d = ep["bands"][b]
        wB = W["B"][prior][b]
        yield "B", b, Yb[b] - d["H"][:, None] * wB[1][None, :] - d["V"][:, None] * wB[2][None, :]
        Xb = np.column_stack([ones, d["H"], d["V"]])
        for mem in pb.memories:
            N = mem * pb.ctx.fs
            Eb, _ = rls_run(Xb, Yb[b], m["upd_b"][b], N * W["Cxx_b"][prior][b], wB, 1.0 - 1.0 / N, pb.ctx.win)
            yield f"D_{int(mem)}s", b, Eb


def running_outputs(pb: PartB, Y, Yb, ep, m, W, prior: int) -> dict:
    """Raw outputs of the running methods (C broadband before band filtering, D per band); causality test."""
    T = Y.shape[0]
    ones = np.ones(T)
    out = {}
    X = np.column_stack([ones, ep["H"], ep["V"]])
    for mem in pb.memories:
        N = mem * pb.ctx.fs
        E, _ = rls_run(X, Y, m["upd"], N * W["Cxx"][prior], W["A"][prior], 1.0 - 1.0 / N, pb.ctx.win)
        out[f"C_{int(mem)}s"] = E
        for b in pb.bands:
            out[f"C_{int(mem)}s|{b}"] = band_filter_runs(pb, E, ep["runs"], b)
        for b in pb.bands:
            d = ep["bands"][b]
            Xb = np.column_stack([ones, d["H"], d["V"]])
            out[f"D_{int(mem)}s|{b}"], _ = rls_run(Xb, Yb[b], m["upd_b"][b], N * W["Cxx_b"][prior][b],
                                                    W["B"][prior][b], 1.0 - 1.0 / N, pb.ctx.win)
    return out


# ------------------------------------------------------------------------------------------------ accumulation
def new_mom(k):
    return {"n": 0, "se": np.zeros(k), "see": np.zeros(k), "seV": np.zeros(k), "seH": np.zeros(k)}


def add_mom(acc: dict, E: np.ndarray, Vb: np.ndarray, Hb: np.ndarray, ev: np.ndarray):
    e = E[ev, :-1]
    v, h = Vb[ev], Hb[ev]
    acc["n"] += int(ev.sum())
    acc["se"] += e.sum(axis=0)
    acc["see"] += (e * e).sum(axis=0)
    acc["seV"] += (e * v[:, None]).sum(axis=0)
    acc["seH"] += (e * h[:, None]).sum(axis=0)


def epochs_sum(x: np.ndarray, centers: np.ndarray, off: np.ndarray) -> np.ndarray:
    if centers.size == 0:
        return np.zeros(off.size)
    return x[centers[:, None] + off[None, :]].sum(axis=0)


def valid_centers(centers: np.ndarray, ok: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Centers whose whole epoch lies inside the recording and inside ok."""
    T = ok.size
    c = centers[(centers + off[0] >= 0) & (centers + off[-1] < T)]
    if c.size == 0:
        return c
    cs = np.concatenate(([0], np.cumsum(~ok)))
    return c[(cs[c + off[-1] + 1] - cs[c + off[0]]) == 0]


class Acc:
    """Per test session and band: V/H moments; per (direction, method): output moments, blink and wave epochs."""

    def __init__(self, pb: PartB):
        self.pb = pb
        self.d: dict = {}

    def slot(self, ses, b, key):
        s = self.d.setdefault(ses, {}).setdefault(b, {})
        if key not in s:
            k = self.pb.k - 1
            s[key] = {"mom": new_mom(k), "blink": np.zeros(self.pb.blink_off.size),
                      "wave": np.zeros(self.pb.wave_off.size)}
        return s[key]

    def ref(self, ses, b):
        s = self.d.setdefault(ses, {}).setdefault(b, {})
        return s.setdefault("ref", {"n": 0, "sV": 0.0, "sVV": 0.0, "sH": 0.0, "sHH": 0.0, "n_blinks": 0,
                                    "n_wave_trials": 0})


def accumulate_recording(pb: PartB, acc: Acc, ses: int, Y, Yb, ep, m, W, cues):
    """All methods, both directions, both bands, for one test recording."""
    ok_blink = np.ones(Y.shape[0], dtype=bool)
    ok_wave = np.ones(Y.shape[0], dtype=bool)
    for b in pb.bands:
        ok_blink &= m["eval"][b]
        ok_wave &= m["fin"][b]
    blinks = valid_centers(ep["peaks"], ok_blink, pb.blink_off)
    trials = valid_centers(cues, ok_wave, pb.wave_off)
    for b in pb.bands:
        d = ep["bands"][b]
        ev = m["eval"][b]
        r = acc.ref(ses, b)
        v, h = d["V"][ev], d["H"][ev]
        r["n"] += int(ev.sum())
        r["sV"] += float(v.sum())
        r["sVV"] += float((v * v).sum())
        r["sH"] += float(h.sum())
        r["sHH"] += float((h * h).sum())
        r["n_blinks"] += int(blinks.size)
        r["n_wave_trials"] += int(trials.size)
        sl = acc.slot(ses, b, ("-", "none"))
        add_mom(sl["mom"], Yb[b], d["V"], d["H"], ev)
        sl["blink"] += epochs_sum(Yb[b][:, pb.i_fp1], blinks, pb.blink_off)
        sl["wave"] += epochs_sum(Yb[b][:, -1], trials, pb.wave_off)
    for direction in ("cross", "in"):
        prior = [s for s in pb.sessions if s != ses][0] if direction == "cross" else ses
        for method, b, E in method_outputs(pb, Y, Yb, ep, m, W, prior):
            d = ep["bands"][b]
            sl = acc.slot(ses, b, (direction, method))
            add_mom(sl["mom"], E, d["V"], d["H"], m["eval"][b])
            sl["blink"] += epochs_sum(E[:, pb.i_fp1], blinks, pb.blink_off)
            sl["wave"] += epochs_sum(E[:, -1], trials, pb.wave_off)
            del E


# ------------------------------------------------------------------------------------------------ metrics
def corr(n, se, see, sx, sxx, sex):
    me, mx = se / n, sx / n
    ve, vx = see / n - me * me, sxx / n - mx * mx
    return (sex / n - me * mx) / np.sqrt(ve * vx), ve


def session_metrics(pb: PartB, acc: Acc, ses: int, b: str, key) -> dict:
    s = acc.d[ses][b]
    ref, sl, none = s["ref"], s[key], s[("-", "none")]
    n = ref["n"]
    if n == 0:
        return {"n_samples": 0}
    mo = sl["mom"]
    rV, ve = corr(n, mo["se"], mo["see"], ref["sV"], ref["sVV"], mo["seV"])
    rH, _ = corr(n, mo["se"], mo["see"], ref["sH"], ref["sHH"], mo["seH"])
    _, v0 = corr(n, none["mom"]["se"], none["mom"]["see"], ref["sV"], ref["sVV"], none["mom"]["seV"])
    fr, ce = pb.i_frontal, pb.i_central
    out = {"n_samples": n,
           "frontal_absr_V": float(np.mean(np.abs(rV[fr]))), "frontal_absr_H": float(np.mean(np.abs(rH[fr]))),
           "central_absr_V": float(np.mean(np.abs(rV[ce]))), "central_absr_H": float(np.mean(np.abs(rH[ce]))),
           "var_removed_pct_central": {pb.eval_ch[c]: float(100 * (1 - ve[c] / v0[c])) for c in ce},
           "r_V": {pb.eval_ch[c]: float(rV[c]) for c in range(len(pb.eval_ch))},
           "r_H": {pb.eval_ch[c]: float(rH[c]) for c in range(len(pb.eval_ch))}}
    out["var_removed_pct_central_mean"] = float(np.mean(list(out["var_removed_pct_central"].values())))
    nb = ref["n_blinks"]
    out["n_blinks"] = nb
    if nb >= pb.pb["blink"]["min_blinks"]:
        a0 = none["blink"] / nb
        a1 = sl["blink"] / nb
        out["blink_ptp_before_uv"] = float(np.ptp(a0))
        out["blink_ptp_after_uv"] = float(np.ptp(a1))
        out["blink_left_pct"] = float(100 * np.ptp(a1) / np.ptp(a0))
    nt = ref["n_wave_trials"]
    out["n_wave_trials"] = nt
    if nt > 0:
        w0 = none["wave"] / nt
        w1 = sl["wave"] / nt
        out["wave_survival_pct"] = float(100 * np.dot(w1, w0) / np.dot(w0, w0))
    return out


SCALARS = ("frontal_absr_V", "frontal_absr_H", "central_absr_V", "central_absr_H", "var_removed_pct_central_mean",
           "blink_left_pct", "blink_ptp_after_uv", "blink_ptp_before_uv", "wave_survival_pct")


def subject_metrics(pb: PartB, acc: Acc) -> dict:
    """{direction: {band: {method: {per_test_session: {...}, subject: {scalar: mean over test sessions}}}}}."""
    out = {}
    for direction in ("cross", "in"):
        for b in pb.bands:
            for method in pb.methods:
                key = ("-", "none") if method == "none" else (direction, method)
                per = {str(s): session_metrics(pb, acc, s, b, key) for s in pb.sessions}
                subj = {}
                for f in SCALARS:
                    vals = [p[f] for p in per.values() if f in p and np.isfinite(p[f])]
                    subj[f] = float(np.mean(vals)) if vals else None
                out.setdefault(direction, {}).setdefault(b, {})[method] = {"per_test_session": per, "subject": subj}
    return out


# ------------------------------------------------------------------------------------------------ per subject
def load_rec(pb: PartB, rid: str, good: np.ndarray):
    """Part A outputs (sessions 1-2 only), EOG and trial cues of a recording."""
    cfg = pb.cfg
    Ysel = load_eeg_sel(pb, rid)
    T = Ysel.shape[0]
    sm = np.load(pb.s2a.out / rid[:5] / rid / "spike_mask.npy")
    e250, _ = eye.load_eog_250(cfg, rid, T)
    _, typed = pb.ctx.trials_of(rid)
    cues = typed["cue_sample_250"].to_numpy(dtype=np.int64)
    usable = spikes.usable_windows(T, pb.ctx.win, pb.ctx.settle, pb.ctx.kept(rid))
    return Ysel, sm, e250, cues, usable


def causality_check(pb: PartB, st, rid: str, W: dict) -> dict:
    """C and D outputs from the full recording vs its first 60 % (cache -> steps 2-5 -> Part B), cross prior."""
    cfg, ctx = pb.cfg, pb.ctx
    frac, tol = cfg["tests"]["causality_fraction"], cfg["tests"]["causality_rel_tol"]
    ses = eeg_io.parse_rid(rid)[1]
    prior = [s for s in pb.sessions if s != ses][0]
    rec = eeg_io.load_eeg(cfg, rid)
    T = rec.signal.shape[0]
    n = int(frac * T)
    full, mfull, _, _ = pipeline.process_recording(ctx, st, rec.signal)
    part, mpart, _, _ = pipeline.process_recording(ctx, st, rec.signal[:n].copy())
    del rec
    e250, _ = eye.load_eog_250(cfg, rid, T)
    _, typed = ctx.trials_of(rid)
    cues = typed["cue_sample_250"].to_numpy(dtype=np.int64)
    res = {}
    outs = []
    for x61, msk, e, L in ((full, mfull, e250, T), (part, mpart, e250[:n], n)):
        Y, Yb = eeg_part(pb, np.ascontiguousarray(x61[:, pb.sel]), cues)
        ep = eog_part(pb, e)
        usable = spikes.usable_windows(L, ctx.win, ctx.settle, ctx.kept(rid))
        mm = masks(pb, L, msk, st.good, usable, ep)
        outs.append(running_outputs(pb, Y, Yb, ep, mm, W, prior))
    worst = 0.0
    ok = True
    for key in outs[0]:
        a, b = outs[0][key][:n], outs[1][key]
        same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        fin = ~np.isnan(b)
        den = max(float(np.max(np.abs(a[fin]))) if fin.any() else 0.0, 1e-300)
        rd = float(np.max(np.abs(a[fin] - b[fin])) / den) if fin.any() else 0.0
        res[key] = {"rel_diff": rd, "same_nan": same_nan, "finite_fraction": float(fin.mean())}
        worst = max(worst, rd)
        ok &= same_nan and rd <= tol
    return {"recording": rid, "T": T, "n": n, "passed": bool(ok), "worst_rel_diff": worst, "tolerance": tol,
            "outputs": res}


def run_subject(pb: PartB, subject: int, causal_rids: list, log) -> dict:
    have = stage2.load_subject_settings(pb.s2a, subject)
    if have is None:
        raise RuntimeError(f"sub{subject:02d}: Part A settings missing")
    st, sjs = have
    if sjs["skipped"]:
        return {"subject": subject, "skipped": True}
    t0 = time.time()
    rids = pb.s2a.rids(subject, pb.sessions)
    k = pb.k
    G = {s: np.zeros((3 + k, 3 + k)) for s in pb.sessions}
    Gb = {s: {b: np.zeros((3 + k, 3 + k)) for b in pb.bands} for s in pb.sessions}
    cache = {}
    for rid in rids:                                                   # pass 1: fixed weights per session
        if not stage2.finished(pb.s2a, rid, sjs["settings_digest"]):
            raise RuntimeError(f"{rid}: Part A output missing or its checksums do not match")
        ses = eeg_io.parse_rid(rid)[1]
        Ysel, sm, e250, cues, usable = load_rec(pb, rid, st.good)
        ep = eog_part(pb, e250)
        del e250
        T = Ysel.shape[0]
        m = masks(pb, T, sm, st.good, usable, ep)
        Y, Yb = eeg_part(pb, Ysel, cues)
        G[ses] += eye.gram(ep["H"], ep["V"], Y, m["train"])
        for b in pb.bands:
            d = ep["bands"][b]
            Gb[ses][b] += eye.gram(d["H"], d["V"], Yb[b], m["eval"][b])
        cache[rid] = {"ep": ep, "m": m, "cues": cues, "T": T}
        del Y, Yb, Ysel
    W = {"A": {}, "B": {}, "Cxx": {}, "Cxx_b": {}}
    for s in pb.sessions:
        W["A"][s] = eye.solve_weights(G[s])
        W["Cxx"][s] = G[s][:3, :3] / G[s][0, 0]
        W["B"][s] = {b: eye.solve_weights(Gb[s][b]) for b in pb.bands}
        W["Cxx_b"][s] = {b: Gb[s][b][:3, :3] / Gb[s][b][0, 0] for b in pb.bands}
    t1 = time.time()
    causal = [causality_check(pb, st, rid, W) for rid in rids if rid in causal_rids]
    for c in causal:
        log(f"  causality {c['recording']}: {'PASS' if c['passed'] else 'FAIL'} "
            f"(worst rel diff {c['worst_rel_diff']:.1e})")
    acc = Acc(pb)
    for rid in rids:                                                   # pass 2: all methods
        ses = eeg_io.parse_rid(rid)[1]
        c = cache.pop(rid)
        Y, Yb = eeg_part(pb, load_eeg_sel(pb, rid), c["cues"])
        accumulate_recording(pb, acc, ses, Y, Yb, c["ep"], c["m"], W, c["cues"])
        del Y, Yb, c
    met = subject_metrics(pb, acc)
    res = {"subject": subject, "skipped": False, "config_hash_part_b": pb.config_hash,
           "code_sha256": {f: eeg_io.sha256_file(eeg_io.PRE_DIR / f) for f in ("EEG/eye_compare.py", "EEG/stage2.py")},
           "config_hash_part_a": pb.s2a.ctx.config_hash, "settings_digest": sjs["settings_digest"],
           "bad_channels": sjs["bad_channels"]["bad"],
           "fit_samples": {str(s): int(G[s][0, 0]) for s in pb.sessions},
           "fit_samples_band": {str(s): {b: int(Gb[s][b][0, 0]) for b in pb.bands} for s in pb.sessions},
           "metrics": met, "causality": causal,
           "seconds": {"pass1": round(t1 - t0, 1), "total": round(time.time() - t0, 1)}}
    return res


def load_eeg_sel(pb: PartB, rid: str) -> np.ndarray:
    """The evaluated channels of a recording's steps 1-5 EEG (Part A eeg.npy), float64; sessions 1-2 only."""
    eeg_io.assert_allowed(pb.cfg, rid)                       # refuses session 3 before touching the disk
    x = np.load(pb.s2a.out / rid[:5] / rid / "eeg.npy", mmap_mode="r")
    Ysel = np.asarray(x[:, pb.sel], dtype=np.float64)
    del x
    return Ysel


# ------------------------------------------------------------------------------------------------ summary
def summarize(pb: PartB, log) -> dict:
    files = sorted(pb.results.glob("sub??.json"))
    subs = {}
    for f in files:
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("skipped"):
            continue
        if j["config_hash_part_b"] != pb.config_hash:
            raise RuntimeError(f"{f.name}: made with a different Part B config")
        code_now = {f2: eeg_io.sha256_file(eeg_io.PRE_DIR / f2) for f2 in j.get("code_sha256", {"EEG/eye_compare.py": ""})}
        if j.get("code_sha256") != code_now:
            raise RuntimeError(f"{f.name}: made with different Part B code; rerun that subject")
        subs[f"sub{j['subject']:02d}"] = j
    expected = [f"sub{s:02d}" for s in pb.cfg["run"]["subjects"]]
    missing = [s for s in expected if s not in subs]
    sel = pb.pb["selection"]

    def stat(direction, b, method, f, worst="max"):
        vals = {s: j["metrics"][direction][b][method]["subject"][f] for s, j in subs.items()}
        v = {s: x for s, x in vals.items() if x is not None}
        if not v:
            return {"median": None, "worst": None, "worst_subject": None, "n": 0, "sub03": vals.get("sub03")}
        arr = np.array(list(v.values()))
        ws = max(v, key=v.get) if worst == "max" else min(v, key=v.get)
        return {"median": float(np.median(arr)), "worst": v[ws], "worst_subject": ws, "n": len(v),
                "sub03": vals.get("sub03")}

    tables = {}
    for direction in ("cross", "in"):
        for b in pb.bands:
            rows = {}
            for method in pb.methods:
                r = {"frontal_absr_V": stat(direction, b, method, "frontal_absr_V"),
                     "frontal_absr_H": stat(direction, b, method, "frontal_absr_H"),
                     "central_absr_V": stat(direction, b, method, "central_absr_V"),
                     "central_absr_H": stat(direction, b, method, "central_absr_H"),
                     "var_removed_pct": stat(direction, b, method, "var_removed_pct_central_mean", "min"),
                     "blink_left_pct": stat(direction, b, method, "blink_left_pct"),
                     "blink_ptp_after_uv": stat(direction, b, method, "blink_ptp_after_uv"),
                     "wave_survival_pct": stat(direction, b, method, "wave_survival_pct", "min")}
                fr = {}
                for s, j in subs.items():
                    sj = j["metrics"][direction][b][method]["subject"]
                    if sj["frontal_absr_V"] is not None and sj["frontal_absr_H"] is not None:
                        fr[s] = 0.5 * (sj["frontal_absr_V"] + sj["frontal_absr_H"])
                r["frontal_absr_VH_median"] = float(np.median(list(fr.values())))
                r["frontal_absr_VH_sub03"] = fr.get("sub03")
                vr = {s: j["metrics"][direction][b][method]["subject"]["var_removed_pct_central_mean"]
                      for s, j in subs.items()}
                r["n_subjects_variance_increased"] = int(sum(1 for x in vr.values() if x is not None and x < 0))
                r["subjects_variance_increased"] = sorted(s for s, x in vr.items() if x is not None and x < 0)
                r["n_subjects_any_central_channel_increased"] = int(sum(
                    1 for j in subs.values()
                    if any(v < 0 for p in j["metrics"][direction][b][method]["per_test_session"].values()
                           for v in p.get("var_removed_pct_central", {}).values())))
                rows[method] = r
            tables.setdefault(direction, {})[b] = rows
    # selection rule (cross-session results only)
    order = sel["simplicity_order"]
    decision = {}
    for b in pb.bands:
        rows = tables["cross"][b]
        cand, excluded = [], {}
        for method in pb.methods:
            r = rows[method]
            why = []
            if b == "below_3hz":
                sv = r["wave_survival_pct"]["median"]
                if sv is None or sv < sel["min_wave_survival_pct"]:
                    why.append(f"slow wave keeps {fmt(sv, 1)} % < {sel['min_wave_survival_pct']} % (median)")
            if r["n_subjects_variance_increased"] > sel["max_subjects_variance_increase"]:
                why.append(f"variance increased in {r['n_subjects_variance_increased']} subjects "
                           f"> {sel['max_subjects_variance_increase']}")
            if why:
                excluded[method] = why
            else:
                cand.append(method)
        if not cand:
            decision[b] = {"winner": None, "excluded": excluded}
            continue
        best = min(cand, key=lambda mm: rows[mm]["frontal_absr_VH_median"])
        bv = rows[best]["frontal_absr_VH_median"]
        close = [mm for mm in cand if rows[mm]["frontal_absr_VH_median"] - bv < sel["tie_margin_r"]]
        winner = min(close, key=order.index)
        decision[b] = {"winner": winner, "lowest_median_frontal_r": best, "lowest_value": bv,
                       "within_margin": close, "winner_value": rows[winner]["frontal_absr_VH_median"],
                       "excluded": excluded, "eligible": cand}
    causal = [c for j in subs.values() for c in j["causality"]]
    out = {"config_hash_part_b": pb.config_hash, "n_subjects": len(subs), "missing": missing,
           "tables": tables, "selection": decision, "selection_rule": sel,
           "causality": {"n": len(causal), "passed": sum(c["passed"] for c in causal),
                         "worst_rel_diff": max((c["worst_rel_diff"] for c in causal), default=None),
                         "recordings": [c["recording"] for c in causal]},
           "fit_samples": {s: j["fit_samples"] for s, j in subs.items()}}
    (pb.results.parent / "eye_comparison.json").write_text(
        json.dumps(pipeline.jsonable(out), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(pb, out)
    log(f"summary: {len(subs)} subjects, missing {missing}; winners "
        f"{ {b: decision[b]['winner'] for b in pb.bands} }; causality {out['causality']['passed']}/"
        f"{out['causality']['n']}")
    return out


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def write_markdown(pb: PartB, out: dict) -> None:
    lab = pb.pb["band_labels"]
    sel = pb.pb["selection"]
    L = ["# Stage 2 Part B: eye-removal comparison (sessions 1-2, all subjects)", "",
         f"Subjects: {out['n_subjects']} (missing: {out['missing'] or 'none'}). Session 3 never opened. "
         "Generated by `preprocessing/EEG/eye_compare.py summarize`; numbers per subject in `eye_comparison/`.", "",
         "Cross-session: weights (fixed) or starting weights (running) from the other session; per subject the "
         "mean of the two directions (1 -> 2, 2 -> 1). Cells: median over subjects (worst subject value, subject). "
         "|r| = mean absolute correlation of the cleaned EEG with V or H, both in the band; frontal = "
         f"{', '.join(pb.fr)}; central = {', '.join(pb.vc)}. Variance removed = mean over C3/Cz/C4; 'n incr.' = "
         "subjects whose variance increased. Blink left = Fp1 blink-locked average peak-to-peak after / before. "
         f"Wave survives = {pb.pb['safety_wave']['amplitude_uv']} uV cue-locked slow wave added at "
         f"{pb.pb['safety_wave']['channel']} (slow band only).", ""]
    hdr = ("| method | frontal abs r V | frontal abs r H | central abs r V | central abs r H | var. removed % | "
           "n incr. | Fp1 blink left % | wave survives % | rule |")
    for b in pb.bands:
        rows = out["tables"]["cross"][b]
        dec = out["selection"][b]
        L += [f"## {lab[b]}: cross-session (evidence)", "", hdr, "|---|---|---|---|---|---|---|---|---|---|"]
        for m in pb.methods:
            r = rows[m]

            def c(key, nd=2):
                s = r[key]
                return f"{fmt(s['median'], nd)} ({fmt(s['worst'], nd)}, {s['worst_subject'] or '–'})"
            rule = "excluded: " + "; ".join(dec["excluded"][m]) if m in dec["excluded"] else \
                ("**winner**" if m == dec["winner"] else "eligible")
            wave = c("wave_survival_pct", 1) if b == "below_3hz" else "–"
            L.append(f"| {m} | {c('frontal_absr_V')} | {c('frontal_absr_H')} | {c('central_absr_V')} | "
                     f"{c('central_absr_H')} | {c('var_removed_pct', 1)} | {r['n_subjects_variance_increased']} | "
                     f"{c('blink_left_pct', 1)} | {wave} | {rule} |")
        L += ["", f"Median frontal |r| (mean of V and H) per method: "
              + ", ".join(f"{m} {rows[m]['frontal_absr_VH_median']:.3f}" for m in pb.methods) + ".", ""]
        if dec["winner"] is None:
            L.append("Rule: every method excluded; no winner.")
        else:
            L.append(f"Rule: lowest median frontal |r| among eligible methods = {dec['lowest_median_frontal_r']} "
                     f"({dec['lowest_value']:.3f}); within {sel['tie_margin_r']}: {dec['within_margin']}; simplest "
                     f"of those (order {sel['simplicity_order']}) -> **{dec['winner']}** (not final).")
        L += ["", f"sub03 ({lab[b]}, cross-session):", "",
              "| method | frontal abs r V | frontal abs r H | central abs r V | central abs r H | var. removed % | "
              "Fp1 blink left % | wave survives % |", "|---|---|---|---|---|---|---|---|"]
        for m in pb.methods:
            r = rows[m]
            L.append(f"| {m} | {fmt(r['frontal_absr_V']['sub03'])} | {fmt(r['frontal_absr_H']['sub03'])} | "
                     f"{fmt(r['central_absr_V']['sub03'])} | {fmt(r['central_absr_H']['sub03'])} | "
                     f"{fmt(r['var_removed_pct']['sub03'], 1)} | {fmt(r['blink_left_pct']['sub03'], 1)} | "
                     f"{fmt(r['wave_survival_pct']['sub03'], 1) if b == 'below_3hz' else '–'} |")
        L.append("")
    L += ["## In-sample (weights fitted on, or starting from, the test session itself): NOT evidence", "",
          "In-sample |r| near 0 only shows that least squares fits the data it was fitted on; it says nothing "
          "about new data. Listed for completeness, never used by the rule.", ""]
    for b in pb.bands:
        rows = out["tables"]["in"][b]
        L += [f"{lab[b]}:", "", "| method | frontal abs r V | frontal abs r H | var. removed % | wave survives % |",
              "|---|---|---|---|---|"]
        for m in pb.methods:
            r = rows[m]
            L.append(f"| {m} | {fmt(r['frontal_absr_V']['median'])} | {fmt(r['frontal_absr_H']['median'])} | "
                     f"{fmt(r['var_removed_pct']['median'], 1)} | "
                     f"{fmt(r['wave_survival_pct']['median'], 1) if b == 'below_3hz' else '–'} |")
        L.append("")
    cz = out["causality"]
    worst = "–" if cz["worst_rel_diff"] is None else f"{cz['worst_rel_diff']:.1e}"
    L += [f"Causality of C and D (full recording vs first 60 %, tolerance 1e-9): {cz['passed']}/{cz['n']} recordings "
          f"passed, worst relative difference {worst}."]
    (pb.results.parent / "eye_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "summarize"])
    ap.add_argument("--subjects", type=int, nargs="*")
    args = ap.parse_args()
    pb = PartB()
    lines: list = []

    def log(msg):
        lines.append(msg)
        print(msg, flush=True)

    start = len(eeg_io.OPENED_DATA_FILES)
    # the guard is active: a deliberate attempt to open a forbidden-session file must be refused
    probe = eeg_io.eeg_dir(pb.cfg, eeg_io.make_rid(pb.cfg["run"]["subjects"][0], sorted(pb.forbidden)[0],
                                                   pb.cfg["run"]["tasks"][0], pb.cfg["run"]["conditions"][0]))
    try:
        open(probe / "signal.npy", "rb").close()
        raise RuntimeError("the session guard did not refuse a forbidden-session file")
    except eeg_io.ForbiddenSessionError:
        pass
    pb.results.mkdir(parents=True, exist_ok=True)
    rc = 0
    if args.mode == "run":
        subjects = args.subjects or pb.cfg["run"]["subjects"]
        not_skipped = [s for s in pb.cfg["run"]["subjects"]
                       if not (stage2.load_subject_settings(pb.s2a, s) or (None, {"skipped": True}))[1]["skipped"]]
        causal_rids = stage2.causality_rids(pb.cfg_a, not_skipped)
        log(f"Part B run; config {pb.config_hash[:12]}; subjects {subjects}; causality recordings {causal_rids}")
        for s in subjects:
            t0 = time.time()
            try:
                res = run_subject(pb, s, causal_rids, log)
            except Exception:
                log(f"sub{s:02d}: ERROR\n{traceback.format_exc()}")
                rc = 1
                continue
            opened = eeg_io.OPENED_DATA_FILES[start:]
            res["sessions_of_opened_files_so_far"] = pb.assert_no_forbidden_opened(opened)
            (pb.results / f"sub{s:02d}.json").write_text(json.dumps(pipeline.jsonable(res), indent=1,
                                                                    sort_keys=True) + "\n", encoding="utf-8")
            if res.get("skipped"):
                log(f"sub{s:02d}: skipped in Part A")
                continue
            c = res["metrics"]["cross"]
            log(f"sub{s:02d}: done ({time.time() - t0:.0f} s); slow band frontal |r| V none "
                f"{c['below_3hz']['none']['subject']['frontal_absr_V']:.2f} -> A "
                f"{c['below_3hz']['A']['subject']['frontal_absr_V']:.2f}")
    else:
        summarize(pb, log)
    ses = pb.assert_no_forbidden_opened(eeg_io.OPENED_DATA_FILES[start:])
    log(f"data files opened by session: {ses} (forbidden {sorted(pb.forbidden)}: none)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
