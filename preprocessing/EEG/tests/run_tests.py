"""Tests for EEG preprocessing v1 -> <paths.reports>/tests.md and tests.json.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\tests\\run_tests.py

Needs the outputs of run_pipeline.py and the result of run_pipeline.py --verify (test 2).
Required tests 1-7 (task list) and additional tests of to_250hz and the EEG loader; each reports pass/fail and the
numbers it is based on.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eeg_io  # noqa: E402
import eye  # noqa: E402
import filters  # noqa: E402
import pipeline  # noqa: E402
import to_250hz as t250  # noqa: E402

CAUSALITY_RIDS = ("sub23_ses2_multigrasp_realMove", "sub12_ses1_twist_MI", "sub03_ses1_reaching_MI",
                  "sub03_ses2_reaching_MI")
REF_RAW = ("data/reference_raw/EEG_session1_sub1_reaching_realMove.mat", "sub01_ses1_reaching_realMove",
           (1, 18, 60))


def rel_diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = max(np.nanmax(np.abs(a)), 1e-300)
    return float(np.nanmax(np.abs(a - b)) / den) if a.size else 0.0


# ------------------------------------------------------------------------------------------------ to_250hz
def t_impulse():
    n, m = 30000, 1111
    x = np.zeros(n)
    x[10 * m] = 1.0
    y = t250.to_250hz(x)
    j = np.arange(-22, 23)
    taps = t250.H[t250.HALF - 10 * j]
    ok_vals = np.array_equal(y[m + j], taps)
    nz = np.nonzero(y)[0]
    ok_support = nz.min() == m - 22 and nz.max() == m + 22
    s = 10 * m + 7                        # off-grid impulse: outputs k with |10k - s| <= 220
    x2 = np.zeros(n)
    x2[s] = 1.0
    k = np.nonzero(t250.to_250hz(x2))[0]
    want = np.nonzero(np.abs(10 * np.arange(t250.out_length(n)) - s) <= t250.HALF)[0]
    ok = bool(ok_vals and ok_support and int(np.argmax(y)) == m and np.array_equal(k, want))
    return ok, f"peak at m: {int(np.argmax(y)) == m}; y[m+j] == h[220-10j] exactly: {ok_vals}; " \
               f"support {nz.min() - m}..{nz.max() - m}; off-grid impulse support exact: {np.array_equal(k, want)}"


def t_step():
    n, s = 40000, 20003
    x = np.zeros(n)
    x[s:] = 1.0
    y = t250.to_250hz(x)
    k = np.arange(y.size)
    inner = (k >= t250.N_EDGE_OUT) & (k < y.size - t250.N_EDGE_OUT)
    cs = np.cumsum(t250.H)                # y[k] = sum of h[j] over input 10k+220-j >= s  ->  j <= 10k+220-s
    jmax = 10 * k + t250.HALF - s
    want = np.where(jmax < 0, 0.0, np.where(jmax >= t250.H.size - 1, cs[-1], cs[np.clip(jmax, 0, t250.H.size - 1)]))
    err = float(np.max(np.abs(y[inner] - want[inner])))
    before = y[inner & (10 * k + t250.HALF < s)]
    after = y[inner & (10 * k - t250.HALF >= s)]
    ok = err < 1e-12 and np.all(before == 0) and np.max(np.abs(after - 1.0)) < 1e-12
    return bool(ok), f"max |y - cumulative taps| = {err:.1e}; before step exactly 0: {bool(np.all(before == 0))}; " \
                     f"after step |y-1| max {np.max(np.abs(after - 1.0)):.1e} (DC gain 1)"


def t_gap():
    rng = np.random.default_rng(1)
    n = 40000
    x = rng.standard_normal(n)
    a, b = 15000, 15037
    xg = x.copy()
    xg[a:b] = np.nan
    y, yg = t250.to_250hz(x), t250.to_250hz(xg)
    k = np.arange(y.size)
    touched = (10 * k + t250.HALF >= a) & (10 * k - t250.HALF <= b - 1)
    ok_nan = np.array_equal(np.isnan(yg), touched)
    ok_same = np.array_equal(yg[~touched], y[~touched])
    xe = x.copy()
    xe[-5:] = np.nan                      # missing last samples: edge outputs at both ends become NaN
    ye = t250.to_250hz(xe)
    lo, hi = 10 * k - t250.HALF, 10 * k + t250.HALF
    want_e = (hi >= n - 5) | (lo < 0) | (hi > n - 1)
    ok_end = np.array_equal(np.isnan(ye), want_e)
    X = np.column_stack([x, xg, xe])
    ok_2d = all(np.array_equal(t250.to_250hz(X)[:, c], t250.to_250hz(X[:, c]), equal_nan=True) for c in range(3))
    ok = ok_nan and ok_same and ok_end and ok_2d
    return bool(ok), f"gap {b - a} samples -> NaN exactly where the window touches it ({int(touched.sum())} outputs): " \
                     f"{ok_nan}; other outputs identical to the gap-free result: {ok_same}; missing end -> " \
                     f"{int(want_e.sum())} NaN (window + both 22-sample edges): {ok_end}; 2-D == per column: {ok_2d}"


def t_reproduce_cache(cfg):
    path, rid, chans = REF_RAW
    d = eeg_io.eeg_dir(cfg, rid)
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    res_o = np.asarray(info["signal"]["resolution_orig"])
    res_c = np.asarray(info["signal"]["scale_per_channel"])
    cache = np.load(d / "signal.npy", mmap_mode="r")
    worst = 0.0
    names = [f"ch{c}" for c in chans]
    m = sio.loadmat(eeg_io.ROOT / path, variable_names=names, mat_dtype=True)
    for c in chans:
        x = m[f"ch{c}"].ravel().astype(np.float64) * res_o[c - 1]
        y = t250.to_250hz(x)
        if y.size != cache.shape[0]:
            return False, f"length {y.size} != cache {cache.shape[0]}"
        err = np.max(np.abs(y - cache[:, c - 1].astype(np.float64) * res_c[c - 1])) / (res_c[c - 1] / 2)
        worst = max(worst, float(err))
    ok = worst <= 1.0 + 1e-9
    return ok, f"{rid} channels {list(chans)} from the original 2500 Hz file: max |to_250hz - cache| = " \
               f"{worst:.6f} x (cache resolution / 2), i.e. within the cache's own rounding"


def t_loader(cfg):
    rid = "sub23_ses1_twist_realMove"
    rec = eeg_io.load_eeg(cfg, rid)
    d = eeg_io.eeg_dir(cfg, rid)
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    direct = np.load(d / "signal.npy").astype(np.float64) * np.asarray(info["signal"]["scale_per_channel"])
    ok = np.array_equal(rec.signal, direct) and rec.signal.dtype == np.float64
    return bool(ok), f"{rid}: load_eeg == np.load * scale_per_channel exactly: {ok}; shape {rec.signal.shape}"


def _geo(cfg, rid):
    import bad_channels as bcm
    return bcm, bcm.Geometry(cfg, eeg_io.read_mnt_pos3d(cfg, rid).T)


def t_rules(ctx, cfg):
    """Each rule fires on the channel it targets when a fault is injected into a real recording."""
    import spikes
    p = cfg["tests"]["rule_check"]
    rid = p["recording"]
    bcm, geo = _geo(cfg, rid)
    st = pipeline.load_settings(cfg, eeg_io.parse_rid(rid)[0])
    base = filters.causal_filter(eeg_io.load_eeg(cfg, rid).signal, ctx.sos)
    T = base.shape[0]
    c = ctx.channels60.index(p["channel"])
    rng = np.random.default_rng(cfg["tests"]["injected"]["seed"])
    usable = spikes.usable_windows(T, ctx.win, ctx.settle, ctx.kept(rid))

    def run(x):
        logptp, sd = spikes.window_stats(x, ctx.win, cfg["spikes"]["ptp_floor_uv"])
        xb = filters.causal_filter(x, ctx.corr_sos, init="zero")
        S1, S2, P = bcm.window_pair_sums(xb, ctx.win, geo.pairs)
        return bcm.recording_failures(cfg, geo, sd, usable, logptp > st.limit[None, :], S1, S2, P, ctx.win)["fail"]

    clean_fail = run(base)
    msgs, ok = [f"unchanged recording: {int(clean_fail.any(axis=1).sum())} failing channels"], not clean_fail.any()
    spk = np.zeros(T)
    nw = T // ctx.win
    for w in rng.choice(nw, size=int(p["spike_window_fraction"] * nw), replace=False):
        spk[w * ctx.win + 100: w * ctx.win + 105] = p["spike_uv"]
    cases = {"flat": lambda v: rng.normal(0, p["flat_sd_uv"], T),
             "amplitude": lambda v: v * p["loud_factor"],
             "correlation": lambda v: rng.permutation(v),
             "spikes": lambda v: v + spk}
    for rule, f in cases.items():
        x = base.copy()
        x[:, c] = f(base[:, c])
        fail = run(x)
        hit = bool(fail[c, bcm.RULES.index(rule)])
        others = [ctx.channels60[i] for i in np.nonzero(fail.any(axis=1))[0] if i != c]
        ok &= hit
        msgs.append(f"{rule}: {p['channel']} fails '{rule}' {hit} (rules fired {[r for r, b in zip(bcm.RULES, fail[c]) if b]}; "
                    f"other channels failing {others})")
    fails = np.zeros((12, 60, 4), dtype=bool)   # recordings 0-5 = session 1, 6-11 = session 2
    fails[[0, 1, 2, 3, 6, 7, 8, 9], 0, 0] = True  # 8/12, 4+4: bad, fails in both sessions
    fails[:6, 1, 1] = True                      # 6/12, all session 1: not bad, fails in one session only
    fails[:7, 2, 2] = True                      # 7/12, 6+1: bad, and fails in one session only
    fails[[0, 1, 2, 6, 7, 8], 3, 3] = True      # 6/12, 3+3: not bad, no session majority
    dec = bcm.decide(cfg, fails, np.array([1] * 6 + [2] * 6))
    ok_dec = list(np.nonzero(dec["bad"])[0]) == [0, 2] and list(np.nonzero(dec["one_session"])[0]) == [1, 2]
    ok &= ok_dec
    msgs.append(f"decision rule on synthetic counts (bad = more than 6 of 12; one-session = more than 3 of 6 in "
                f"exactly one session): {ok_dec}")
    return bool(ok), "; ".join(msgs)


def t_spline(ctx, cfg):
    """Leave-one-out spherical-spline reconstruction of every channel; repair matrix structure."""
    p = cfg["tests"]["spline_check"]
    rid = p["recording"]
    bcm, geo = _geo(cfg, rid)
    sp = cfg["spline"]
    x = filters.causal_filter(eeg_io.load_eeg(cfg, rid).signal, ctx.sos)
    k0, k1 = ctx.kept(rid)
    x = x[max(k0, ctx.settle):k1]
    rs = []
    for c in range(60):
        others = [i for i in range(60) if i != c]
        src = np.vstack([geo.pos[others], geo.ref_pos])
        W = bcm.spline_weights(src, geo.pos[[c]], sp["stiffness"], sp["n_legendre_terms"], sp["alpha"])
        est = x[:, others] @ W[0, :-1]                       # FCz contributes 0
        rs.append(np.corrcoef(est, x[:, c])[0, 1])
    rs = np.array(rs)
    bad = np.zeros(60, dtype=bool)
    bad[[ctx.channels60.index("C3"), ctx.channels60.index("FC1")]] = True
    R, W = bcm.repair_matrix(cfg, geo, bad)
    ok_rows = np.allclose(W.sum(axis=1), 1.0, atol=1e-9) and np.array_equal(R[~bad], np.eye(60)[~bad]) \
        and np.all(R[bad][:, bad] == 0)
    med = float(np.median(rs))
    worst = [(ctx.channels60[i], round(float(rs[i]), 2)) for i in np.argsort(rs)[:3]]
    ok = med >= p["min_median_r"] and ok_rows
    return bool(ok), f"{rid}: leave-one-out r median {med:.3f} (min {p['min_median_r']}), lowest {worst}; " \
                     f"repair matrix for a test set C3+FC1: weights sum to 1 (incl. FCz), identity rows for good " \
                     f"channels, bad channels not used as sources: {ok_rows}"


# ------------------------------------------------------------------------------------------------ required
def t1_causality(ctx, cfg, store):
    frac = cfg["tests"]["causality_fraction"]
    tol = cfg["tests"]["causality_rel_tol"]
    msgs, ok_all = [], True
    for rid in CAUSALITY_RIDS:
        subj = eeg_io.parse_rid(rid)[0]
        st = pipeline.load_settings(cfg, subj)
        rec = eeg_io.load_eeg(cfg, rid)
        T = rec.signal.shape[0]
        n = int(frac * T)
        full, mfull, _, car_f = pipeline.process_recording(ctx, st, rec.signal)
        part, mpart, _, car_p = pipeline.process_recording(ctx, st, rec.signal[:n].copy())
        del rec
        r_eeg = rel_diff(full[:n], part)
        nw = n // ctx.win
        ok_mask = np.array_equal(mfull[:nw], mpart[:nw])
        e250, _ = eye.load_eog_250(cfg, rid, T)
        Hf, Vf, af, _ = eye.hv_from_250(e250, ctx.sos, ctx.settle)
        Hp, Vp, ap, _ = eye.hv_from_250(e250[:n], ctx.sos, ctx.settle)
        del e250
        cf, _ = eye.apply_eye_removal(full, Hf, Vf, st.eye_weights)
        cp, _ = eye.apply_eye_removal(part, Hp, Vp, st.eye_weights)
        cf = cf[:n]
        same_nan = np.array_equal(np.isnan(cf), np.isnan(cp))
        fin = ~np.isnan(cp).any(axis=1)
        r_eye = rel_diff(cf[fin], cp[fin]) if fin.any() else 0.0
        raw, typed = ctx.trials_of(rid)
        tc_f = pipeline.trial_columns(ctx, st, typed, mfull, af, T)
        cues = typed["cue_sample_250"].to_numpy()
        inside = cues + int(cfg["spikes"]["action_period_s"][1] * ctx.fs) <= nw * ctx.win
        tc_p = pipeline.trial_columns(ctx, st, typed[inside].reset_index(drop=True), mpart, ap, n)
        ok_trials = tc_f[inside].reset_index(drop=True).equals(tc_p)
        saved = np.load(eeg_io.rpath(cfg, "output") / rid[:5] / rid / "eeg.npy", mmap_mode="r")
        ok_saved = np.array_equal(np.asarray(saved), full.astype(np.float32))
        store[rid] = {"car_full": car_f, "car_part": car_p, "eye_nan_rows": int((~af).sum())}
        ok = r_eeg <= tol and ok_mask and same_nan and r_eye <= tol and ok_trials and ok_saved
        ok_all &= ok
        msgs.append(f"{rid} (T={T}, first {n}): EEG rel diff {r_eeg:.1e}, mask {ok_mask}, eye-cleaned rel diff "
                    f"{r_eye:.1e} (NaN pattern equal {same_nan}), trial flags ({int(inside.sum())} trials) {ok_trials}, "
                    f"saved eeg.npy == float32(recomputed) {ok_saved}")
        del full, part, cf, cp
    return ok_all, "; ".join(msgs)


def t2_hashes(cfg):
    rep = eeg_io.rpath(cfg, "reports") / "verify_run.json"
    if not rep.exists():
        return False, "verify_run.json missing: run run_pipeline.py --verify first"
    v = json.loads(rep.read_text(encoding="utf-8"))
    man = json.loads((eeg_io.rpath(cfg, "output") / "manifest.json").read_text(encoding="utf-8"))
    ok = v["passed"] and v["n_files"] == len(man["files"]) and v["config_hash"] == man["config_hash"]
    return bool(ok), f"second, separate run recomputed {v['n_files']} files: {v['n_mismatch']} sha256 mismatches, " \
                     f"{len(v['missing'])} missing, {len(v['extra'])} extra (manifest {len(man['files'])} files)"


def pilot_rids(ctx, cfg):
    return [r for s in cfg["run"]["subjects"] for r in ctx.subject_rids(s, cfg["run"]["sessions"])]


def t3_trials(ctx, cfg):
    raw_all = pd.read_csv(ctx.trials_path, dtype=str, keep_default_na=False, na_filter=False)
    n_in = n_out = 0
    bad = []
    for rid in pilot_rids(ctx, cfg):
        src = raw_all[raw_all["recording_id"] == rid].reset_index(drop=True)
        out = pd.read_csv(eeg_io.rpath(cfg, "output") / rid[:5] / rid / "trials.csv", dtype=str,
                          keep_default_na=False, na_filter=False)
        n_in += len(src)
        n_out += len(out)
        cols_ok = list(out.columns) == list(src.columns) + list(pipeline.NEW_TRIAL_COLUMNS)
        if not (cols_ok and len(out) == len(src) and out[list(src.columns)].equals(src)):
            bad.append(rid)
    ok = not bad and n_in == n_out
    return ok, f"36 recordings: rows in {n_in}, rows out {n_out}; all {len(raw_all.columns)} original columns " \
               f"identical as text (order kept) in all recordings: {not bad}"


def t4_car(ctx, cfg, store):
    tol = cfg["tests"]["car_rel_tol"]
    vals = []
    for rid in pilot_rids(ctx, cfg):
        info = json.loads((eeg_io.rpath(cfg, "output") / rid[:5] / rid / "info.json").read_text(encoding="utf-8"))
        vals.append(info["eeg"]["car_max_abs_mean_rel_float64"])
    rec = max(max(v["car_full"], v["car_part"]) for v in store.values())
    rid = "sub23_ses1_twist_realMove"
    x = np.load(eeg_io.rpath(cfg, "output") / rid[:5] / rid / "eeg.npy").astype(np.float64)
    f32 = float(np.abs(x.mean(axis=1)).max())
    ok = max(vals) <= tol and rec <= tol
    return ok, f"float64 before saving, max |mean of 61 channels| / max |x|: {max(vals):.1e} over 36 recordings " \
               f"(recomputed in test 1: {rec:.1e}); tolerance {tol:.0e}. After float32 rounding (saved file, {rid}): " \
               f"max |mean| = {f32:.1e} uV"


def t5_nan(ctx, cfg):
    out = eeg_io.rpath(cfg, "output")
    n_nonfinite = 0
    for rid in pilot_rids(ctx, cfg):
        x = np.load(out / rid[:5] / rid / "eeg.npy", mmap_mode="r")
        for s in range(0, x.shape[0], 200000):
            n_nonfinite += int((~np.isfinite(x[s: s + 200000])).sum())
    msgs = []
    ok = n_nonfinite == 0
    expect = {"sub03_ses1_reaching_MI": ("hEOG_L", 9276807), "sub03_ses2_reaching_MI": ("vEOG_U", 34)}
    for rid in pilot_rids(ctx, cfg):
        st = pipeline.load_settings(cfg, eeg_io.parse_rid(rid)[0])
        x = np.load(out / rid[:5] / rid / "eeg.npy", mmap_mode="r")
        T = x.shape[0]
        tr = pd.read_csv(out / rid[:5] / rid / "trials.csv", dtype=str, keep_default_na=False)
        if rid not in expect:
            ok &= bool((tr["eye_clean_available"] == "True").all())
            continue
        H, V, avail, _ = eye.eye_signals(cfg, rid, T, ctx.sos, ctx.settle)
        clean, a2 = eye.apply_eye_removal(np.asarray(x, dtype=np.float64), H, V, st.eye_weights)
        k = np.arange(T)
        stop = expect[rid][1]
        want_missing = (10 * k + t250.HALF >= stop) | (k < t250.N_EDGE_OUT) | (10 * k + t250.HALF > 10 * T - 1)
        nan_rows = np.isnan(clean).any(axis=1)
        all_nan_rows = np.isnan(clean).all(axis=1)
        ok_r = (np.array_equal(nan_rows, ~avail) and np.array_equal(nan_rows, all_nan_rows)
                and np.array_equal(~avail, want_missing) and np.isfinite(x[:1000]).all())
        cues = tr["cue_sample_250"].astype(int).to_numpy()
        cs = np.concatenate(([0], np.cumsum(~avail)))
        s0 = np.clip(cues - 750, 0, T)
        s1 = np.clip(cues + 1000, 0, T)
        ok_t = np.array_equal((tr["eye_clean_available"] == "True").to_numpy(), (cs[s1] - cs[s0]) == 0)
        ok &= ok_r and ok_t
        msgs.append(f"{rid} ({expect[rid][0]} valid to sample {stop} at 2500 Hz): eye-cleaned NaN rows "
                    f"{int(nan_rows.sum())} of {T}, exactly where EOG is missing (incl. the 22-sample start edge): "
                    f"{ok_r}; saved EEG finite; trials eye_clean_available False: "
                    f"{int((tr['eye_clean_available'] == 'False').sum())}/{len(tr)} consistent {ok_t}")
    return bool(ok), f"non-finite values in the 36 saved EEG files: {n_nonfinite}; " + "; ".join(msgs) + \
        "; all other recordings: eye_clean_available True for every trial"


def t6_injected(ctx, cfg):
    p = cfg["tests"]["injected"]
    rng = np.random.default_rng(p["seed"])
    n, C, fs = int(p["n_samples"]), 61, ctx.fs
    import scipy.signal as ss
    sos_lp = ss.butter(2, 20.0, "lowpass", fs=fs, output="sos")
    src = ss.sosfilt(sos_lp, rng.standard_normal((n, 20)), axis=0) * 20.0
    clean = src @ rng.standard_normal((20, C)) * 0.3
    clean[:, -1] = 0.0                                                   # FCz-like channel, then average reference
    clean -= clean.mean(axis=1, keepdims=True)
    t = np.arange(n) / fs
    V = np.zeros(n)
    for c0 in rng.uniform(5, n / fs - 5, size=int(n / fs / 3)):           # blinks, ~20 per minute
        V += rng.uniform(150, 400) * np.exp(-0.5 * ((t - c0) / 0.08) ** 2)
    H = np.cumsum(np.where(rng.random(n) < 1.0 / (1.5 * fs), rng.normal(0, 60, n), 0.0))
    H = filters.causal_filter(H, ctx.sos)
    V = filters.causal_filter(V, ctx.sos)
    bH, bV = rng.normal(0, 0.15, C), rng.normal(0, 0.3, C)
    bH -= bH.mean()
    bV -= bV.mean()
    Y = clean + H[:, None] * bH + V[:, None] * bV
    inc = np.ones(n, dtype=bool)
    inc[: ctx.settle] = False
    w = eye.solve_weights(eye.gram(H, V, Y, inc))
    eH = np.max(np.abs(w[1] - bH)) / np.max(np.abs(bH))
    eV = np.max(np.abs(w[2] - bV)) / np.max(np.abs(bV))
    rec, avail = eye.apply_eye_removal(Y, H, V, w)
    resid = rel_diff(rec[inc], clean[inc])
    Hn = H.copy()
    Hn[1000:2000] = np.nan
    rn, an = eye.apply_eye_removal(Y, Hn, V, w)
    ok_nan = bool(np.isnan(rn[1000:2000]).all() and not an[1000:2000].any() and np.isfinite(rn[inc & an]).all())
    tol = p["weights_rel_tol"]
    ok = eH <= tol and eV <= tol and ok_nan
    return bool(ok), f"recovered weights: max error {100 * eH:.3f} % (H), {100 * eV:.3f} % (V) of max |true weight| " \
                     f"(tolerance {100 * tol:.0f} %); cleaned vs true clean EEG max rel diff {resid:.3f}; missing H -> " \
                     f"NaN and eye_clean_available False only there: {ok_nan}"


def t7_session3(cfg):
    log = json.loads((eeg_io.rpath(cfg, "reports") / "pilot_run_log.json").read_text(encoding="utf-8"))
    ver = json.loads((eeg_io.rpath(cfg, "reports") / "verify_run.json").read_text(encoding="utf-8"))
    ses3_run = [p for p in log["opened_data_files"] if "_ses3_" in p]
    refused = []
    for what, fn in (("load_eeg", lambda: eeg_io.load_eeg(cfg, "sub03_ses3_twist_MI")),
                     ("open()", lambda: open(eeg_io.eeg_dir(cfg, "sub03_ses3_twist_MI") / "signal.npy", "rb")),
                     ("np.load EOG", lambda: np.load(eeg_io.eog_dir(cfg, "sub12_ses3_reaching_MI") / "signal.npy")),
                     ("eye_signals", lambda: eye.eye_signals(cfg, "sub23_ses3_reaching_realMove", 10, None, 0))):
        try:
            fn()
            refused.append((what, False))
        except eeg_io.ForbiddenSessionError:
            refused.append((what, True))
    ses3_tests = [p for p in eeg_io.OPENED_DATA_FILES if "_ses3_" in p]
    sig_run = [p for p in log["opened_data_files"] if p.endswith("signal.npy")]
    ok = not ses3_run and not ver["forbidden_session_files_opened"] and all(r for _, r in refused) and not ses3_tests
    return ok, f"pipeline run opened {len(log['opened_data_files'])} data files ({len(sig_run)} signal.npy), " \
               f"session 3: {len(ses3_run)}; verify run: {len(ver['forbidden_session_files_opened'])}; these tests: " \
               f"{len(ses3_tests)}; deliberate attempts refused before opening: {refused}"


def main() -> int:
    cfg = eeg_io.load_config()
    eeg_io.install_session_guard(cfg)
    ctx = pipeline.Context(cfg)
    store = {}
    extra = [("to_250hz impulse", lambda: t_impulse()), ("to_250hz step", lambda: t_step()),
             ("to_250hz gap / missing end", lambda: t_gap()),
             ("to_250hz reproduces the EEG cache", lambda: t_reproduce_cache(cfg)),
             ("EEG loader vs np.load + scale", lambda: t_loader(cfg)),
             ("bad-channel rules fire on injected faults", lambda: t_rules(ctx, cfg)),
             ("spherical-spline repair (leave-one-out)", lambda: t_spline(ctx, cfg))]
    req = [("1 causality (full vs first 60 %)", lambda: t1_causality(ctx, cfg, store)),
           ("2 two runs give identical hashes", lambda: t2_hashes(cfg)),
           ("3 trial rows in = out, original columns unchanged", lambda: t3_trials(ctx, cfg)),
           ("4 mean over 61 channels is zero", lambda: t4_car(ctx, cfg, store)),
           ("5 no NaN in saved EEG; missing EOG -> NaN only in eye-cleaned output", lambda: t5_nan(ctx, cfg)),
           ("6 injected eye signal recovered", lambda: t6_injected(ctx, cfg)),
           ("7 no session-3 signal file opened", lambda: t7_session3(cfg))]
    results = {}
    for group, tests in (("required", req), ("additional", extra)):
        for name, fn in tests:
            t0 = time.time()
            try:
                ok, msg = fn()
            except Exception as ex:          # a crash is a failure, with its reason
                ok, msg = False, f"ERROR {type(ex).__name__}: {ex} | {traceback.format_exc(limit=3)}"
            results[name] = {"group": group, "passed": bool(ok), "detail": msg, "seconds": round(time.time() - t0, 1)}
            print(f"[{'PASS' if ok else 'FAIL'}] {name} ({results[name]['seconds']} s)", flush=True)
    nr = sum(1 for v in results.values() if v["group"] == "required")
    pr = sum(1 for v in results.values() if v["group"] == "required" and v["passed"])
    na = sum(1 for v in results.values() if v["group"] == "additional")
    pa = sum(1 for v in results.values() if v["group"] == "additional" and v["passed"])
    rep = eeg_io.rpath(cfg, "reports")
    (rep / "tests.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    L = ["# Tests (EEG preprocessing v1, stage 1 pilot)", "", f"Required: **{pr}/{nr}** passed. Additional: "
         f"**{pa}/{na}** passed. Generated by `preprocessing/EEG/tests/run_tests.py`.", "",
         "| test | result | detail |", "|---|---|---|"]
    for name, v in results.items():
        L.append(f"| {name} | {'PASS' if v['passed'] else 'FAIL'} | {v['detail'].replace('|', '/')} |")
    (rep / "tests.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"required {pr}/{nr}, additional {pa}/{na}")
    return 0 if pr == nr and pa == na else 1


if __name__ == "__main__":
    sys.exit(main())
