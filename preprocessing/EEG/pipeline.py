"""EEG preprocessing v1: subject settings and per-recording processing (steps 1-7).

Per subject (settings recordings = sessions 1-2, all tasks, both conditions):
  pass A  load -> high-pass -> window log-ptp/SD and correlation-band window sums; then spike limits (step 3),
          bad-channel rules and the fixed repair matrix (step 4)
  pass B  load -> process_recording (steps 2-5) -> EOG eye signals -> trial columns -> save (step 7); accumulate the
          eye-regression cross-products (step 6); then eye weights, cross-session check, subject settings saved.
process_recording() is purely causal given the subject settings: the same function on the first part of a
recording gives the same samples (test 1).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import bad_channels as bcm
import eeg_io
import eye
import filters
import spikes
import to_250hz
from load_data import load_tables, table_paths

CODE_FILES = ("to_250hz.py", "EEG/eeg_io.py", "EEG/filters.py", "EEG/spikes.py", "EEG/bad_channels.py",
              "EEG/eye.py", "EEG/pipeline.py", "EEG/run_pipeline.py")
NEW_TRIAL_COLUMNS = ("hp_settling_overlap", "spike_prep", "spike_prep_n_channels", "spike_action",
                     "spike_action_n_channels", "eye_clean_available")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if not np.isfinite(f):
            raise ValueError("non-finite number in JSON output")
        return f
    return o


# ------------------------------------------------------------------------------------------------ context
class Context:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.config_hash = eeg_io.config_hash(cfg)
        self.code_sha256 = {f: eeg_io.sha256_file(eeg_io.PRE_DIR / f) for f in CODE_FILES}
        inp = cfg["input"]
        self.fs = float(inp["fs_eeg"])
        if abs(to_250hz.LOOKAHEAD_MS - inp["expected_lookahead_ms"]) > 1e-9 or to_250hz.FS_OUT != self.fs:
            raise eeg_io.InputError(f"decimation look-ahead {to_250hz.LOOKAHEAD_MS} ms / rate {to_250hz.FS_OUT}")
        hp = cfg["highpass"]
        if hp["init"] != "first_sample":
            raise eeg_io.InputError("highpass.init must be first_sample")
        self.sos = filters.highpass_sos(cfg, self.fs)
        self.settle = filters.settling_samples(self.sos, self.fs, hp["settling_tolerance"], hp["settling_search_s"])
        self.win = spikes.window_length(cfg, self.fs)
        self.corr_sos = filters.band_sos(cfg["bad_channels"]["corr_band"], self.fs)
        self.corr_settle = filters.settling_samples(self.corr_sos, self.fs, hp["settling_tolerance"],
                                                    hp["settling_search_s"], response="impulse")
        ey = cfg["eye"]
        self.band_sos = {n: filters.band_sos(s, self.fs) for n, s in ey["bands"].items()}
        self.band_settle = {n: filters.settling_samples(s, self.fs, ey["band_settling_tolerance"],
                                                        hp["settling_search_s"], response="impulse")
                            for n, s in self.band_sos.items()}
        if self.corr_settle > self.settle or max(self.band_settle.values()) > self.settle:
            raise eeg_io.InputError("a statistics band filter settles later than the high-pass")
        self.channels60 = list(inp["eeg_channels"])
        if cfg["reference"]["output_position"] != "last":
            raise eeg_io.InputError("reference.output_position must be 'last'")
        self.channels61 = self.channels60 + [cfg["reference"]["channel"]]
        if cfg["reference"]["channel"] in self.channels60:
            raise eeg_io.InputError("the reference channel is among the recorded channels")
        root = eeg_io.rpath(cfg, "tables_root")
        self.tables = load_tables(root)
        self.trials_path = table_paths(root)["trials"]
        self.trials_raw = pd.read_csv(self.trials_path, dtype=str, keep_default_na=False, na_filter=False)
        if list(self.trials_raw.columns) != list(self.tables["trials"].columns) or \
                len(self.trials_raw) != len(self.tables["trials"]):
            raise eeg_io.InputError("raw and typed trial tables disagree")
        self.recs = self.tables["recordings"].set_index("recording_id")

    # ---------------------------------------------------------------------------------------- tables
    def subject_rids(self, subject: int, sessions) -> list:
        r = self.cfg["run"]
        rids = [eeg_io.make_rid(subject, s, t, c) for s in sessions for t in r["tasks"] for c in r["conditions"]]
        missing = [x for x in rids if x not in self.recs.index]
        if missing:
            raise eeg_io.InputError(f"recordings missing from the tables: {missing}")
        return rids

    def kept(self, rid: str):
        if not self.cfg["statistics"]["kept_segment_only"]:
            return None
        row = self.recs.loc[rid]
        return int(row["start_sample_250"]), int(row["end_sample_250"])

    def trials_of(self, rid: str):
        raw = self.trials_raw[self.trials_raw["recording_id"] == rid].reset_index(drop=True)
        typed = self.tables["trials"][self.tables["trials"]["recording_id"] == rid].reset_index(drop=True)
        if len(raw) != len(typed) or len(raw) != int(self.recs.loc[rid, "n_trials"]):
            raise eeg_io.InputError(f"{rid}: trial count mismatch")
        return raw, typed


# ------------------------------------------------------------------------------------------------ settings
@dataclass
class SubjectSettings:
    subject: int
    limit: np.ndarray              # (60,) spike limit (log10 uV) at k
    median: np.ndarray             # (60,)
    mad: np.ndarray                # (60,)
    bad: np.ndarray                # (60,) bool
    repair: np.ndarray             # (60, 60)
    eye_weights: np.ndarray | None = None   # (3, 61)

    @property
    def good(self):
        return ~self.bad


def load_settings(cfg: dict, subject: int) -> SubjectSettings:
    d = eeg_io.rpath(cfg, "output") / f"sub{subject:02d}"
    js = json.loads((d / "subject_settings.json").read_text(encoding="utf-8"))
    if js["config_hash"] != eeg_io.config_hash(cfg):
        raise eeg_io.InputError(f"sub{subject:02d}: saved settings were made with a different config")
    sp = js["spikes"]
    chans = list(cfg["input"]["eeg_channels"])
    bad = np.isin(chans, js["bad_channels"]["bad"])
    return SubjectSettings(subject=subject, limit=np.load(d / "spike_limits.npy"), median=np.array(sp["median"]),
                           mad=np.array(sp["mad"]), bad=bad, repair=np.load(d / "repair_matrix.npy"),
                           eye_weights=np.load(d / "eye_weights.npy"))


# ------------------------------------------------------------------------------------------------ processing
def process_recording(ctx: Context, st: SubjectSettings, eeg60: np.ndarray):
    """Steps 2-5 for one recording (float64 uV, (T, 60)) -> (eeg61 float64, spike mask, log-ptp, car_max)."""
    x = filters.causal_filter(eeg60, ctx.sos)                                 # step 2
    logptp, _ = spikes.window_stats(x, ctx.win, ctx.cfg["spikes"]["ptp_floor_uv"])
    mask = logptp > st.limit[None, :]                                         # step 3
    T = x.shape[0]
    out = np.empty((T, 61))
    if st.bad.any():                                                          # step 4
        out[:, :60] = x @ st.repair.T
    else:
        out[:, :60] = x
    del x
    out[:, 60] = 0.0                                                          # step 5: FCz as a zero channel
    out -= out.mean(axis=1, keepdims=True)
    car = np.abs(out.mean(axis=1)).max() / max(out.max(), -out.min())
    if car > ctx.cfg["tests"]["car_rel_tol"]:
        raise RuntimeError(f"average reference check failed: {car}")
    return out, mask, logptp, float(car)


def trial_columns(ctx: Context, st: SubjectSettings, typed: pd.DataFrame, mask: np.ndarray,
                  available: np.ndarray, T: int) -> pd.DataFrame:
    sp = ctx.cfg["spikes"]
    cues = typed["cue_sample_250"].to_numpy(dtype=np.int64)
    a = int(round(sp["prep_period_s"][0] * ctx.fs))
    b = int(round(sp["action_period_s"][1] * ctx.fs))
    if sp["prep_period_s"][1] != sp["action_period_s"][0]:
        raise eeg_io.InputError("prep and action periods must be contiguous")
    fp, np_ = spikes.trial_flags(cues, mask, st.good, ctx.win, ctx.fs, sp["prep_period_s"])
    fa, na = spikes.trial_flags(cues, mask, st.good, ctx.win, ctx.fs, sp["action_period_s"])
    cs = np.concatenate(([0], np.cumsum(~available, dtype=np.int64)))
    s0 = np.clip(cues + a, 0, T)
    s1 = np.clip(cues + b, 0, T)
    if np.any(s1 <= s0):
        raise eeg_io.InputError("a trial period lies outside the recording")
    eye_ok = (cs[s1] - cs[s0]) == 0
    return pd.DataFrame({"hp_settling_overlap": (cues + a) < ctx.settle, "spike_prep": fp,
                         "spike_prep_n_channels": np_, "spike_action": fa, "spike_action_n_channels": na,
                         "eye_clean_available": eye_ok})


# ------------------------------------------------------------------------------------------------ writer
class Writer:
    """mode 'write': write files atomically and record sha256; mode 'verify': only hash the bytes and compare."""

    def __init__(self, root: Path, mode: str, reference: dict | None = None):
        if mode not in ("write", "verify"):
            raise ValueError(mode)
        self.root, self.mode, self.ref = root, mode, reference or {}
        self.files: dict = {}
        self.mismatches: list = []

    def put(self, rel: str, data) -> str:
        """data: bytes-like (bytes or memoryview)."""
        sha = hashlib.sha256(data).hexdigest()
        if rel in self.files:
            raise RuntimeError(f"{rel} written twice")
        self.files[rel] = sha
        if self.mode == "write":
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".partial")
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, p)
        elif self.ref.get(rel) != sha:
            self.mismatches.append(rel)
        return sha

    def npy(self, rel: str, arr: np.ndarray) -> str:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
        view = buf.getbuffer()                 # no copy of a large array
        try:
            return self.put(rel, view)
        finally:
            view.release()

    def json(self, rel: str, obj) -> str:
        return self.put(rel, (json.dumps(jsonable(obj), indent=1, sort_keys=True) + "\n").encode("utf-8"))

    def csv(self, rel: str, df: pd.DataFrame) -> str:
        return self.put(rel, df.to_csv(index=False, lineterminator="\n").encode("utf-8"))


# ------------------------------------------------------------------------------------------------ pass A
def pass_a(ctx: Context, subject: int, log) -> dict:
    cfg = ctx.cfg
    rids = ctx.subject_rids(subject, cfg["run"]["settings_sessions"])
    if len(rids) != cfg["run"]["expected_recordings_per_subject"]:
        raise eeg_io.InputError(f"sub{subject:02d}: {len(rids)} settings recordings")
    pos = None
    for rid in rids:
        p = eeg_io.read_mnt_pos3d(cfg, rid).T
        if pos is None:
            pos = p
        elif not np.array_equal(p, pos):
            raise eeg_io.InputError(f"{rid}: mnt.pos_3d differs between recordings")
    geo = bcm.Geometry(cfg, pos)
    floor = cfg["spikes"]["ptp_floor_uv"]
    per = []
    for rid in rids:
        rec = eeg_io.load_eeg(cfg, rid)
        x = filters.causal_filter(rec.signal, ctx.sos)
        T = x.shape[0]
        del rec
        logptp, sd = spikes.window_stats(x, ctx.win, floor)
        usable = spikes.usable_windows(T, ctx.win, ctx.settle, ctx.kept(rid))
        xb = filters.causal_filter(x, ctx.corr_sos, init="zero")
        del x
        S1, S2, P = bcm.window_pair_sums(xb, ctx.win, geo.pairs)
        del xb
        per.append({"rid": rid, "session": eeg_io.parse_rid(rid)[1], "T": T, "logptp": logptp, "sd": sd,
                    "usable": usable, "S1": S1, "S2": S2, "P": P})
        log(f"  A {rid}: {T} samples, {int(usable.sum())} usable windows")
    sp = cfg["spikes"]
    pooled = np.concatenate([r["logptp"][r["usable"]] for r in per])
    med, mad, limit = spikes.limits(pooled, sp["k"], sp["mad_to_sd"])
    fails, metrics = [], []
    for r in per:
        flagged = r["logptp"] > limit[None, :]
        m = bcm.recording_failures(cfg, geo, r["sd"], r["usable"], flagged, r["S1"], r["S2"], r["P"], ctx.win)
        fails.append(m["fail"])
        metrics.append(m)
        del r["S1"], r["S2"], r["P"]
    fails = np.stack(fails)
    sessions = np.array([r["session"] for r in per])
    dec = bcm.decide(cfg, fails, sessions)
    R, W = bcm.repair_matrix(cfg, geo, dec["bad"])
    st = SubjectSettings(subject=subject, limit=limit, median=med, mad=mad, bad=dec["bad"], repair=R)
    return {"rids": rids, "geo": geo, "per": per, "pooled_n": pooled.shape[0], "decision": dec,
            "metrics": metrics, "fails": fails, "settings": st, "spline_weights": W}


# ------------------------------------------------------------------------------------------------ pass B
def pass_b(ctx: Context, a: dict, writer: Writer, log) -> dict:
    cfg = ctx.cfg
    st: SubjectSettings = a["settings"]
    vc = [ctx.channels61.index(c) for c in cfg["eye"]["variance_channels"]]
    sessions = sorted(cfg["run"]["settings_sessions"])
    G = {s: np.zeros((64, 64)) for s in sessions}
    Gb = {s: {n: np.zeros((3 + len(vc), 3 + len(vc))) for n in ctx.band_sos} for s in sessions}
    rec_out = []
    sub_dir = f"sub{st.subject:02d}"
    for r in a["per"]:
        rid = r["rid"]
        ses = r["session"]
        rec = eeg_io.load_eeg(cfg, rid)
        eeg_sha = rec.signal_sha256
        eeg61, mask, logptp, car = process_recording(ctx, st, rec.signal)
        del rec
        T = eeg61.shape[0]
        if not np.array_equal(logptp, r["logptp"]):
            raise RuntimeError(f"{rid}: pass B log-ptp differs from pass A")
        e250, einfo = eye.load_eog_250(cfg, rid, T)
        H, V, avail, esett = eye.hv_from_250(e250, ctx.sos, ctx.settle)
        del e250
        usable = r["usable"]
        win_flag = mask[:, st.good].any(axis=1)
        inc = np.repeat(usable & ~win_flag, ctx.win)[:T] & avail & ~esett
        G[ses] += eye.gram(H, V, eeg61, inc)
        for n, bs in ctx.band_sos.items():
            Hb, hs = filters.causal_filter_runs(H, bs, ctx.band_settle[n], init="zero")
            Vb, vs = filters.causal_filter_runs(V, bs, ctx.band_settle[n], init="zero")
            Yb = filters.causal_filter(eeg61[:, vc], bs, init="zero")
            Gb[ses][n] += eye.gram(Hb, Vb, Yb, inc & ~hs & ~vs)
        nf = T // ctx.win
        vptp = np.full(mask.shape[0], np.nan)
        Vw = V[: nf * ctx.win].reshape(nf, ctx.win)
        vptp[:nf] = Vw.max(axis=1) - Vw.min(axis=1)                          # NaN where V is missing
        raw, typed = ctx.trials_of(rid)
        newcols = trial_columns(ctx, st, typed, mask, avail, T)
        out_trials = pd.concat([raw, newcols.astype(object).map(str)], axis=1)
        rel = f"{sub_dir}/{rid}"
        files = {"eeg.npy": writer.npy(f"{rel}/eeg.npy", eeg61.astype(np.float32)),
                 "spike_mask.npy": writer.npy(f"{rel}/spike_mask.npy", mask),
                 "spike_logptp.npy": writer.npy(f"{rel}/spike_logptp.npy", logptp.astype(np.float32)),
                 "trials.csv": writer.csv(f"{rel}/trials.csv", out_trials)}
        subj, sess, task, cond = eeg_io.parse_rid(rid)
        info = {
            "recording_id": rid, "subject": subj, "session": sess, "task": task, "condition": cond,
            "pipeline": "preprocessing/EEG eeg_v1", "config_hash": ctx.config_hash, "code_sha256": ctx.code_sha256,
            "eeg": {"file": "eeg.npy", "dtype": "float32", "layout": "time x channel", "units": "uV",
                    "shape": [T, 61], "channels": ctx.channels61, "fs": ctx.fs,
                    "steps": "cache (250 Hz) -> causal Butterworth high-pass -> spherical-spline repair of the "
                             "subject's bad channels -> FCz added as 0 -> average of the 61 channels subtracted; "
                             "eye removal NOT applied",
                    "lookahead_ms": to_250hz.LOOKAHEAD_MS,
                    "lookahead_note": "all look-ahead comes from the cache's 441-tap linear-phase decimation FIR "
                                      "(220 samples at 2500 Hz); every step of this pipeline is causal",
                    "car_max_abs_mean_rel_float64": car,
                    "finite": bool(np.isfinite(eeg61).all())},
            "highpass": {"order": cfg["highpass"]["order"], "cutoff_hz": cfg["highpass"]["cutoff_hz"],
                         "settling_samples": ctx.settle, "settling_s": ctx.settle / ctx.fs},
            "bad_channels_repaired": [c for c, b in zip(ctx.channels60, st.bad) if b],
            "spikes": {"file_mask": "spike_mask.npy", "file_logptp": "spike_logptp.npy", "k": cfg["spikes"]["k"],
                       "window_samples": ctx.win, "n_windows": int(mask.shape[0]),
                       "last_window_partial": bool(T % ctx.win != 0), "channels": ctx.channels60,
                       "flagged_cells_usable_pct": float(100 * mask[usable].mean()),
                       "limits": "../subject_settings.json"},
            "eog": {**einfo, "eye_clean_available_fraction": float(avail.mean())},
            "trials": {"file": "trials.csv", "n": int(len(out_trials)), "new_columns": list(NEW_TRIAL_COLUMNS)},
            "input": {"eeg_signal_sha256": eeg_sha},
            "files_sha256": files,
        }
        writer.json(f"{rel}/info.json", info)
        if not info["eeg"]["finite"]:
            raise RuntimeError(f"{rid}: non-finite EEG output")
        rec_out.append({"rid": rid, "session": ses, "T": T, "mask": mask, "usable": usable, "vptp": vptp,
                        "logptp": logptp, "trial_cols": newcols, "n_trials": len(out_trials),
                        "n_included": int(inc.sum()), "car": car, "eye_avail": float(avail.mean())})
        log(f"  B {rid}: saved; flagged cells {info['spikes']['flagged_cells_usable_pct']:.3f} %, "
            f"eye-fit samples {int(inc.sum())}, EOG available {avail.mean():.4f}")
        del eeg61, H, V
    return {"G": G, "Gb": Gb, "records": rec_out, "vc": vc}


# ------------------------------------------------------------------------------------------------ finalize
def finalize_subject(ctx: Context, a: dict, b: dict, writer: Writer) -> dict:
    """Eye weights (sessions pooled), cross-session check, spike/blink summary; save the subject settings."""
    cfg = ctx.cfg
    st: SubjectSettings = a["settings"]
    G, Gb, vc = b["G"], b["Gb"], b["vc"]
    sessions = sorted(G)
    st.eye_weights = eye.solve_weights(sum(G.values()))
    ch61 = ctx.channels61
    fr = [ch61.index(c) for c in cfg["eye"]["frontal_channels"]]
    cross = {}
    for tr in sessions:              # learn on tr, test on te; tr == te is the within-session reference
        for te in sessions:
            wt = eye.solve_weights(G[tr])
            ev = eye.evaluate(G[te], wt, fr + vc)
            cross[f"learn_ses{tr}_test_ses{te}"] = {
                "frontal": {ch61[c]: {k: ev[c][k] for k in ("r_V_before", "r_V_after", "r_H_before", "r_H_after")}
                            for c in fr},
                "variance_removed_pct": {
                    "broadband": {ch61[c]: ev[c]["var_removed_pct"] for c in vc},
                    **{n: dict(zip([ch61[c] for c in vc],
                                   eye.band_variance_removed(Gb[te][n], wt[1, vc], wt[2, vc]).tolist()))
                       for n in ctx.band_sos}},
                "n_test_samples": int(G[te][0, 0])}
    w = st.eye_weights
    wsum = np.abs(w.sum(axis=1)) / np.abs(w).max(axis=1)

    # spikes for several k, and coincidence with large vertical EOG deflections
    sp = cfg["spikes"]
    good = st.good
    recs = b["records"]
    vptp_all = np.concatenate([r["vptp"][r["usable"]] for r in recs])
    vthr = float(np.nanpercentile(vptp_all, sp["large_veog_percentile"]))
    fr60 = [ctx.channels60.index(c) for c in cfg["eye"]["frontal_channels"]]
    by_k = {}
    for k in sp["k_report"]:
        lim = st.median + k * sp["mad_to_sd"] * st.mad
        cells = cells_good = n_win = n_flag_win = n_big = n_flag_win_veog = 0
        fr_cells = 0
        for r in recs:
            u = r["usable"]
            m = r["logptp"][u] > lim[None, :]
            cells += m.sum()
            cells_good += m[:, good].sum()
            fr_cells += m[:, fr60].sum()
            fw = m[:, good].any(axis=1)
            v = r["vptp"][u]
            ok = np.isfinite(v)
            n_win += u.sum()
            n_flag_win += fw.sum()
            n_flag_win_veog += (fw & ok).sum()
            n_big += (fw & ok & (v > vthr)).sum()
        n_cells = n_win * 60
        by_k[str(k)] = {"flagged_cells_pct_all_channels": 100 * cells / n_cells,
                        "flagged_cells_pct_good_channels": 100 * cells_good / (n_win * good.sum()),
                        "flagged_windows_pct": 100 * n_flag_win / n_win, "flagged_windows": int(n_flag_win),
                        "flagged_windows_with_veog": int(n_flag_win_veog),
                        "flagged_windows_large_veog": int(n_big),
                        "flagged_windows_large_veog_pct": 100 * n_big / max(n_flag_win_veog, 1),
                        "frontal_share_of_flagged_cells_pct": 100 * fr_cells / max(cells, 1)}
    tc = pd.concat([r["trial_cols"] for r in recs])
    trials = {"n": int(len(tc)), "spike_prep": int(tc["spike_prep"].sum()),
              "spike_action": int(tc["spike_action"].sum()),
              "spike_either": int((tc["spike_prep"] | tc["spike_action"]).sum()),
              "hp_settling_overlap": int(tc["hp_settling_overlap"].sum()),
              "eye_clean_unavailable": int((~tc["eye_clean_available"]).sum())}

    dec = a["decision"]
    geo = a["geo"]
    ch60 = ctx.channels60
    rule_counts = {ch60[c]: dict(zip(bcm.RULES, dec["rule_counts"][c].tolist()))
                   for c in range(60) if dec["n_fail"][c] > 0}
    met = a["metrics"]
    bad_info = {
        "bad": [ch60[c] for c in np.nonzero(st.bad)[0]],
        "n_bad": int(st.bad.sum()),
        "more_than_limit": bool(st.bad.sum() > cfg["bad_channels"]["report_if_more_than"]),
        "fail_one_session_only": [ch60[c] for c in np.nonzero(dec["one_session"])[0]],
        "failing_recordings_per_channel": {ch60[c]: int(dec["n_fail"][c]) for c in range(60) if dec["n_fail"][c]},
        "rule_counts": rule_counts,
        "session_fail": {str(s): [ch60[c] for c in np.nonzero(v)[0]] for s, v in dec["session_fail"].items()},
        "near_reference_exempt_low_amplitude": [ch60[c] for c in np.nonzero(geo.near_ref)[0]],
        "neighbours": {ch60[c]: [ch60[j] for j in np.nonzero(geo.neigh[c])[0]] for c in range(60)},
        "per_recording": {r["rid"]: {"failing": {ch60[c]: [bcm.RULES[j] for j in np.nonzero(m["fail"][c])[0]]
                                                 for c in np.nonzero(m["fail"].any(axis=1))[0]},
                                     "min_max_neighbour_r": float(m["max_neighbour_r"].min()),
                                     "ratio_range": [float(m["ratio"].min()), float(m["ratio"].max())],
                                     "min_median_sd_uv": float(m["median_sd"].min()),
                                     "max_spike_fraction": float(m["spike_fraction"].max())}
                          for r, m in zip(a["per"], met)},
        "positions": "mnt.pos_3d from the source files (meta.npz; BBCI montage on the unit sphere); FCz added with "
                     "the BBCI calc_pos_ext_10_10 formula (it is not in the files)",
        "repair": {"method": "spherical splines (Perrin et al. 1989)", "stiffness": cfg["spline"]["stiffness"],
                   "n_legendre_terms": cfg["spline"]["n_legendre_terms"], "alpha": cfg["spline"]["alpha"],
                   "sources": [ch60[c] for c in np.nonzero(good)[0]]
                   + ([cfg["reference"]["channel"]] if cfg["spline"]["reference_as_source"] else []),
                   "matrix_file": "repair_matrix.npy (60 x 60; x_repaired = x @ R.T, FCz-referenced input)"},
    }
    sub_dir = f"sub{st.subject:02d}"
    files = {"repair_matrix.npy": writer.npy(f"{sub_dir}/repair_matrix.npy", st.repair),
             "spike_limits.npy": writer.npy(f"{sub_dir}/spike_limits.npy", st.limit),
             "eye_weights.npy": writer.npy(f"{sub_dir}/eye_weights.npy", st.eye_weights)}
    settings = {
        "subject": st.subject, "config_hash": ctx.config_hash, "code_sha256": ctx.code_sha256,
        "settings_recordings": a["rids"],
        "highpass": {"settling_samples": ctx.settle, "settling_s": ctx.settle / ctx.fs},
        "spikes": {"k": sp["k"], "window_samples": ctx.win, "channels": ch60, "median": st.median, "mad": st.mad,
                   "limit_log10_uv": st.limit, "limit_uv": 10 ** st.limit, "n_pooled_windows": a["pooled_n"],
                   "by_k": by_k, "large_veog_ptp_threshold_uv": vthr,
                   "large_veog_definition": f"V window peak-to-peak above the subject's "
                                            f"{sp['large_veog_percentile']}th percentile (usable windows)"},
        "bad_channels": bad_info,
        "eye": {"weights_file": "eye_weights.npy", "rows": ["intercept", "H", "V"], "channels": ch61,
                "weights": w, "fit_samples_per_session": {str(s): int(G[s][0, 0]) for s in sessions},
                "sum_over_channels_rel": wsum, "cross_session": cross,
                "apply": "clean = eeg - H*w[1] - V*w[2] (intercept not subtracted); NaN where EOG is missing"},
        "trials": trials,
        "files_sha256": files,
    }
    writer.json(f"{sub_dir}/subject_settings.json", settings)
    return settings
