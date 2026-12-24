"""EEG preprocessing v1, stage 2 Part A: all subjects, sessions 1-3, steps 1-5 with the stage 1 settings unchanged.

The stage 1 code (eeg_io, filters, spikes, bad_channels, pipeline) is imported and not modified; this module only
orchestrates it for the full data set. Phases (run_stage2.py):

  settings  per subject, from the settings sessions (1-2) only: spike limits (k = 6), bad channels and the fixed
            repair matrix (pipeline.pass_a, unchanged). During this phase the process-wide audit hook refuses to open
            any data file of another session, and the files it opened are recorded. A subject with more than
            run.max_bad_channels bad channels is marked skipped and not processed.
  process   every recording of the non-skipped subjects (sessions 1-3): pipeline.process_recording (steps 2-5,
            unchanged), the subject's fixed settings applied unchanged to session 3; saved as in stage 1, plus the
            trial column prep_in_settling. Resumable: a finished recording is skipped only if its info.json has the
            current config hash and settings digest and every file's sha256 matches its info.json entry.
            No eye weights and no eye-cleaned EEG are saved.
  seal      the bad-channel rules (unchanged) on every session-3 recording, with the subject's sessions 1-2 spike
            limits, written to paths.sealed_channel_quality. Never printed, summarised or used.
  finish    checks every recording, writes manifest.json and the run log.

Session 3 is processed and saved, but no signal statistic of it is printed, plotted or summarised: for session-3
recordings the console and the logs show only integrity (files, rows, hashes), and their info.json has no
flagged-cell or EOG-availability fractions.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import bad_channels as bcm
import eeg_io
import eye
import filters
import pipeline
import spikes
import to_250hz

STAGE2_CONFIG = eeg_io.EEG_DIR / "config_stage2.yaml"
STEP_SECTIONS = ("input", "reference", "highpass", "statistics", "spikes", "bad_channels", "spline", "eye")
PART_A_KEYS = {"paths": {"output", "reports", "stage1_output", "sealed_channel_quality"}, "run": None, "tests": None}
STAGE2_CODE = ("EEG/stage2.py", "EEG/run_stage2.py")
REC_FILES = ("eeg.npy", "spike_mask.npy", "spike_logptp.npy", "trials.csv")
SUBJECT_FILES = ("repair_matrix.npy", "spike_limits.npy")
NEW_TRIAL_COLUMNS = pipeline.NEW_TRIAL_COLUMNS + ("prep_in_settling",)


# ------------------------------------------------------------------------------------------------ config
def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_configs(path: Path = STAGE2_CONFIG):
    """(base, cfg_a, cfg_b): config.yaml, the Part A config and the Part B config."""
    with open(path, encoding="utf-8") as f:
        s2 = yaml.safe_load(f)
    if not isinstance(s2, dict) or s2.get("version") != "eeg_v1_stage2":
        raise eeg_io.InputError(f"{path}: not an eeg_v1_stage2 config")
    if set(s2) != {"version", "base", "part_a", "part_b"}:
        raise eeg_io.InputError(f"{path}: unexpected top-level keys {sorted(s2)}")
    base = eeg_io.load_config(eeg_io.EEG_DIR / s2["base"])
    pa = s2["part_a"]
    for k, v in pa.items():
        if k not in PART_A_KEYS:
            raise eeg_io.InputError(f"{path}: part_a may not set {k!r} (steps 1-5 settings come from the base)")
        allowed = PART_A_KEYS[k]
        if allowed is not None and not set(v) <= allowed:
            raise eeg_io.InputError(f"{path}: part_a.{k} may only set {sorted(allowed)}")
    for k in pa.get("tests", {}):
        if k in base["tests"]:
            raise eeg_io.InputError(f"{path}: part_a.tests may not change the base test setting {k!r}")
    cfg_a = deep_merge(base, pa)
    cfg_a["stage"] = "stage2_part_a"
    for sec in STEP_SECTIONS:
        if cfg_a[sec] != base[sec]:
            raise eeg_io.InputError(f"step settings {sec!r} differ from the base config")
    cfg_b = copy.deepcopy(cfg_a)
    cfg_b["part_b"] = copy.deepcopy(s2["part_b"])
    cfg_b["stage"] = "stage2_part_b"
    cfg_b["run"]["sessions"] = list(s2["part_b"]["sessions"])                    # Part B: sessions 1-2 only;
    cfg_b["run"]["forbidden_sessions"] = list(s2["part_b"]["forbidden_sessions"])  # eeg_io refuses session 3
    if set(cfg_b["run"]["sessions"]) & set(cfg_b["run"]["forbidden_sessions"]):
        raise eeg_io.InputError("part_b: a session is both used and forbidden")
    return base, cfg_a, cfg_b


def causality_rids(cfg_a: dict, subjects) -> list:
    """The random session 1-2 recordings of the causality tests (Part A test and Part B C/D test)."""
    t = cfg_a["tests"]
    r = cfg_a["run"]
    pool = sorted(eeg_io.make_rid(s, ses, task, cond) for s in subjects for ses in t["causality_sessions"]
                  for task in r["tasks"] for cond in r["conditions"])
    rng = np.random.default_rng(t["causality_seed"])
    return [pool[i] for i in sorted(rng.choice(len(pool), size=t["causality_n_recordings"], replace=False))]


# ------------------------------------------------------------------------------------------------ session guard
DATASET_SESSIONS = frozenset({1, 2, 3})


@contextlib.contextmanager
def only_sessions(cfg: dict, allowed):
    """Inside the block the audit hook refuses to open any data file of a session not in `allowed`.
    Yields a list that receives every data file opened in the block (paths, '/' separated)."""
    eeg_io.install_session_guard(cfg)
    old = eeg_io._GUARD["forbidden"]
    eeg_io._GUARD["forbidden"] = frozenset(old | (DATASET_SESSIONS - set(int(s) for s in allowed)))
    start = len(eeg_io.OPENED_DATA_FILES)
    opened: list = []
    try:
        yield opened
    finally:
        eeg_io._GUARD["forbidden"] = old
        opened.extend(eeg_io.OPENED_DATA_FILES[start:])


def sessions_of_paths(paths) -> dict:
    """{session: number of opened files whose path names a recording of that session}."""
    out: dict = {}
    for p in paths:
        m = eeg_io.SES_IN_PATH_RE.search(p)
        if m:
            s = int(m.group(1))
            out[s] = out.get(s, 0) + 1
    return out


# ------------------------------------------------------------------------------------------------ context
class Stage2:
    def __init__(self, cfg_a: dict):
        self.cfg = cfg_a
        self.ctx = pipeline.Context(cfg_a)
        self.ctx.code_sha256 = {**self.ctx.code_sha256,
                                **{f: eeg_io.sha256_file(eeg_io.PRE_DIR / f) for f in STAGE2_CODE}}
        self.out = eeg_io.rpath(cfg_a, "output")
        self.reports = eeg_io.rpath(cfg_a, "reports")
        self.run = cfg_a["run"]

    def rids(self, subject: int, sessions=None) -> list:
        return self.ctx.subject_rids(subject, sessions if sessions is not None else self.run["sessions"])

    def sub_dir(self, subject: int) -> Path:
        return self.out / f"sub{subject:02d}"


def settings_digest(files_sha: dict, bad: list) -> str:
    return hashlib.sha256(json.dumps({"files": files_sha, "bad": list(bad)}, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ settings
def spike_summary(cfg: dict, per: list, st: pipeline.SubjectSettings) -> dict:
    """Flagged cells / windows at each k of spikes.k_report, usable windows of the settings recordings."""
    sp = cfg["spikes"]
    good = st.good
    out = {}
    for k in sp["k_report"]:
        lim = st.median + k * sp["mad_to_sd"] * st.mad
        cells = cells_good = n_win = n_flag_win = 0
        for r in per:
            m = r["logptp"][r["usable"]] > lim[None, :]
            cells += int(m.sum())
            cells_good += int(m[:, good].sum())
            n_win += int(m.shape[0])
            n_flag_win += int(m[:, good].any(axis=1).sum())
        out[str(k)] = {"flagged_cells_pct_all_channels": 100.0 * cells / (n_win * 60),
                       "flagged_cells_pct_good_channels": 100.0 * cells_good / (n_win * int(good.sum())),
                       "flagged_windows_pct": 100.0 * n_flag_win / n_win, "flagged_windows": n_flag_win,
                       "usable_windows": n_win}
    return out


def bad_channel_info(cfg: dict, ctx: pipeline.Context, a: dict) -> dict:
    """Same content as stage 1's subject settings (finalize_subject), without the eye part."""
    st, dec, geo, met = a["settings"], a["decision"], a["geo"], a["metrics"]
    ch60 = ctx.channels60
    return {
        "bad": [ch60[c] for c in np.nonzero(st.bad)[0]],
        "n_bad": int(st.bad.sum()),
        "more_than_limit": bool(st.bad.sum() > cfg["bad_channels"]["report_if_more_than"]),
        "fail_one_session_only": [ch60[c] for c in np.nonzero(dec["one_session"])[0]],
        "failing_recordings_per_channel": {ch60[c]: int(dec["n_fail"][c]) for c in range(60) if dec["n_fail"][c]},
        "rule_counts": {ch60[c]: dict(zip(bcm.RULES, dec["rule_counts"][c].tolist()))
                        for c in range(60) if dec["n_fail"][c] > 0},
        "session_fail": {str(s): [ch60[c] for c in np.nonzero(v)[0]] for s, v in dec["session_fail"].items()},
        "near_reference_exempt_low_amplitude": [ch60[c] for c in np.nonzero(geo.near_ref)[0]],
        "per_recording": {r["rid"]: {"failing": {ch60[c]: [bcm.RULES[j] for j in np.nonzero(m["fail"][c])[0]]
                                                 for c in np.nonzero(m["fail"].any(axis=1))[0]},
                                     "min_max_neighbour_r": float(m["max_neighbour_r"].min()),
                                     "ratio_range": [float(m["ratio"].min()), float(m["ratio"].max())],
                                     "min_median_sd_uv": float(m["median_sd"].min()),
                                     "max_spike_fraction": float(m["spike_fraction"].max())}
                          for r, m in zip(a["per"], met)},
        "repair": {"method": "spherical splines (Perrin et al. 1989)", "stiffness": cfg["spline"]["stiffness"],
                   "n_legendre_terms": cfg["spline"]["n_legendre_terms"], "alpha": cfg["spline"]["alpha"],
                   "sources": [ch60[c] for c in np.nonzero(st.good)[0]]
                   + ([cfg["reference"]["channel"]] if cfg["spline"]["reference_as_source"] else []),
                   "matrix_file": "repair_matrix.npy (60 x 60; x_repaired = x @ R.T, FCz-referenced input)"},
    }


def load_subject_settings(s2: Stage2, subject: int):
    """(SubjectSettings, settings json) if valid saved settings exist for the current config, else None."""
    d = s2.sub_dir(subject)
    p = d / "subject_settings.json"
    if not p.exists():
        return None
    js = json.loads(p.read_text(encoding="utf-8"))
    if js.get("config_hash") != s2.ctx.config_hash:
        return None
    files = js.get("files_sha256", {})
    if set(files) != set(SUBJECT_FILES):
        return None
    for f, sha in files.items():
        if not (d / f).exists() or eeg_io.sha256_file(d / f) != sha:
            return None
    if settings_digest(files, js["bad_channels"]["bad"]) != js.get("settings_digest"):
        return None
    chans = s2.ctx.channels60
    bad = np.isin(chans, js["bad_channels"]["bad"])
    st = pipeline.SubjectSettings(subject=subject, limit=np.load(d / "spike_limits.npy"),
                                  median=np.array(js["spikes"]["median"]), mad=np.array(js["spikes"]["mad"]),
                                  bad=bad, repair=np.load(d / "repair_matrix.npy"))
    if st.limit.shape != (60,) or st.repair.shape != (60, 60):
        raise eeg_io.InputError(f"sub{subject:02d}: saved settings have unexpected shapes")
    return st, js


def settings_subject(s2: Stage2, subject: int, log) -> dict:
    """Learn (or reuse valid saved) settings of one subject from the settings sessions only."""
    have = load_subject_settings(s2, subject)
    if have is not None:
        log(f"sub{subject:02d}: settings valid on disk (config hash and checksums match), reused")
        return have[1]
    cfg, ctx = s2.cfg, s2.ctx
    allowed = cfg["run"]["settings_sessions"]
    t0 = time.time()
    with only_sessions(cfg, allowed) as opened:
        a = pipeline.pass_a(ctx, subject, log)
    other = {s: n for s, n in sessions_of_paths(opened).items() if s not in allowed}
    if other:
        raise RuntimeError(f"sub{subject:02d}: settings phase opened files of sessions {other}")
    st: pipeline.SubjectSettings = a["settings"]
    n_bad = int(st.bad.sum())
    skipped = n_bad > cfg["run"]["max_bad_channels"]
    writer = pipeline.Writer(s2.out, "write")
    sub = f"sub{subject:02d}"
    files = {"repair_matrix.npy": writer.npy(f"{sub}/repair_matrix.npy", st.repair),
             "spike_limits.npy": writer.npy(f"{sub}/spike_limits.npy", st.limit)}
    bad_info = bad_channel_info(cfg, ctx, a)
    sp = cfg["spikes"]
    js = {
        "subject": subject, "stage": "stage2_part_a", "config_hash": ctx.config_hash,
        "code_sha256": ctx.code_sha256, "settings_recordings": a["rids"],
        "settings_sessions": list(allowed),
        "skipped": skipped,
        "skipped_reason": f"{n_bad} bad channels > {cfg['run']['max_bad_channels']}" if skipped else None,
        "highpass": {"settling_samples": ctx.settle, "settling_s": ctx.settle / ctx.fs},
        "spikes": {"k": sp["k"], "window_samples": ctx.win, "channels": ctx.channels60, "median": st.median,
                   "mad": st.mad, "limit_log10_uv": st.limit, "limit_uv": 10 ** st.limit,
                   "n_pooled_windows": a["pooled_n"], "by_k": spike_summary(cfg, a["per"], st)},
        "bad_channels": bad_info,
        "eye": "stage 2 Part A: no eye weights saved (Part B compares methods; the final choice is open)",
        "audit": {"data_files_opened": len(opened), "sessions_of_opened_files": sessions_of_paths(opened),
                  "forbidden_in_phase": sorted(DATASET_SESSIONS - set(allowed))},
        "files_sha256": files,
        "settings_digest": settings_digest(files, bad_info["bad"]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    writer.json(f"{sub}/subject_settings.json", js)
    log(f"sub{subject:02d}: bad {bad_info['bad']} ({n_bad}){'  SKIPPED' if skipped else ''}; "
        f"k=6 flagged cells {js['spikes']['by_k']['6.0']['flagged_cells_pct_good_channels']:.3f} % (good ch.), "
        f"windows {js['spikes']['by_k']['6.0']['flagged_windows_pct']:.2f} % ({js['elapsed_s']} s)")
    return json.loads((s2.sub_dir(subject) / "subject_settings.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ process
def prep_in_settling(ctx: pipeline.Context, typed: pd.DataFrame) -> np.ndarray:
    """True if any sample of the preparation period [cue-3 s, cue) lies in the high-pass settling time [0, settle)."""
    a, b = (int(round(p * ctx.fs)) for p in ctx.cfg["spikes"]["prep_period_s"])
    cues = typed["cue_sample_250"].to_numpy(dtype=np.int64)
    start, stop = cues + a, cues + b                       # [start, stop)
    return (start < ctx.settle) & (stop > 0) & (stop > start)


def finished(s2: Stage2, rid: str, digest: str) -> bool:
    d = s2.out / rid[:5] / rid
    p = d / "info.json"
    if not p.exists():
        return False
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    if info.get("config_hash") != s2.ctx.config_hash or info.get("settings_digest") != digest:
        return False
    files = info.get("files_sha256", {})
    if set(files) != set(REC_FILES):
        return False
    return all((d / f).exists() and eeg_io.sha256_file(d / f) == sha for f, sha in files.items())


def montage(cfg: dict, rid: str) -> np.ndarray:
    return eeg_io.read_mnt_pos3d(cfg, rid).T


def process_one(s2: Stage2, st: pipeline.SubjectSettings, sjs: dict, rid: str, pos_ref: np.ndarray, log) -> str:
    cfg, ctx = s2.cfg, s2.ctx
    digest = sjs["settings_digest"]
    if finished(s2, rid, digest):
        return "kept"
    subj, sess, task, cond = eeg_io.parse_rid(rid)
    sealed = sess not in cfg["run"]["settings_sessions"]
    if not np.array_equal(montage(cfg, rid), pos_ref):
        raise eeg_io.InputError(f"{rid}: mnt.pos_3d differs from the settings recordings")
    rec = eeg_io.load_eeg(cfg, rid)
    eeg_sha = rec.signal_sha256
    eeg61, mask, logptp, car = pipeline.process_recording(ctx, st, rec.signal)
    del rec
    T = eeg61.shape[0]
    e250, einfo = eye.load_eog_250(cfg, rid, T)
    _, _, avail, _ = eye.hv_from_250(e250, ctx.sos, ctx.settle)
    del e250
    raw, typed = ctx.trials_of(rid)
    newcols = pipeline.trial_columns(ctx, st, typed, mask, avail, T)
    newcols["prep_in_settling"] = prep_in_settling(ctx, typed)
    out_trials = pd.concat([raw, newcols.astype(object).map(str)], axis=1)
    finite = bool(np.isfinite(eeg61).all())
    if not finite:
        raise RuntimeError(f"{rid}: non-finite EEG output")
    writer = pipeline.Writer(s2.out, "write")
    rel = f"{rid[:5]}/{rid}"
    files = {"eeg.npy": writer.npy(f"{rel}/eeg.npy", eeg61.astype(np.float32)),
             "spike_mask.npy": writer.npy(f"{rel}/spike_mask.npy", mask),
             "spike_logptp.npy": writer.npy(f"{rel}/spike_logptp.npy", logptp.astype(np.float32)),
             "trials.csv": writer.csv(f"{rel}/trials.csv", out_trials)}
    usable = spikes.usable_windows(T, ctx.win, ctx.settle, ctx.kept(rid))
    spk = {"file_mask": "spike_mask.npy", "file_logptp": "spike_logptp.npy", "k": cfg["spikes"]["k"],
           "window_samples": ctx.win, "n_windows": int(mask.shape[0]), "last_window_partial": bool(T % ctx.win),
           "channels": ctx.channels60, "limits": "../spike_limits.npy (sessions 1-2)"}
    eog = dict(einfo)
    if sealed:
        spk["statistics"] = "sealed (session 3): not summarised"
    else:
        spk["flagged_cells_usable_pct"] = float(100 * mask[usable].mean())
        eog["eye_clean_available_fraction"] = float(avail.mean())
    info = {
        "recording_id": rid, "subject": subj, "session": sess, "task": task, "condition": cond,
        "pipeline": "preprocessing/EEG eeg_v1 (stage 2 Part A: steps 1-5, stage 1 settings)",
        "config_hash": ctx.config_hash, "code_sha256": ctx.code_sha256,
        "settings_digest": digest, "settings": "../subject_settings.json (learned from sessions 1-2 only)",
        "eeg": {"file": "eeg.npy", "dtype": "float32", "layout": "time x channel", "units": "uV",
                "shape": [T, 61], "channels": ctx.channels61, "fs": ctx.fs,
                "steps": "cache (250 Hz) -> causal Butterworth high-pass -> spherical-spline repair of the "
                         "subject's bad channels -> FCz added as 0 -> average of the 61 channels subtracted; "
                         "eye removal NOT applied",
                "lookahead_ms": to_250hz.LOOKAHEAD_MS,
                "lookahead_note": "all look-ahead comes from the cache's 441-tap linear-phase decimation FIR "
                                  "(220 samples at 2500 Hz); every step of this pipeline is causal",
                "car_max_abs_mean_rel_float64": car, "finite": finite},
        "highpass": {"order": cfg["highpass"]["order"], "cutoff_hz": cfg["highpass"]["cutoff_hz"],
                     "settling_samples": ctx.settle, "settling_s": ctx.settle / ctx.fs},
        "bad_channels_repaired": [c for c, b in zip(ctx.channels60, st.bad) if b],
        "spikes": spk,
        "eog": eog,
        "eye_removal": "not applied; no eye weights saved in stage 2 Part A",
        "trials": {"file": "trials.csv", "n": int(len(out_trials)), "new_columns": list(NEW_TRIAL_COLUMNS)},
        "input": {"eeg_signal_sha256": eeg_sha},
        "files_sha256": files,
    }
    writer.json(f"{rel}/info.json", info)              # written last: marks the recording as finished
    if sealed:
        log(f"  {rid}: saved ({len(files) + 1} files, {len(out_trials)} trial rows)")
    else:
        log(f"  {rid}: saved; flagged cells {spk['flagged_cells_usable_pct']:.3f} %, "
            f"EOG available {avail.mean():.4f}, {len(out_trials)} trial rows")
    return "written"


def process_subject(s2: Stage2, subject: int, log) -> dict:
    have = load_subject_settings(s2, subject)
    if have is None:
        raise RuntimeError(f"sub{subject:02d}: no valid settings; run the settings phase first")
    st, sjs = have
    if sjs["skipped"]:
        log(f"sub{subject:02d}: skipped ({sjs['skipped_reason']})")
        return {"skipped": True}
    pos_ref = montage(s2.cfg, sjs["settings_recordings"][0])
    status = {}
    t0 = time.time()
    for rid in s2.rids(subject):
        ts = time.time()
        status[rid] = process_one(s2, st, sjs, rid, pos_ref, log)
        if status[rid] == "kept":
            log(f"  {rid}: finished file set verified (config hash, settings digest, sha256), kept")
        status[rid + ":s"] = round(time.time() - ts, 1)
    n_w = sum(1 for k, v in status.items() if v == "written")
    log(f"sub{subject:02d}: {n_w} written, {sum(1 for v in status.values() if v == 'kept')} kept "
        f"({time.time() - t0:.0f} s)")
    return status


# ------------------------------------------------------------------------------------------------ seal
SEAL_COLUMNS = ("level", "subject", "recording_id", "channel", "status", "flat", "amplitude", "correlation", "spikes",
                "any_rule", "median_sd_uv", "neighbour_ratio", "max_neighbour_r", "spike_fraction",
                "n_usable_windows", "n_recordings_evaluated", "n_recordings_failing", "bad_by_rule")


def seal_subject(s2: Stage2, subject: int) -> list:
    """Bad-channel rules on the subject's session-3 recordings (sessions 1-2 spike limits). Returns CSV rows."""
    cfg, ctx = s2.cfg, s2.ctx
    st, sjs = load_subject_settings(s2, subject)
    geo = bcm.Geometry(cfg, montage(cfg, sjs["settings_recordings"][0]))
    ses_eval = [s for s in cfg["run"]["sessions"] if s not in cfg["run"]["settings_sessions"]]
    rows, fails = [], []
    for rid in s2.rids(subject, ses_eval):
        rec = eeg_io.load_eeg(cfg, rid)
        x = filters.causal_filter(rec.signal, ctx.sos)
        del rec
        T = x.shape[0]
        logptp, sd = spikes.window_stats(x, ctx.win, cfg["spikes"]["ptp_floor_uv"])
        usable = spikes.usable_windows(T, ctx.win, ctx.settle, ctx.kept(rid))
        xb = filters.causal_filter(x, ctx.corr_sos, init="zero")
        del x
        S1, S2, P = bcm.window_pair_sums(xb, ctx.win, geo.pairs)
        del xb
        try:
            m = bcm.recording_failures(cfg, geo, sd, usable, logptp > st.limit[None, :], S1, S2, P, ctx.win)
        except ValueError as ex:                       # recorded in the sealed file only
            rows += [{"level": "recording", "subject": subject, "recording_id": rid, "channel": c,
                      "status": f"not evaluable: {ex}"} for c in ctx.channels60]
            continue
        fails.append(m["fail"])
        for c, name in enumerate(ctx.channels60):
            f = m["fail"][c]
            rows.append({"level": "recording", "subject": subject, "recording_id": rid, "channel": name,
                         "status": "ok", **{r: bool(f[j]) for j, r in enumerate(bcm.RULES)},
                         "any_rule": bool(f.any()), "median_sd_uv": float(m["median_sd"][c]),
                         "neighbour_ratio": float(m["ratio"][c]), "max_neighbour_r": float(m["max_neighbour_r"][c]),
                         "spike_fraction": float(m["spike_fraction"][c]), "n_usable_windows": m["n_usable_windows"]})
    n_eval = len(fails)
    n_fail = np.stack(fails).any(axis=2).sum(axis=0) if n_eval else np.zeros(60, dtype=int)
    frac = cfg["bad_channels"]["fail_fraction"]
    for c, name in enumerate(ctx.channels60):
        rows.append({"level": "subject", "subject": subject, "recording_id": "", "channel": name,
                     "status": "ok" if n_eval else "no evaluable recording",
                     "n_recordings_evaluated": n_eval, "n_recordings_failing": int(n_fail[c]),
                     "bad_by_rule": bool(n_eval and n_fail[c] > frac * n_eval)})
    return rows


def write_sealed(s2: Stage2, rows: list) -> dict:
    path = eeg_io.ROOT / s2.cfg["paths"]["sealed_channel_quality"]
    df = pd.DataFrame(rows, columns=list(SEAL_COLUMNS))
    data = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    tmp.replace(path)
    return {"path": str(path.relative_to(eeg_io.ROOT)).replace("\\", "/"), "rows": int(len(df)),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


# ------------------------------------------------------------------------------------------------ finish
def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
