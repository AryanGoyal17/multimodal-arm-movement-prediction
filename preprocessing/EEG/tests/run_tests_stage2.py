"""Tests for EEG preprocessing v1 stage 2 Part A -> <paths.reports>/tests_stage2.md and tests_stage2.json.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\tests\\run_tests_stage2.py

Needs the finished Part A run (run_stage2.py settings / process / seal / finish). Session 3: only integrity is
reported (files, rows, NaN count, hashes); no signal statistic of it is printed.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eeg_io  # noqa: E402
import eye  # noqa: E402
import pipeline  # noqa: E402
import stage2  # noqa: E402


def rel_diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = max(np.nanmax(np.abs(a)), 1e-300)
    return float(np.nanmax(np.abs(a - b)) / den) if a.size else 0.0


def read_csv_text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)


class Env:
    def __init__(self):
        self.base, self.cfg, _ = stage2.load_configs()
        eeg_io.install_session_guard(self.cfg)
        self.s2 = stage2.Stage2(self.cfg)
        self.ctx = self.s2.ctx
        self.out = self.s2.out
        self.man = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.settings = {}
        for s in self.cfg["run"]["subjects"]:
            have = stage2.load_subject_settings(self.s2, s)
            if have is None:
                raise RuntimeError(f"sub{s:02d}: settings missing")
            self.settings[s] = have
        self.subjects = [s for s in self.cfg["run"]["subjects"] if not self.settings[s][1]["skipped"]]
        self.rids = [r for s in self.subjects for r in self.s2.rids(s)]
        self.scan = None


# ------------------------------------------------------------------------------------------------ tests
def t_files(env: Env):
    """Every recording: 5 files; sha256 of each == info.json == manifest; eeg.npy finite; shapes consistent."""
    exp = env.cfg["run"]["expected_recordings_total"]
    complete, mism, nonfinite, shape_bad, n_files = 0, [], {}, [], 0
    by_ses = {}
    for rid in env.rids:
        ses = eeg_io.parse_rid(rid)[1]
        b = by_ses.setdefault(ses, {"recordings": 0, "files": 0, "rows": 0, "nonfinite": 0, "hash_ok": 0})
        d = env.out / rid[:5] / rid
        rel = f"{rid[:5]}/{rid}"
        info_bytes = (d / "info.json").read_bytes()
        info = json.loads(info_bytes)
        ok = env.man["files"].get(f"{rel}/info.json") == hashlib.sha256(info_bytes).hexdigest()
        for f in stage2.REC_FILES:
            data = (d / f).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            ok &= sha == info["files_sha256"][f] == env.man["files"].get(f"{rel}/{f}")
            if f == "eeg.npy":
                x = np.load(io.BytesIO(data), allow_pickle=False)
                T = x.shape[0]
                bad = int((~np.isfinite(x)).sum())
                nonfinite[rid] = bad
                b["nonfinite"] += bad
                if x.dtype != np.float32 or x.shape != (info["eeg"]["shape"][0], 61):
                    shape_bad.append(rid)
                del x
            elif f in ("spike_mask.npy", "spike_logptp.npy"):
                y = np.load(io.BytesIO(data), allow_pickle=False)
                if y.shape != (-(-T // env.ctx.win), 60) or (f == "spike_logptp.npy" and not np.isfinite(y).all()):
                    shape_bad.append(f"{rid}/{f}")
            del data
        n_files += len(stage2.REC_FILES) + 1
        b["recordings"] += 1
        b["files"] += len(stage2.REC_FILES) + 1
        b["rows"] += info["trials"]["n"]
        b["hash_ok"] += int(ok)
        if ok:
            complete += 1
        else:
            mism.append(rid)
    env.scan = {"nonfinite": nonfinite, "by_session": by_ses}
    n_sub_files = sum(1 for k in env.man["files"] if k.count("/") == 1)
    ok = complete == exp and not mism and not shape_bad and len(env.rids) == exp
    return ok, (f"{complete}/{exp} recordings complete, every file's sha256 == info.json == manifest "
                f"({n_files} recording files + {n_sub_files} subject files; manifest {len(env.man['files'])}); "
                f"hash mismatches {len(mism)}; shape/dtype problems {len(shape_bad)}; per session "
                + "; ".join(f"ses{s}: {v['recordings']} recordings, {v['files']} files, {v['rows']} trial rows, "
                            f"hashes ok {v['hash_ok']}" for s, v in sorted(by_ses.items())))


def t_trials(env: Env):
    src_all = read_csv_text(env.ctx.trials_path)
    exp_rows = env.cfg["run"]["expected_trials_total"]
    n_out, bad, ids_out = 0, [], []
    n_settle = n_settle_old = 0
    eq_old = True
    new = list(stage2.NEW_TRIAL_COLUMNS)
    for rid in env.rids:
        src = src_all[src_all["recording_id"] == rid].reset_index(drop=True)
        out = read_csv_text(env.out / rid[:5] / rid / "trials.csv")
        n_out += len(out)
        ids_out += out["trial_id"].tolist()
        if not (list(out.columns) == list(src.columns) + new and len(out) == len(src)
                and out[list(src.columns)].equals(src)):
            bad.append(rid)
        pis = out["prep_in_settling"] == "True"
        n_settle += int(pis.sum())
        n_settle_old += int((out["hp_settling_overlap"] == "True").sum())
        eq_old &= bool((pis == (out["hp_settling_overlap"] == "True")).all())
        if not set(out[new].stack().unique()) <= {"True", "False"} | {str(i) for i in range(61)}:
            bad.append(rid + " (values)")
    ids_ok = len(ids_out) == len(set(ids_out)) and set(ids_out) == set(src_all["trial_id"])
    exp_settle = env.cfg["run"]["expected_prep_in_settling"]
    ok = (len(src_all) == exp_rows == n_out and not bad and ids_ok and n_settle == exp_settle and eq_old)
    return ok, (f"rows in {len(src_all)}, rows out {n_out} (expected {exp_rows}); all {len(src_all.columns)} original "
                f"columns identical as text, order kept, in all {len(env.rids)} recordings: {not bad}; trial ids "
                f"unique and the same set: {ids_ok}; new columns {new}; prep_in_settling True for {n_settle} trials "
                f"(expected {exp_settle}); equal to hp_settling_overlap in every trial: {eq_old} (both mark a "
                f"preparation period [-3, 0) s that starts inside the 0-{env.ctx.settle} sample settling time)")


def t_nan(env: Env):
    if env.scan is None:
        return False, "file scan (test 1) did not run"
    total = sum(env.scan["nonfinite"].values())
    per = {f"ses{s}": v["nonfinite"] for s, v in sorted(env.scan["by_session"].items())}
    return total == 0, f"non-finite values in the {len(env.scan['nonfinite'])} saved eeg.npy files: {total} {per}"


def causality_rids(env: Env) -> list:
    return stage2.causality_rids(env.cfg, env.subjects)


def t_causality(env: Env, store: dict):
    cfg, ctx = env.cfg, env.ctx
    frac, tol = cfg["tests"]["causality_fraction"], cfg["tests"]["causality_rel_tol"]
    rids = causality_rids(env)
    msgs, ok_all = [], True
    for rid in rids:
        st, _ = env.settings[eeg_io.parse_rid(rid)[0]]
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
        _, _, af, _ = eye.hv_from_250(e250, ctx.sos, ctx.settle)
        _, _, ap, _ = eye.hv_from_250(e250[:n], ctx.sos, ctx.settle)
        del e250
        raw, typed = ctx.trials_of(rid)
        tc_f = pipeline.trial_columns(ctx, st, typed, mfull, af, T)
        tc_f["prep_in_settling"] = stage2.prep_in_settling(ctx, typed)
        cues = typed["cue_sample_250"].to_numpy()
        inside = cues + int(cfg["spikes"]["action_period_s"][1] * ctx.fs) <= nw * ctx.win
        tp = typed[inside].reset_index(drop=True)
        tc_p = pipeline.trial_columns(ctx, st, tp, mpart, ap, n)
        tc_p["prep_in_settling"] = stage2.prep_in_settling(ctx, tp)
        ok_trials = tc_f[inside].reset_index(drop=True).equals(tc_p)
        saved = np.load(env.out / rid[:5] / rid / "eeg.npy", mmap_mode="r")
        ok_saved = np.array_equal(np.asarray(saved), full.astype(np.float32))
        store[rid] = max(car_f, car_p)
        ok = r_eeg <= tol and ok_mask and ok_trials and ok_saved
        ok_all &= ok
        msgs.append(f"{rid} (T={T}, first {n}): EEG rel diff {r_eeg:.1e}, spike mask {ok_mask}, trial flags "
                    f"({int(inside.sum())} trials) {ok_trials}, saved == float32(recomputed) {ok_saved}")
        del full, part
    return ok_all, f"seed {cfg['tests']['causality_seed']}, tolerance {tol:.0e}: " + "; ".join(msgs)


def t_car(env: Env, store: dict):
    tol = env.cfg["tests"]["car_rel_tol"]
    vals12, n3_ok, n3 = [], 0, 0
    for rid in env.rids:
        info = json.loads((env.out / rid[:5] / rid / "info.json").read_text(encoding="utf-8"))
        v = info["eeg"]["car_max_abs_mean_rel_float64"]
        if eeg_io.parse_rid(rid)[1] in env.cfg["run"]["settings_sessions"]:
            vals12.append(v)
        else:
            n3 += 1
            n3_ok += int(v <= tol)
    rec = max(store.values()) if store else float("nan")
    ok = max(vals12) <= tol and n3_ok == n3 and rec <= tol
    return ok, (f"float64 before saving, max |mean of 61 channels| / max |x|: sessions 1-2 max {max(vals12):.1e} over "
                f"{len(vals12)} recordings; session 3: {n3_ok}/{n3} within tolerance (value not reported); "
                f"recomputed in the causality test {rec:.1e}; tolerance {tol:.0e}")


def t_pilot(env: Env):
    s1 = eeg_io.ROOT / env.cfg["paths"]["stage1_output"]
    man1 = json.loads((s1 / "manifest.json").read_text(encoding="utf-8"))["files"]
    n_sig, bad_sig, bad_tr, bad_set = 0, [], [], []
    for s in env.cfg["run"]["pilot_subjects"]:
        sub = f"sub{s:02d}"
        for f in ("spike_limits.npy", "repair_matrix.npy"):
            if eeg_io.sha256_file(env.out / sub / f) != man1[f"{sub}/{f}"]:
                bad_set.append(f"{sub}/{f}")
        j1 = json.loads((s1 / sub / "subject_settings.json").read_text(encoding="utf-8"))
        if j1["bad_channels"]["bad"] != env.settings[s][1]["bad_channels"]["bad"]:
            bad_set.append(f"{sub} bad channels")
        for rid in env.s2.rids(s, [1, 2]):
            for f in ("eeg.npy", "spike_mask.npy", "spike_logptp.npy"):
                n_sig += 1
                if eeg_io.sha256_file(env.out / sub / rid / f) != man1[f"{sub}/{rid}/{f}"]:
                    bad_sig.append(f"{rid}/{f}")
            t1 = read_csv_text(s1 / sub / rid / "trials.csv")
            t2 = read_csv_text(env.out / sub / rid / "trials.csv")
            if not (list(t2.columns) == list(t1.columns) + ["prep_in_settling"] and t2[list(t1.columns)].equals(t1)):
                bad_tr.append(rid)
    ok = not bad_sig and not bad_tr and not bad_set and n_sig == 108
    return ok, (f"36 pilot recordings: {n_sig - len(bad_sig)}/{n_sig} signal files (eeg, spike_mask, spike_logptp) "
                f"byte-identical to stage 1 (sha256 vs the stage 1 manifest); trials.csv: all stage 1 columns "
                f"identical, prep_in_settling the only addition, in {36 - len(bad_tr)}/36; spike limits, repair "
                f"matrix and bad-channel list identical for the 3 pilot subjects: {not bad_set}")


def t_settings_sessions(env: Env):
    """Settings from sessions 1-2 only; step settings equal to config.yaml; the guard refuses session 3."""
    allowed = set(env.cfg["run"]["settings_sessions"])
    per_sub = {s: {int(k) for k in js["audit"]["sessions_of_opened_files"]} for s, (_, js) in env.settings.items()}
    bad_sub = [s for s, v in per_sub.items() if not v <= allowed]
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((env.s2.reports / "runs").glob("settings_*.json"))]
    bad_run = [r["subjects"] for r in runs if not {int(k) for k in r["sessions_of_opened_files"]} <= allowed]
    steps_equal = all(env.cfg[k] == env.base[k] for k in stage2.STEP_SECTIONS)
    k_ok = env.cfg["spikes"]["k"] == 6.0
    refused = False
    rid3 = env.s2.rids(env.subjects[0], [3])[0]
    with stage2.only_sessions(env.cfg, allowed):
        try:
            open(eeg_io.eeg_dir(env.cfg, rid3) / "signal.npy", "rb").close()
        except eeg_io.ForbiddenSessionError:
            refused = True
    ok = not bad_sub and not bad_run and steps_equal and k_ok and refused and len(runs) > 0
    return ok, (f"data files opened while learning settings, by session: only {sorted(allowed)} for all "
                f"{len(per_sub)} subjects: {not bad_sub}; {len(runs)} settings-phase runs, none opened another "
                f"session: {not bad_run}; step sections {list(stage2.STEP_SECTIONS)} equal to config.yaml: "
                f"{steps_equal}; k = {env.cfg['spikes']['k']}; inside the settings guard, opening a session-3 "
                f"signal file is refused before it is opened: {refused}")


def t_no_eye(env: Env):
    bad = [str(p.relative_to(env.out)) for p in env.out.rglob("*")
           if p.is_file() and ("eye" in p.name.lower() or "clean" in p.name.lower())]
    # The seal phase wrote paths.sealed_channel_quality (reports/, repo root); the file was then moved unchanged
    # to data/sealed/ (git-ignored). The config path is left as written because the config hash covers it.
    sealed = eeg_io.ROOT / "data" / "sealed" / Path(env.cfg["paths"]["sealed_channel_quality"]).name
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((env.s2.reports / "runs").glob("seal_*.json"))]
    rec = runs[-1]["sealed_file"]["sha256"] if runs else None
    sealed_ok = sealed.exists() and rec == eeg_io.sha256_file(sealed)
    ok = not bad and sealed_ok
    return ok, (f"files with 'eye' or 'clean' in the name under the output folder: {len(bad)}; sealed session-3 "
                f"channel-quality file exists and matches the sha256 recorded when it was written: {sealed_ok} "
                f"({sealed.relative_to(eeg_io.ROOT).as_posix()}; content not read)")


def main() -> int:
    env = Env()
    store: dict = {}
    tests = [("1 450/450 recordings, all hashes match", lambda: t_files(env)),
             ("2 trial rows in = out, original columns unchanged, prep_in_settling", lambda: t_trials(env)),
             ("3 zero NaN in saved EEG", lambda: t_nan(env)),
             ("4 causality (full vs first 60 %), 10 random session 1-2 recordings", lambda: t_causality(env, store)),
             ("5 average reference zero", lambda: t_car(env, store)),
             ("6 pilot signals identical to stage 1", lambda: t_pilot(env)),
             ("7 settings from sessions 1-2 only, step settings unchanged", lambda: t_settings_sessions(env)),
             ("8 no eye weights / eye-cleaned EEG saved; sealed file written", lambda: t_no_eye(env))]
    results = {}
    for name, fn in tests:
        t0 = time.time()
        try:
            ok, msg = fn()
        except Exception as ex:
            ok, msg = False, f"ERROR {type(ex).__name__}: {ex} | {traceback.format_exc(limit=3)}"
        results[name] = {"passed": bool(ok), "detail": msg, "seconds": round(time.time() - t0, 1)}
        print(f"[{'PASS' if ok else 'FAIL'}] {name} ({results[name]['seconds']} s)", flush=True)
    n, p = len(results), sum(v["passed"] for v in results.values())
    ses3 = [x for x in eeg_io.OPENED_DATA_FILES if "_ses3_" in x]
    rep = env.s2.reports
    (rep / "tests_stage2.json").write_text(json.dumps({"tests": results, "causality_recordings": causality_rids(env),
                                                       "ses3_files_opened_by_tests": len(ses3)}, indent=1) + "\n",
                                           encoding="utf-8")
    L = ["# Tests (EEG preprocessing v1, stage 2 Part A)", "", f"**{p}/{n}** passed. Generated by "
         "`preprocessing/EEG/tests/run_tests_stage2.py`. Session 3: integrity only.", "",
         "| test | result | detail |", "|---|---|---|"]
    for name, v in results.items():
        L.append(f"| {name} | {'PASS' if v['passed'] else 'FAIL'} | {v['detail'].replace('|', '/')} |")
    (rep / "tests_stage2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"passed {p}/{n}")
    return 0 if p == n else 1


if __name__ == "__main__":
    sys.exit(main())
