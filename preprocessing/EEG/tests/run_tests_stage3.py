"""Tests for EEG preprocessing v1 stage 3 (eye_final.load_eeg_clean) -> <stage3 reports>/tests_stage3.md / .json.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\tests\\run_tests_stage3.py

a  causality: cache -> steps 1-5 -> stage 3, full recording vs its first 60 %, 10 random session 1-2 recordings
   (seed tests.causality_seed), both bands, relative difference <= 1e-9 and identical NaN pattern
b  two runs give identical output
c  output equals the Part B code (eye_compare: load_rec, eeg_part, the pass-1 weights of run_subject,
   running_outputs) for the same method and starting weights; the saved starting weights equal Part B's
d  eye_removal=False equals plain band filtering
e  sub03: NaN only where the EOG is missing (EOG availability recomputed independently)
f  loading a session-3 recording without allow_test_session raises an error before any file is opened
g  the existing stage 1 and stage 2 tests, called directly (their own report files are not rewritten); tests that
   need session-3 files or data/sealed/ are not run
Session 3 and data/sealed/ are refused by two audit hooks; at the end no such file may have been opened.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import eeg_io  # noqa: E402
import eye  # noqa: E402
import eye_compare  # noqa: E402
import eye_final  # noqa: E402
import filters  # noqa: E402
import pipeline  # noqa: E402
import run_stage3  # noqa: E402
import spikes  # noqa: E402
import stage2  # noqa: E402


def rel_diff(a: np.ndarray, b: np.ndarray):
    """(max |a-b| / max |a| over finite samples, same NaN pattern)."""
    same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    fin = ~np.isnan(a) & ~np.isnan(b)
    if not fin.any():
        return 0.0, same_nan
    den = max(float(np.max(np.abs(a[fin]))), 1e-300)
    return float(np.max(np.abs(a[fin] - b[fin])) / den), same_nan


def same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def eeg64(env, rid) -> np.ndarray:
    x = np.load(env.s2.out / rid[:5] / rid / "eeg.npy", mmap_mode="r")
    y = np.asarray(x, dtype=np.float64)
    del x
    return y


# ------------------------------------------------------------------------------------------------ a
def causality_rids(env) -> list:
    t, r = env.s3["tests"], env.cfg_a["run"]
    pool = sorted(eeg_io.make_rid(s, ses, task, cond) for s in env.subjects for ses in t["causality_sessions"]
                  for task in r["tasks"] for cond in r["conditions"])
    if any(eeg_io.parse_rid(x)[1] == eye_final.TEST_SESSION for x in pool):
        raise eeg_io.InputError("causality pool contains the test session")
    rng = np.random.default_rng(t["causality_seed"])
    return [pool[i] for i in sorted(rng.choice(len(pool), size=t["causality_n_recordings"], replace=False))]


def t_causality(env):
    t = env.s3["tests"]
    frac, tol = t["causality_fraction"], t["causality_rel_tol"]
    ctx = env.ctx
    rows, ok_all = [], True
    for rid in causality_rids(env):
        subject, ses, _, _ = eeg_io.parse_rid(rid)
        st, _ = env.settings(subject)
        rec = eeg_io.load_eeg(env.cfg_open, rid)
        T = rec.signal.shape[0]
        n = int(frac * T)
        full, mfull, _, _ = pipeline.process_recording(ctx, st, rec.signal)
        part, mpart, _, _ = pipeline.process_recording(ctx, st, rec.signal[:n].copy())
        del rec
        full = full.astype(np.float32)                              # as saved (stage 2 eeg.npy is float32)
        part = part.astype(np.float32)
        x = np.load(env.s2.out / rid[:5] / rid / "eeg.npy", mmap_mode="r")
        saved_ok = bool(np.array_equal(np.asarray(x), full))
        del x
        e250, _ = eye.load_eog_250(env.cfg_open, rid, T)
        for band in eye_final.BANDS:
            method = env.final_method(band)
            W0, C0, _ = env.start(subject, ses, band, method) if method != "none" else (None, None, None)
            outs = []
            for x32, msk, e, L in ((full, mfull, e250, T), (part, mpart, e250[:n], n)):
                usable = spikes.usable_windows(L, ctx.win, ctx.settle, ctx.kept(rid))
                outs.append(eye_final.clean_arrays(env, x32.astype(np.float64), msk, e, usable, st.good, band,
                                                   method, W0, C0))
            rd, same_nan = rel_diff(outs[0][0][:n], outs[1][0])
            masks_ok = same(None if outs[0][1] is None else outs[0][1][:n], outs[1][1]) and \
                same(outs[0][2][:n], outs[1][2])
            del outs[1]
            loader = eye_final.load_eeg_clean(rid, band)
            loader_ok = same(loader.data, outs[0][0])
            del loader, outs
            ok = rd <= tol and same_nan and masks_ok and saved_ok and loader_ok
            ok_all &= ok
            rows.append({"recording": rid, "band": band, "method": method, "rel_diff": rd, "same_nan": same_nan,
                         "masks_equal": masks_ok, "saved_eeg_equals_recomputed": saved_ok,
                         "full_equals_load_eeg_clean": loader_ok, "passed": ok})
        del full, part, mfull, mpart, e250
    worst = max(r["rel_diff"] for r in rows)
    return ok_all, (f"{len(rows) // 2} recordings x 2 bands ({', '.join(sorted({r['recording'] for r in rows}))}): "
                    f"worst relative difference {worst:.1e} (tolerance {tol:g}); NaN pattern, EOG availability and "
                    f"settled masks identical: {all(r['same_nan'] and r['masks_equal'] for r in rows)}; recomputed "
                    f"steps 1-5 (float32) == saved eeg.npy: {all(r['saved_eeg_equals_recomputed'] for r in rows)}; "
                    f"full-recording output == load_eeg_clean: {all(r['full_equals_load_eeg_clean'] for r in rows)}"), rows


# ------------------------------------------------------------------------------------------------ b
def t_repeat(env):
    rows = []
    for rid in env.s3["tests"]["repeat_recordings"]:
        for band in eye_final.BANDS:
            o1 = eye_final.load_eeg_clean(rid, band)
            o2 = eye_final.load_eeg_clean(rid, band)
            ok = same(o1.data, o2.data) and same(o1.eye_clean_available, o2.eye_clean_available) and \
                same(o1.settled, o2.settled) and o1.method == o2.method and o1.start_weights_from == o2.start_weights_from
            rows.append({"recording": rid, "band": band, "method": o1.method, "identical": ok})
            del o1, o2
    ok = all(r["identical"] for r in rows)
    return ok, f"{len(rows)} (recording, band) pairs loaded twice: bit-identical data and masks: {ok}", rows


# ------------------------------------------------------------------------------------------------ c
def t_partb(env):
    tol = env.s3["tests"]["partb_rel_tol"]
    pb = eye_compare.PartB()                                 # installs the Part B guard (forbidden: session 3)
    kq = pb.k - 1                                            # evaluated channels (no wave channel here)
    rows, wrows, ok_all = [], [], True
    for rid in env.s3["tests"]["partb_recordings"]:
        subject, ses, _, _ = eeg_io.parse_rid(rid)
        prior = env.start_from[ses]
        if len(prior) != 1:
            raise eeg_io.InputError("Part B comparison needs a recording of a learning session")
        prior = prior[0]
        st, sjs = stage2.load_subject_settings(pb.s2a, subject)
        G = {s: np.zeros((3 + pb.k, 3 + pb.k)) for s in pb.sessions}
        Gb = {s: {b: np.zeros((3 + pb.k, 3 + pb.k)) for b in pb.bands} for s in pb.sessions}
        keep = None
        for r in pb.s2a.rids(subject, pb.sessions):              # Part B pass 1 (eye_compare.run_subject)
            s = eeg_io.parse_rid(r)[1]
            Ysel, sm, e250, cues, usable = eye_compare.load_rec(pb, r, st.good)
            ep = eye_compare.eog_part(pb, e250)
            T = Ysel.shape[0]
            m = eye_compare.masks(pb, T, sm, st.good, usable, ep)
            Y, Yb = eye_compare.eeg_part(pb, Ysel, cues)
            G[s] += eye.gram(ep["H"], ep["V"], Y, m["train"])
            for b in pb.bands:
                d = ep["bands"][b]
                Gb[s][b] += eye.gram(d["H"], d["V"], Yb[b], m["eval"][b])
            if r == rid:
                keep = (Y, Yb, ep, m)
            del Ysel, Y, Yb
        W = {"A": {}, "B": {}, "Cxx": {}, "Cxx_b": {}}
        for s in pb.sessions:
            W["A"][s] = eye.solve_weights(G[s])
            W["Cxx"][s] = G[s][:3, :3] / G[s][0, 0]
            W["B"][s] = {b: eye.solve_weights(Gb[s][b]) for b in pb.bands}
            W["Cxx_b"][s] = {b: Gb[s][b][:3, :3] / Gb[s][b][0, 0] for b in pb.bands}
        js, arr = env.subject_weights(subject)                   # c1: saved starting weights = Part B weights
        for ses_t, src in env.start_from.items():
            key = eye_final.start_key(src)
            for band in eye_final.BANDS:
                kind = eye_final.parse_method(js["methods"][band])[0]
                if kind == "none":
                    continue
                if kind == "C":
                    Gs = sum(G[s] for s in src)
                else:
                    Gs = sum(Gb[s][env.band[band]["part_b_band"]] for s in src)
                wd, _ = rel_diff(eye.solve_weights(Gs)[:, :kq], arr[f"{band}_W_{key}"][:, pb.sel])
                cd, _ = rel_diff(Gs[:3, :3] / Gs[0, 0], arr[f"{band}_Cxx_{key}"])
                wrows.append({"subject": subject, "set": key, "band": band, "W_rel_diff": wd, "Cxx_rel_diff": cd})
        Y, Yb, ep, m = keep
        Y, Yb = Y[:, :kq], {b: v[:, :kq] for b, v in Yb.items()}
        outs = eye_compare.running_outputs(pb, Y, Yb, ep, m,
                                           {"A": {prior: W["A"][prior][:, :kq]}, "Cxx": W["Cxx"],
                                            "B": {prior: {b: w[:, :kq] for b, w in W["B"][prior].items()}},
                                            "Cxx_b": W["Cxx_b"]}, prior)
        for band in eye_final.BANDS:
            o = eye_final.load_eeg_clean(rid, band)
            b = env.band[band]["part_b_band"]
            ref = Yb[b] if o.method == "none" else outs[f"{o.method}|{b}"]
            rd, same_nan = rel_diff(ref, o.data[:, pb.sel])
            ok = rd <= tol and same_nan
            ok_all &= ok
            rows.append({"recording": rid, "band": band, "method": o.method, "rel_diff": rd, "same_nan": same_nan,
                         "passed": ok})
            del o
        del keep, outs, Y, Yb
    wworst = max(max(r["W_rel_diff"], r["Cxx_rel_diff"]) for r in wrows)
    ok_w = wworst <= tol
    man = env.manifest()
    code_ok = man["code_sha256"] == env.code_sha256
    ok = ok_all and ok_w and code_ok
    return ok, (f"{len(rows)} (recording, band) outputs vs eye_compare.running_outputs on the 10 evaluated channels: "
                f"worst relative difference {max(r['rel_diff'] for r in rows):.1e}, NaN pattern identical "
                f"{all(r['same_nan'] for r in rows)}; saved starting weights vs Part B pass-1 weights "
                f"({len(wrows)} sets): worst {wworst:.1e}; tolerance {tol:g}; manifest code hashes = current code: "
                f"{code_ok}"), {"outputs": rows, "weights": wrows}


# ------------------------------------------------------------------------------------------------ d
def t_no_removal(env):
    rows = []
    for rid in env.s3["tests"]["repeat_recordings"]:
        Y = eeg64(env, rid)
        for band in eye_final.BANDS:
            o = eye_final.load_eeg_clean(rid, band, eye_removal=False)
            ref = filters.causal_filter(Y, env.ctx.band_sos[env.band[band]["part_b_band"]], init="zero")
            ok = same(o.data, ref) and o.method == "none" and o.eye_clean_available is None and \
                not np.isnan(o.data).any()
            rows.append({"recording": rid, "band": band, "identical": ok})
            del o, ref
        del Y
    ok = all(r["identical"] for r in rows)
    return ok, (f"{len(rows)} (recording, band) pairs: eye_removal=False is bit-identical to scipy sosfilt of the "
                f"saved EEG with the band filter (zero initial state), no NaN: {ok}"), rows


# ------------------------------------------------------------------------------------------------ e
def t_sub03_nan(env):
    subject = env.s3["tests"]["nan_subject"]
    rows = []
    for rid in env.s2.rids(subject, env.learn_sessions):
        x = np.load(env.s2.out / rid[:5] / rid / "eeg.npy", mmap_mode="r")
        T = x.shape[0]
        del x
        _, _, avail, _ = eye.eye_signals(env.cfg_open, rid, T, env.ctx.sos, env.ctx.settle)
        for band in eye_final.BANDS:
            o = eye_final.load_eeg_clean(rid, band)
            nan = np.isnan(o.data)
            if o.method == "none":
                ok = not nan.any()
            else:
                ok = bool(np.array_equal(nan.any(axis=1), ~avail) and np.array_equal(nan.all(axis=1), ~avail)
                          and np.array_equal(o.eye_clean_available, avail))
            rows.append({"recording": rid, "band": band, "method": o.method, "missing_eog_samples": int((~avail).sum()),
                         "nan_samples": int(nan.any(axis=1).sum()), "passed": ok})
            del o, nan
    ok = all(r["passed"] for r in rows)
    miss = sorted({(r["recording"], r["missing_eog_samples"]) for r in rows if r["missing_eog_samples"]})
    return ok, (f"sub{subject:02d}, {len(rows) // 2} recordings x 2 bands: NaN rows == samples without EOG (and whole "
                f"rows only; eye_clean_available == EOG present): {ok}; recordings with missing EOG: {len(miss)} "
                f"({sum(m for _, m in miss)} samples)"), rows


# ------------------------------------------------------------------------------------------------ f
def t_session3(env):
    rid = "sub01_ses3_reaching_MI"
    n0, n1 = len(eye_final.OPENED), len(eeg_io.OPENED_DATA_FILES)
    res = []
    for band, er in (("slow", True), ("rhythm", True), ("slow", False), ("rhythm", False)):
        try:
            eye_final.load_eeg_clean(rid, band, eye_removal=er)
            res.append(False)
        except eeg_io.ForbiddenSessionError:
            res.append(True)
    opened = eye_final.OPENED[n0:] + eeg_io.OPENED_DATA_FILES[n1:]
    probes = []
    for p, err in ((env.s2.out / "sub01" / "sub01_ses3__probe_" / "none.npy", eeg_io.ForbiddenSessionError),
                   (eeg_io.ROOT / env.s3["paths"]["sealed"] / "__probe_does_not_exist__", eye_final.SealedFileError)):
        try:
            open(p, "rb").close()
            probes.append(False)
        except err:
            probes.append(True)
        except OSError:
            probes.append(False)
    ok = all(res) and not opened and all(probes)
    return ok, (f"load_eeg_clean({rid!r}) without allow_test_session, both bands, with and without eye removal: "
                f"raised ForbiddenSessionError {sum(res)}/{len(res)}; files opened during these calls: {len(opened)}; "
                f"audit hook refuses a session-3 path and a data/sealed path before opening: {all(probes)} "
                f"(probe paths do not exist); allow_test_session=True is not used anywhere in this stage"), None


# ------------------------------------------------------------------------------------------------ g
STAGE2_NOT_RUN = {"1 450/450 recordings, all hashes match": "reads all session-3 files",
                  "2 trial rows in = out, original columns unchanged, prep_in_settling": "reads session-3 trials.csv",
                  "3 zero NaN in saved EEG": "scans session-3 signals (uses test 1's scan)",
                  "5 average reference zero": "reads session-3 signals",
                  "8 no eye weights / eye-cleaned EEG saved; sealed file written": "hashes the file in data/sealed/"}


def run_list(tests):
    out = {}
    for name, fn in tests:
        t0 = time.time()
        try:
            ok, msg = fn()
        except Exception as ex:
            ok, msg = False, f"ERROR {type(ex).__name__}: {ex} | {traceback.format_exc(limit=3)}"
        out[name] = {"passed": bool(ok), "detail": msg, "seconds": round(time.time() - t0, 1)}
        print(f"    [{'PASS' if ok else 'FAIL'}] {name} ({out[name]['seconds']} s)", flush=True)
    return out


def t_existing(env):
    t1 = importlib.import_module("run_tests")
    cfg1 = eeg_io.load_config()
    eeg_io.install_session_guard(cfg1)                       # stage 1 config: forbidden session 3
    ctx1 = pipeline.Context(cfg1)
    store1 = {}
    s1 = run_list([("1 causality (full vs first 60 %)", lambda: t1.t1_causality(ctx1, cfg1, store1)),
                   ("2 two runs give identical hashes", lambda: t1.t2_hashes(cfg1)),
                   ("3 trial rows in = out, original columns unchanged", lambda: t1.t3_trials(ctx1, cfg1)),
                   ("4 mean over 61 channels is zero", lambda: t1.t4_car(ctx1, cfg1, store1)),
                   ("5 no NaN in saved EEG; missing EOG -> NaN only in eye-cleaned output",
                    lambda: t1.t5_nan(ctx1, cfg1)),
                   ("6 injected eye signal recovered", lambda: t1.t6_injected(ctx1, cfg1)),
                   ("7 no session-3 signal file opened", lambda: t1.t7_session3(cfg1)),
                   ("to_250hz impulse", t1.t_impulse), ("to_250hz step", t1.t_step),
                   ("to_250hz gap / missing end", t1.t_gap),
                   ("to_250hz reproduces the EEG cache", lambda: t1.t_reproduce_cache(cfg1)),
                   ("EEG loader vs np.load + scale", lambda: t1.t_loader(cfg1)),
                   ("bad-channel rules fire on injected faults", lambda: t1.t_rules(ctx1, cfg1)),
                   ("spherical-spline repair (leave-one-out)", lambda: t1.t_spline(ctx1, cfg1))])
    t2 = importlib.import_module("run_tests_stage2")
    env2 = t2.Env()                                          # sets eeg_io's guard from the Part A config ...
    eeg_io.install_session_guard({"run": {"forbidden_sessions": [eye_final.TEST_SESSION]}})   # ... restored here
    store2 = {}
    s2 = run_list([("4 causality (full vs first 60 %), 10 random session 1-2 recordings",
                    lambda: t2.t_causality(env2, store2)),
                   ("6 pilot signals identical to stage 1", lambda: t2.t_pilot(env2)),
                   ("7 settings from sessions 1-2 only, step settings unchanged",
                    lambda: t2.t_settings_sessions(env2))])
    ok = all(v["passed"] for v in s1.values()) and all(v["passed"] for v in s2.values())
    p1 = sum(v["passed"] for v in s1.values())
    p2 = sum(v["passed"] for v in s2.values())
    return ok, (f"stage 1: {p1}/{len(s1)} passed; stage 2: {p2}/{len(s2)} run passed, {len(STAGE2_NOT_RUN)} not run "
                f"(need session-3 files or data/sealed/): "
                f"{', '.join(k.split(' ')[0] for k in STAGE2_NOT_RUN)}"), \
        {"stage1": s1, "stage2": s2, "stage2_not_run": STAGE2_NOT_RUN}


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    t_start = time.time()
    env = eye_final.get_env()
    run_stage3.install_guards(env)
    tests = [("a causality (full vs first 60 %), 10 random session 1-2 recordings, both bands",
              lambda: t_causality(env)),
             ("b two runs give identical output", lambda: t_repeat(env)),
             ("c output equals the Part B code (same method and starting weights)", lambda: t_partb(env)),
             ("d eye_removal=False equals plain band filtering", lambda: t_no_removal(env)),
             ("e sub03: NaN only where the EOG is missing", lambda: t_sub03_nan(env)),
             ("f session 3 refused without allow_test_session", lambda: t_session3(env)),
             ("g existing stage 1 and stage 2 tests", lambda: t_existing(env))]
    results = {}
    for name, fn in tests:
        t0 = time.time()
        try:
            ok, msg, rows = fn()
        except Exception as ex:
            ok, msg, rows = False, f"ERROR {type(ex).__name__}: {ex} | {traceback.format_exc(limit=4)}", None
        results[name] = {"passed": bool(ok), "detail": msg, "rows": rows, "seconds": round(time.time() - t0, 1)}
        print(f"[{'PASS' if ok else 'FAIL'}] {name} ({results[name]['seconds']} s)", flush=True)
    try:
        opened = run_stage3.check_opened()
        guard_ok = True
    except RuntimeError as ex:
        opened, guard_ok = {"error": str(ex)}, False
    n_pass = sum(v["passed"] for v in results.values())
    out = {"config_hash": env.config_hash, "passed": n_pass, "n": len(results), "tests": results,
           "opened": opened, "no_session3_or_sealed_opened": guard_ok, "filter_delay_ms": env.delay_ms,
           "seconds": round(time.time() - t_start, 1)}
    rep = env.reports
    run_stage3.write_json(rep / "tests_stage3.json", out)
    L = ["# Tests (EEG preprocessing v1, stage 3: load_eeg_clean)", "",
         f"**{n_pass}/{len(results)}** passed. Generated by `preprocessing/EEG/tests/run_tests_stage3.py` in "
         f"{out['seconds'] / 60:.0f} min; config hash `{env.config_hash[:16]}`. No session-3 or data/sealed file "
         f"opened: {guard_ok} ({opened.get('data_files_opened', '?')} data files opened, by session "
         f"{opened.get('by_session', '?')}).", "", "| test | result | detail |", "|---|---|---|"]
    for name, v in results.items():
        L.append(f"| {name} | {'PASS' if v['passed'] else 'FAIL'} | {v['detail'].replace('|', '/')} |")
    g = results[tests[-1][0]]["rows"]
    if g:
        L += ["", "Existing tests (test g):", "", "| suite | test | result |", "|---|---|---|"]
        for suite in ("stage1", "stage2"):
            for name, v in g[suite].items():
                L.append(f"| {suite} | {name} | {'PASS' if v['passed'] else 'FAIL'} |")
        for name, why in g["stage2_not_run"].items():
            L.append(f"| stage2 | {name} | not run: {why} |")
    (rep / "tests_stage3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{n_pass}/{len(results)} passed; no session-3 or sealed file opened: {guard_ok}; "
          f"{out['seconds']:.0f} s", flush=True)
    return 0 if n_pass == len(results) and guard_ok else 1


if __name__ == "__main__":
    sys.exit(main())
