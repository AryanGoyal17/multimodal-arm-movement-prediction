"""EEG preprocessing v1, stage 3: safety test, starting weights and manifest for eye_final.load_eeg_clean.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage3.py safety [--subjects 1 2 ...]
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage3.py safety-summary
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage3.py weights [--subjects 1 2 ...]
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage3.py manifest

Sessions 1-2 only. Every phase refuses session 3 twice (eeg_io's guard with forbidden session 3, installed here,
and eye_final's audit hook, which also refuses data/sealed/), probes both refusals at the start and checks at the
end that no session-3 or data/sealed file was opened (the phase fails otherwise).

safety   (config safety) Known signals are added at C3 of the steps 1-5 EEG, time-locked to the action cue
         (trials.csv cue_sample_250), in both sessions: a 5 uV slow wave (slow band, method C_120s) and 3 uV
         one-second bursts at 10 Hz and at 20 Hz (8-30 Hz band, method D_300s). The same signal is also added to V
         at 0, 5, 10 and 20 % of its amplitude (brain activity reaching the EOG). Each recording is processed with
         and without the added signals (the starting weights from the other session are learned again with the
         signals in that session too). Survival (%) = projection of the cue-locked average of (output with -
         output without) at C3 on the cue-locked average of the same signal after band filtering only, so filter
         losses do not count as eye-removal losses. Trials and epoch as Part B (epoch -0.5..3 s, whole epoch with
         EOG present and every filter settled). Direction 1->2 = session-1 weights on session-2 recordings.
         Only C3 is computed: each target channel's running weights depend only on that channel and the EOG.
safety-summary  median and worst subject per signal, leak and direction; the fixed rule (config safety.rule):
         at 10 % leak the median subject must keep >= 90 % in each direction; rhythm needs both bursts.
         Decision: slow uses bands.slow.method (kept even if it fails; recorded as a limitation); rhythm uses
         bands.rhythm.method if it passes, otherwise bands.rhythm.method_if_unsafe (no eye removal).
weights  starting weights per subject (sessions 1-2): Gram matrices per session as in Part B pass 1 (all 61
         channels; slow: broadband on the stage 1 sample set; rhythm: band-passed on that set minus the band
         settling), and for every start set (from_ses1, from_ses2, from_ses12) the least-squares weights W (3, 61)
         and the second-moment matrix Cxx (3, 3) of [1, H, V]. Saved to data/processed/eeg_v1_stage3/subNN/
         (start_weights.npz + start_weights.json with config hash, code hashes and sha256). No EEG is saved.
manifest final methods per band, safety decision, filter delays, per-subject file hashes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_io  # noqa: E402
import eye  # noqa: E402
import eye_compare  # noqa: E402
import eye_final  # noqa: E402  (installs the session-3 / data/sealed audit hook)
import filters  # noqa: E402
import stage2  # noqa: E402

DIRECTIONS = {2: "1->2", 1: "2->1"}            # test session -> label (weights from the other session)


# ------------------------------------------------------------------------------------------------ guard
def install_guards(env: eye_final.Stage3) -> None:
    """eeg_io's guard (forbidden: the test session) on top of eye_final's hook; both refusals probed."""
    eeg_io.install_session_guard({"run": {"forbidden_sessions": [eye_final.TEST_SESSION]}})
    if eeg_io._GUARD["forbidden"] != frozenset({eye_final.TEST_SESSION}):
        raise RuntimeError("eeg_io session guard not set")
    probes = {"session 3": (env.s2.out / "sub01" / f"sub01_ses{eye_final.TEST_SESSION}__probe_" / "none.npy",
                            eeg_io.ForbiddenSessionError),
              "data/sealed": (eeg_io.ROOT / env.s3["paths"]["sealed"] / "__probe_does_not_exist__",
                              eye_final.SealedFileError)}
    for what, (p, err) in probes.items():          # paths that do not exist: refused before any open
        try:
            open(p, "rb").close()
        except err:
            continue
        except OSError as ex:
            raise RuntimeError(f"{what} probe was not refused by the guard ({type(ex).__name__})")
        raise RuntimeError(f"{what} probe opened a file")


def check_opened() -> dict:
    bad = eye_final.opened_forbidden() + eye_final.opened_forbidden(eeg_io.OPENED_DATA_FILES)
    if bad:
        raise RuntimeError(f"forbidden files were opened: {bad[:3]}")
    return {"data_files_opened": len(eye_final.OPENED), "by_session": stage2.sessions_of_paths(eye_final.OPENED),
            "session3_or_sealed_opened": 0}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=1, default=eye_compare.pipeline.jsonable) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ safety
def safety_signals(env: eye_final.Stage3) -> dict:
    sc, fs = env.s3["safety"], env.fs
    out = {}
    for name, d in sc["signals"].items():
        if d["band"] not in eye_final.BANDS:
            raise eeg_io.InputError(f"safety.signals.{name}.band {d['band']!r}")
        L = int(round(d["duration_s"] * fs))
        if d["shape"] == "hann":
            k = d["polarity"] * d["amplitude_uv"] * np.hanning(L)
        elif d["shape"] == "tukey_sine":
            n = np.arange(L)
            k = d["amplitude_uv"] * np.sin(2 * np.pi * d["freq_hz"] * n / fs) * ss.windows.tukey(L, d["taper"])
        else:
            raise eeg_io.InputError(f"safety.signals.{name}.shape {d['shape']!r}")
        out[name] = {"band": d["band"], "method": env.band[d["band"]]["method"], "kernel": k,
                     "start": int(round(d["start_s"] * fs))}
    return out


def safety_subject(env: eye_final.Stage3, subject: int, log) -> dict:
    sc, ctx, pb = env.s3["safety"], env.ctx, env.pb
    if sorted(sc["sessions"]) != env.learn_sessions or sc["leak_channel"] != "V" or not sc["in_training_session"]:
        raise eeg_io.InputError("safety: sessions must be the learning sessions, leak_channel V, in_training_session")
    t0 = time.time()
    st, digest = env.settings(subject)
    ic3 = ctx.channels61.index(sc["channel"])
    leaks = [float(a) for a in sc["leak_fractions"]]
    if leaks[0] != 0.0 or sorted(leaks) != leaks:
        raise eeg_io.InputError("safety.leak_fractions must start at 0 and increase")
    sig = safety_signals(env)
    off = np.arange(int(round(sc["epoch_s"][0] * env.fs)), int(round(sc["epoch_s"][1] * env.fs)))
    bands_pb = [env.band[b]["part_b_band"] for b in eye_final.BANDS]
    tested = sorted({(s["band"], s["method"]) for s in sig.values()})
    for _, m_ in tested:
        if eye_final.parse_method(m_)[0] not in ("C", "D"):
            raise eeg_io.InputError(f"safety: method {m_} is not a running-weight method")
    d_bands = sorted({env.band[b]["part_b_band"] for b, m_ in tested if eye_final.parse_method(m_)[0] == "D"})
    # configurations: (band, method, signal or None, leak); None = the recording without added signals
    cfgs = [(b, m_, None, 0.0) for b, m_ in tested] + [(s["band"], s["method"], n, a) for n, s in sig.items()
                                                       for a in leaks]
    G = {c: {s: np.zeros((4, 4)) for s in env.learn_sessions} for c in cfgs}
    cache = {}
    rids = env.s2.rids(subject, env.learn_sessions)

    def variant(c, rec):
        """Regressors, target, fit mask, update mask, Part B band, kind and memory of configuration c."""
        band, meth, name, a = c
        kind, mem = eye_final.parse_method(meth)
        b = env.band[band]["part_b_band"]
        s = rec["sig"][name] if name else None
        y = rec["y0"] + s if s is not None else rec["y0"]
        V = rec["V"] + a * s if (s is not None and a != 0.0) else rec["V"]
        ones = np.ones(rec["T"])
        if kind == "C":
            return np.column_stack([ones, rec["H"], V]), y, rec["train"], rec["upd"], b, kind, mem
        sos = ctx.band_sos[b]
        Vb = rec["Vb"][b] if V is rec["V"] else filters.causal_filter_runs(V, sos, ctx.band_settle[b], init="zero")[0]
        yb = filters.causal_filter(y, sos, init="zero")
        return np.column_stack([ones, rec["Hb"][b], Vb]), yb, rec["eval"][b], rec["upd_b"][b], b, kind, mem

    for rid in rids:                                                    # pass 1: Gram matrices per configuration
        ses = eeg_io.parse_rid(rid)[1]
        inp = env.inputs(rid, cols=[ic3])
        T = inp["T"]
        ep = eye_compare.eog_part(pb, inp["e250"])
        m = eye_compare.masks(pb, T, inp["sm"], inp["good"], inp["usable"], ep)
        _, typed = ctx.trials_of(rid)
        cues = typed["cue_sample_250"].to_numpy(dtype=np.int64)
        ok = np.ones(T, dtype=bool)
        for b in bands_pb:
            ok &= m["fin"][b]
        rec = {"T": T, "y0": inp["Y"][:, 0].copy(), "H": ep["H"], "V": ep["V"], "runs": ep["runs"],
               "Hb": {b: ep["bands"][b]["H"] for b in d_bands}, "Vb": {b: ep["bands"][b]["V"] for b in d_bands},
               "train": m["train"], "upd": m["upd"], "eval": {b: m["eval"][b] for b in d_bands},
               "upd_b": {b: m["upd_b"][b] for b in d_bands},
               "trials": eye_compare.valid_centers(cues, ok, off), "n_cues": int(cues.size),
               "sig": {n: eye_compare.wave_signal(SimpleNamespace(wave_kernel=s["kernel"], wave_start=s["start"]),
                                                  T, cues) for n, s in sig.items()}}
        del inp, ep, m
        for c in cfgs:
            X, y, fitm, _, _, _, _ = variant(c, rec)
            G[c][ses] += eye.gram(X[:, 1], X[:, 2], y[:, None], fitm)
        cache[rid] = rec
    t1 = time.time()
    W = {c: {s: (eye.solve_weights(G[c][s]), G[c][s][:3, :3] / G[c][s][0, 0]) for s in env.learn_sessions}
         for c in cfgs}
    acc = {(c, s): np.zeros(off.size) for c in cfgs for s in env.learn_sessions}
    ref = {(n, s): np.zeros(off.size) for n in sig for s in env.learn_sessions}
    inj = {(n, s): np.zeros(off.size) for n in sig for s in env.learn_sessions}
    ntr = {s: 0 for s in env.learn_sessions}
    for rid in rids:                                                    # pass 2: run every configuration
        ses = eeg_io.parse_rid(rid)[1]
        prior = env.start_from[ses]
        if len(prior) != 1:
            raise eeg_io.InputError("safety: each learning session must start from one other session")
        prior = prior[0]
        rec = cache.pop(rid)
        tr = rec["trials"]
        ntr[ses] += int(tr.size)
        outs = {}
        for c in cfgs:
            X, y, _, updm, b, kind, mem = variant(c, rec)
            N = mem * env.fs
            W0, C0 = W[c][prior]
            E, _ = eye_compare.rls_run(X, y[:, None], updm, N * C0, W0, 1.0 - 1.0 / N, env.win)
            if kind == "C":
                E = eye_compare.band_filter_runs(pb, E, rec["runs"], b)
            outs[c] = E[:, 0]
        for c in cfgs:
            band, meth, name, a = c
            if name is None:
                continue
            acc[(c, ses)] += eye_compare.epochs_sum(outs[c] - outs[(band, meth, None, 0.0)], tr, off)
        for n, s in sig.items():
            b = env.band[s["band"]]["part_b_band"]
            ref[(n, ses)] += eye_compare.epochs_sum(filters.causal_filter(rec["sig"][n], ctx.band_sos[b], init="zero"),
                                                    tr, off)
            inj[(n, ses)] += eye_compare.epochs_sum(rec["sig"][n], tr, off)
        del rec, outs
    res = {}
    for n, s in sig.items():
        for ses in env.learn_sessions:
            w0 = ref[(n, ses)]
            d = {"test_session": ses, "n_trials": ntr[ses],
                 "filter_only_peak_pct_of_added": float(100 * np.max(np.abs(w0)) / np.max(np.abs(inj[(n, ses)])))
                 if ntr[ses] else None, "survival_pct": {}}
            for a in leaks:
                w1 = acc[((s["band"], s["method"], n, a), ses)]
                d["survival_pct"][f"{a:g}"] = float(100 * np.dot(w1, w0) / np.dot(w0, w0)) if ntr[ses] else None
            res.setdefault(n, {})[DIRECTIONS[ses]] = d
    # consistency with Part B: at 0 % leak the slow wave through C_120s is the Part B safety-wave computation
    partb = {}
    pj = eeg_io.ROOT / env.cfg_b["part_b"]["results"] / f"sub{subject:02d}.json"
    pw = env.cfg_b["part_b"]["safety_wave"]
    sw = env.s3["safety"]["signals"].get("slow_wave")
    same_wave = sw is not None and all(sw[k] == pw[k] for k in ("amplitude_uv", "polarity", "start_s", "duration_s")) \
        and sw["shape"] == pw["shape"] and pw["channel"] == sc["channel"] and list(pw["epoch_s"]) == list(sc["epoch_s"])
    if same_wave and pj.exists():
        jb = json.loads(pj.read_text(encoding="utf-8"))
        meth = sig["slow_wave"]["method"]
        b = env.band["slow"]["part_b_band"]
        for ses in env.learn_sessions:
            v = jb["metrics"]["cross"][b][meth]["per_test_session"][str(ses)].get("wave_survival_pct")
            mine = res["slow_wave"][DIRECTIONS[ses]]["survival_pct"]["0"]
            partb[DIRECTIONS[ses]] = {"part_b": v, "stage3": mine, "abs_diff": abs(v - mine) if v is not None else None}
    return {"subject": subject, "config_hash": env.config_hash, "code_sha256": env.code_sha256,
            "settings_digest": digest, "methods": {n: s["method"] for n, s in sig.items()},
            "fit_samples": {f"{c[0]}|{c[1]}|{c[2]}|{c[3]:g}": {str(s): int(G[c][s][0, 0]) for s in env.learn_sessions}
                            for c in cfgs},
            "results": res, "part_b_check_slow_wave_0pct": partb,
            "seconds": {"pass1": round(t1 - t0, 1), "total": round(time.time() - t0, 1)}}


def safety_summary(env: eye_final.Stage3) -> dict:
    sc = env.s3["safety"]
    rule = sc["rule"]
    d = env.reports / "safety"
    subs = {}
    for s in env.subjects:
        p = d / f"sub{s:02d}.json"
        if not p.exists():
            raise RuntimeError(f"{p.name} missing: run the safety phase for every subject first")
        j = json.loads(p.read_text(encoding="utf-8"))
        if j["config_hash"] != env.config_hash or j["code_sha256"] != env.code_sha256:
            raise RuntimeError(f"{p.name}: made with a different config or code; rerun that subject")
        subs[s] = j
    leaks = [f"{float(a):g}" for a in sc["leak_fractions"]]
    table = {}
    for n, sd in sc["signals"].items():
        for direction in DIRECTIONS.values():
            for a in leaks:
                vals = {s: j["results"][n][direction]["survival_pct"][a] for s, j in subs.items()}
                if any(v is None or not np.isfinite(v) for v in vals.values()):
                    raise RuntimeError(f"{n} {direction} {a}: missing values")
                worst = min(vals, key=vals.get)
                table.setdefault(n, {}).setdefault(direction, {})[a] = {
                    "median": float(np.median(list(vals.values()))), "worst": vals[worst],
                    "worst_subject": f"sub{worst:02d}", "sub03": vals.get(3), "n_subjects": len(vals)}
    key = f"{float(rule['leak_fraction']):g}"
    decision = {}
    for band in eye_final.BANDS:
        names = [n for n, sd in sc["signals"].items() if sd["band"] == band]
        if not names:
            raise eeg_io.InputError(f"safety: no signal for band {band}")
        checks = {f"{n} {dr}": table[n][dr][key]["median"] for n in names for dr in DIRECTIONS.values()}
        passed = all(v >= rule["min_median_survival_pct"] for v in checks.values())
        bd = env.band[band]
        method = bd["method"] if passed else bd["method_if_unsafe"]
        decision[band] = {"tested_method": bd["method"], "passed": bool(passed), "method": method,
                          "medians_at_rule_leak": checks,
                          "limitation": (not passed and method == bd["method"])}
    filt = {n: {dr: float(np.median([j["results"][n][dr]["filter_only_peak_pct_of_added"] for j in subs.values()]))
                for dr in DIRECTIONS.values()} for n in sc["signals"]}
    pbc = [abs(v["abs_diff"]) for j in subs.values() for v in j["part_b_check_slow_wave_0pct"].values()
           if v.get("abs_diff") is not None]
    ntr = {dr: int(np.sum([j["results"][n][dr]["n_trials"] for j in subs.values()]))
           for n in list(sc["signals"])[:1] for dr in DIRECTIONS.values()}
    out = {"config_hash": env.config_hash, "code_sha256": env.code_sha256, "rule": rule, "table": table,
           "decision": decision, "filter_only_peak_pct_median": filt, "trials_total": ntr,
           "part_b_check": {"n": len(pbc), "max_abs_diff_pct": max(pbc) if pbc else None},
           "subject_files_sha256": {f"sub{s:02d}.json": eeg_io.sha256_file(d / f"sub{s:02d}.json") for s in subs}}
    write_json(env.reports / "safety.json", out)
    write_safety_md(env, out)
    return out


def write_safety_md(env, out) -> None:
    sc = env.s3["safety"]
    rule = out["rule"]
    L = ["# Stage 3 safety test: known signals added at C3 (sessions 1-2, 25 subjects)", "",
         f"Generated by `preprocessing/EEG/run_stage3.py safety-summary`; config hash `{out['config_hash'][:16]}`.",
         "", "Signals, time-locked to the action cue, added at C3 of the steps 1-5 EEG in both sessions; the same "
         "signal also added to V at the leak fraction shown (brain activity reaching the EOG). Survival = projection "
         "of the cue-locked average of (output with - output without the signals) at C3 on the cue-locked average "
         "of the same signal after band filtering only (filter losses are not counted). Direction 1->2: session-1 "
         "weights on session-2 recordings. Median and worst of 25 subjects; sub03 listed separately.", "",
         f"Rule (fixed before the run): at {100 * rule['leak_fraction']:g} % leak the median subject keeps >= "
         f"{rule['min_median_survival_pct']:g} % in each direction; the 8-30 Hz band needs both bursts.", ""]
    for n, sd in sc["signals"].items():
        band, meth = sd["band"], env.band[sd["band"]]["method"]
        desc = (f"{sd['amplitude_uv']:g} uV {'negative ' if sd.get('polarity', 1) < 0 else ''}Hann wave, "
                f"{sd['duration_s']:g} s" if sd["shape"] == "hann" else
                f"{sd['amplitude_uv']:g} uV {sd['freq_hz']:g} Hz burst, {sd['duration_s']:g} s (Tukey {sd['taper']:g})")
        L += [f"## {n}: {desc}; band {band}, method {meth}", "",
              "| leak to V | 1->2 median | 1->2 worst | 2->1 median | 2->1 worst | sub03 1->2 | sub03 2->1 |",
              "|---|---|---|---|---|---|---|"]
        for a, _ in out["table"][n]["1->2"].items():
            r12, r21 = out["table"][n]["1->2"][a], out["table"][n]["2->1"][a]
            L.append(f"| {100 * float(a):g} % | {r12['median']:.1f} | {r12['worst']:.1f} ({r12['worst_subject']}) | "
                     f"{r21['median']:.1f} | {r21['worst']:.1f} ({r21['worst_subject']}) | {r12['sub03']:.1f} | "
                     f"{r21['sub03']:.1f} |")
        L += ["", f"Band filter alone keeps {out['filter_only_peak_pct_median'][n]['1->2']:.1f} % of the added "
              f"signal's peak (median, session 2; reference only, includes the filter delay).", ""]
    L += ["## Decision", "", "| band | tested method | medians at the rule's leak | passed | method used |",
          "|---|---|---|---|---|"]
    for band, d in out["decision"].items():
        med = "; ".join(f"{k} {v:.1f}" for k, v in d["medians_at_rule_leak"].items())
        L.append(f"| {band} | {d['tested_method']} | {med} | {'yes' if d['passed'] else 'NO'} | {d['method']}"
                 f"{' (limitation: kept although it failed)' if d['limitation'] else ''} |")
    pc = out["part_b_check"]
    L += ["", f"Check: the slow wave at 0 % leak reproduces the Part B safety-wave survival of "
          f"{env.band['slow']['method']} ({pc['n']} subject-sessions, max difference {pc['max_abs_diff_pct']:.1e} "
          f"percentage points). Trials: {out['trials_total']['1->2']} (session 2), {out['trials_total']['2->1']} "
          f"(session 1).", ""]
    p = env.reports / "safety_table.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ weights
def decision_methods(env: eye_final.Stage3) -> dict:
    p = env.reports / "safety.json"
    if not p.exists():
        raise RuntimeError("safety.json missing: run safety and safety-summary first")
    j = json.loads(p.read_text(encoding="utf-8"))
    if j["config_hash"] != env.config_hash:
        raise RuntimeError("safety.json was made with a different config")
    return {b: j["decision"][b]["method"] for b in eye_final.BANDS}, eeg_io.sha256_file(p)


def learn_subject(env: eye_final.Stage3, subject: int, methods: dict, log) -> dict:
    t0 = time.time()
    st, digest = env.settings(subject)
    kinds = {b: eye_final.parse_method(methods[b])[0] for b in eye_final.BANDS}
    used = [b for b in eye_final.BANDS if kinds[b] != "none"]
    k = len(env.ctx.channels61)
    G = {b: {s: np.zeros((3 + k, 3 + k)) for s in env.learn_sessions} for b in used}
    recs = {}
    for rid in env.s2.rids(subject, env.learn_sessions):
        ses = eeg_io.parse_rid(rid)[1]
        inp = env.inputs(rid)
        T, Y = inp["T"], inp["Y"]
        ep = eye_compare.eog_part(env.pb, inp["e250"])
        m = eye_compare.masks(env.pb, T, inp["sm"], inp["good"], inp["usable"], ep)
        del inp
        for b in used:
            pbb = env.band[b]["part_b_band"]
            if kinds[b] == "C":                                       # Part B W["A"]: broadband, stage 1 sample set
                G[b][ses] += eye.gram(ep["H"], ep["V"], Y, m["train"])
            else:                                                     # Part B W["B"]: in the band, minus its settling
                d = ep["bands"][pbb]
                Yb = filters.causal_filter(Y, env.ctx.band_sos[pbb], init="zero")
                G[b][ses] += eye.gram(d["H"], d["V"], Yb, m["eval"][pbb])
                del Yb
        info = env.s2.out / rid[:5] / rid / "info.json"
        recs[rid] = {"session": ses, "info_json_sha256": eeg_io.sha256_file(info), "samples": T}
        del Y, ep, m
    arrays, sets = {}, {}
    for ses, src in sorted(env.start_from.items()):
        key = eye_final.start_key(src)
        sets[key] = {"sessions": list(src), "used_for_session": ses, "fit_samples": {}}
        for b in used:
            Gs = sum(G[b][s] for s in src)
            arrays[f"{b}_W_{key}"] = eye.solve_weights(Gs)
            arrays[f"{b}_Cxx_{key}"] = Gs[:3, :3] / Gs[0, 0]
            sets[key]["fit_samples"][b] = int(Gs[0, 0])
    for b in used:
        for s in env.learn_sessions:
            arrays[f"{b}_G_ses{s}"] = G[b][s]
    d = env.weights_dir(subject)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "start_weights.partial.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, d / "start_weights.npz")
    js = {"subject": subject, "stage": "stage3_start_weights", "config_hash": env.config_hash,
          "code_sha256": env.code_sha256, "config_hash_part_a": env.s2.ctx.config_hash, "settings_digest": digest,
          "methods": methods, "start_sets": sets, "arrays": sorted(arrays), "channels": env.ctx.channels61,
          "recordings": recs, "npz_sha256": eeg_io.sha256_file(d / "start_weights.npz"),
          "seconds": round(time.time() - t0, 1)}
    write_json(d / "start_weights.json", js)
    return js


def write_manifest(env: eye_final.Stage3) -> dict:
    methods, safety_sha = decision_methods(env)
    subs = {}
    for s in env.subjects:
        d = env.weights_dir(s)
        js = json.loads((d / "start_weights.json").read_text(encoding="utf-8"))
        if js["config_hash"] != env.config_hash or js["code_sha256"] != env.code_sha256 or js["methods"] != methods:
            raise RuntimeError(f"sub{s:02d}: starting weights made with another config, code or method")
        if eeg_io.sha256_file(d / "start_weights.npz") != js["npz_sha256"]:
            raise RuntimeError(f"sub{s:02d}: start_weights.npz checksum mismatch")
        subs[f"sub{s:02d}"] = {"start_weights.json": eeg_io.sha256_file(d / "start_weights.json"),
                               "start_weights.npz": js["npz_sha256"]}
    man = {"stage": "eeg_v1_stage3", "config_hash": env.config_hash, "code_sha256": env.code_sha256,
           "methods": methods, "safety_json_sha256": safety_sha,
           "start_weights_from": {str(k): list(v) for k, v in env.start_from.items()},
           "filter_delay_ms": env.delay_ms, "lookahead_ms": float(eye_final.to_250hz.LOOKAHEAD_MS),
           "eeg_source": env.cfg_a["paths"]["output"], "eog_source": env.cfg_a["paths"]["eog_cache"],
           "subjects": subs}
    write_json(env.out / "manifest.json", man)
    return man


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["safety", "safety-summary", "weights", "manifest"])
    ap.add_argument("--subjects", type=int, nargs="*")
    args = ap.parse_args()
    t0 = time.time()
    env = eye_final.get_env()
    install_guards(env)
    subjects = args.subjects or env.subjects
    if not set(subjects) <= set(env.subjects):
        raise eeg_io.InputError(f"--subjects {subjects}: not in run.subjects")

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    log(f"phase {args.phase}; config {env.config_hash[:12]}; subjects {subjects}")
    extra, failed = {}, []
    if args.phase == "safety":
        for s in subjects:
            try:
                r = safety_subject(env, s, log)
                write_json(env.reports / "safety" / f"sub{s:02d}.json", r)
                pbc = r["part_b_check_slow_wave_0pct"]
                log(f"sub{s:02d}: {r['seconds']['total']} s; slow wave 10 % "
                    f"{r['results']['slow_wave']['1->2']['survival_pct']['0.1']:.1f}/"
                    f"{r['results']['slow_wave']['2->1']['survival_pct']['0.1']:.1f}; Part B check max diff "
                    f"{max((v['abs_diff'] for v in pbc.values()), default=float('nan')):.1e}")
            except Exception as ex:
                failed.append(s)
                log(f"sub{s:02d}: FAILED {type(ex).__name__}: {ex}\n{traceback.format_exc(limit=4)}")
    elif args.phase == "safety-summary":
        out = safety_summary(env)
        extra["decision"] = out["decision"]
        for b, d in out["decision"].items():
            log(f"{b}: {d['tested_method']} {'PASS' if d['passed'] else 'FAIL'} -> {d['method']}")
    elif args.phase == "weights":
        methods, _ = decision_methods(env)
        log(f"methods {methods}")
        for s in subjects:
            try:
                js = learn_subject(env, s, methods, log)
                log(f"sub{s:02d}: {js['seconds']} s; fit samples "
                    f"{ {k: v['fit_samples'] for k, v in js['start_sets'].items()} }")
            except Exception as ex:
                failed.append(s)
                log(f"sub{s:02d}: FAILED {type(ex).__name__}: {ex}\n{traceback.format_exc(limit=4)}")
    elif args.phase == "manifest":
        man = write_manifest(env)
        extra["methods"] = man["methods"]
        log(f"manifest: methods {man['methods']}; {len(man['subjects'])} subjects")
    opened = check_opened()
    tag = "all" if not args.subjects else f"s{min(subjects):02d}-{max(subjects):02d}"
    rec = {"phase": args.phase, "subjects": subjects, "failed": failed, "config_hash": env.config_hash,
           "seconds": round(time.time() - t0, 1), **opened, **extra}
    write_json(env.reports / "runs" / f"{args.phase}_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json", rec)
    log(f"done in {rec['seconds']} s; data files opened {opened['data_files_opened']} by session "
        f"{opened['by_session']}; session-3 or sealed: 0; failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
