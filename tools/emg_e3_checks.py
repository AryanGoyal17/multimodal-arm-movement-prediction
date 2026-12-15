"""E3: EMG checks (report only).

A. ME vs MI: per-trial log10 RMS ratio (action cue+0.5..+3.5 s vs rest code8+0.5..+3.0 s) in the
   20-45 Hz zero-phase band, all 450 recordings.
B. EMG onset latency for late_end vs normal trials in realMove recordings with late_end trials.

The method is fixed in reports/emg_condition_check.md and reports/emg_onset_check.md (text above the
RESULTS marker). This script only replaces the text below that marker and never touches the method
text, data/cache/eeg_250hz or any flag.

Run: .\\.venv\\Scripts\\python.exe -I -u tools\\emg_e3_checks.py [--workers 8] [--limit N] [--only id,id]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats

ROOT = Path(__file__).resolve().parents[1]
EMG_DIR = ROOT / "data" / "cache" / "emg_2500hz"
EEG_DIR = ROOT / "data" / "cache" / "eeg_250hz"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
MARKER = "<!-- RESULTS BELOW: written by tools/emg_e3_checks.py; everything above this line is the pre-registered method -->"

FS = 2500
CLAB = ["EMG_1", "EMG_2", "EMG_3", "EMG_4", "EMG_5", "EMG_6", "EMG_ref"]
MUSCLE = list(range(6))  # EMG_1..EMG_6
REF = 6
SOS = signal.butter(4, [20, 45], btype="bandpass", fs=FS, output="sos")
ACT = (1250, 8750)    # cue + 0.5 .. + 3.5 s
REST = (1250, 7500)   # code8 + 0.5 .. + 3.0 s
ACT_THR = math.log10(2.0)
VERDICT_THR = 0.5
AMBIG = (0.25, 0.75)
ENV_N = 125           # 50 ms centred
BASE = 2500           # cue - 1.0 .. 0 s
SEARCH = 10000        # cue .. cue + 4.0 s
SUSTAIN = 250         # 100 ms
OFF_SUSTAIN = 1250    # 500 ms
OFF_END = 7500        # search offset start up to code8 + 3.0 s

log = logging.getLogger("e3")


class E3Error(RuntimeError):
    pass


def first_run(mask: np.ndarray, n: int) -> int:
    """Index of the first position i with mask[i:i+n] all True, or -1."""
    if mask.size < n:
        return -1
    c = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    ok = (c[n:] - c[:-n]) == n
    idx = np.flatnonzero(ok)
    return int(idx[0]) if idx.size else -1


def process(job: dict) -> dict:
    rid = job["recording_id"]
    d = Path(job["cache_dir"])
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    clab = info["signal"]["clab"]
    if clab != CLAB:
        raise E3Error(f"{rid}: clab {clab} != {CLAB}")
    res = np.asarray(info["signal"]["resolution"], dtype=np.float64)
    sig = np.load(d / "signal.npy", mmap_mode="r", allow_pickle=False)
    if sig.dtype != np.int16 or sig.shape[1] != 7:
        raise E3Error(f"{rid}: signal {sig.dtype} {sig.shape}")
    T = sig.shape[0]
    with np.load(d / "markers.npz", allow_pickle=False) as z:
        src, pos, toe = z["source"], z["pos_orig"], z["toe"]
    m = src == "mrk"
    mpos, mtoe = pos[m].astype(np.int64), toe[m].astype(np.int64)
    order = np.argsort(mpos, kind="stable")
    mpos, mtoe = mpos[order], mtoe[order]

    cue = np.asarray(job["cue_sample_orig"], dtype=np.int64)
    code = np.asarray(job["cue_code"], dtype=np.int64)
    c2e = np.asarray(job["cue_to_end_s"], dtype=np.float64)
    lo = np.asarray(job["seg_lo"], dtype=np.float64)
    hi = np.asarray(job["seg_hi"], dtype=np.float64)
    n = cue.size
    end = np.empty(n, dtype=np.int64)
    for i in range(n):
        j = np.flatnonzero((mpos == cue[i]) & (mtoe == code[i]))
        if j.size != 1:
            raise E3Error(f"{rid}: cue {cue[i]} code {code[i]} found {j.size}x in mrk")
        j = int(j[0])
        if j + 1 >= mpos.size or mtoe[j + 1] != 8:
            raise E3Error(f"{rid}: marker after cue {cue[i]} is not code 8")
        if abs(mpos[j + 1] - cue[i] - c2e[i] * FS) > 1.0:
            raise E3Error(f"{rid}: code 8 at {mpos[j+1]} inconsistent with cue_to_end_s {c2e[i]}")
        end[i] = mpos[j + 1]
    c0, e0 = cue - 1, end - 1

    a0, a1 = c0 + ACT[0], c0 + ACT[1]
    r0, r1 = e0 + REST[0], e0 + REST[1]
    act_ok = (a0 >= lo) & (a1 <= hi) & (a0 >= 0) & (a1 <= T)
    rest_ok = (r0 >= lo) & (r1 <= hi) & (r0 >= 0) & (r1 <= T)
    # post-hoc diagnostic (added after the 4-recording test run; not part of the fixed method):
    # pre-cue window cue - 1.0 .. 0 s as the reference instead of the post-code-8 rest window
    p0, p1 = c0 - BASE, c0
    pre_ok = (p0 >= lo) & (p1 <= hi) & (p0 >= 0)

    rms_a = np.full((n, 7), np.nan)
    rms_r = np.full((n, 7), np.nan)
    rms_p = np.full((n, 7), np.nan)
    do_onset = job["onset"]
    if do_onset:
        b0 = c0 - BASE
        base_ok = (b0 >= lo) & (c0 <= hi) & (b0 >= 0)
        on = np.full((n, 6), np.nan)
        off = np.full((n, 6), np.nan)
        mu = np.full((n, 6), np.nan)
        sd = np.full((n, 6), np.nan)
    for k in range(7):
        x = sig[:, k].astype(np.float64) * res[k]
        y2 = signal.sosfiltfilt(SOS, x)
        del x
        np.square(y2, out=y2)
        cs = np.empty(T + 1)
        cs[0] = 0.0
        np.cumsum(y2, out=cs[1:])
        rms_a[act_ok, k] = np.sqrt((cs[a1[act_ok]] - cs[a0[act_ok]]) / (ACT[1] - ACT[0]))
        rms_r[rest_ok, k] = np.sqrt((cs[r1[rest_ok]] - cs[r0[rest_ok]]) / (REST[1] - REST[0]))
        rms_p[pre_ok, k] = np.sqrt((cs[p1[pre_ok]] - cs[p0[pre_ok]]) / BASE)
        del cs
        if do_onset and k < 6:
            env = np.sqrt(ndimage.uniform_filter1d(y2, size=ENV_N, mode="nearest"))
            for i in np.flatnonzero(base_ok):
                b = env[c0[i] - BASE:c0[i]]
                mu[i, k], sd[i, k] = b.mean(), b.std()
                thr = mu[i, k] + 3.0 * sd[i, k]
                s_end = min(c0[i] + SEARCH + SUSTAIN - 1, T, int(hi[i]))
                t = first_run(env[c0[i]:s_end] > thr, SUSTAIN)
                if t < 0 or t >= SEARCH:
                    continue
                on[i, k] = t / FS
                t_abs = c0[i] + t
                o_end = min(e0[i] + OFF_END + OFF_SUSTAIN, T, int(hi[i]))
                u = first_run(env[t_abs:o_end] <= thr, OFF_SUSTAIN)
                if u >= 0 and t_abs + u <= e0[i] + OFF_END:
                    off[i, k] = (t_abs + u - e0[i]) / FS
            del env
        del y2
    zero = (rms_a == 0) | (rms_r == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log10(rms_a / rms_r)
    lr[zero] = np.nan
    zp = (rms_a == 0) | (rms_p == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lrp = np.log10(rms_a / rms_p)
    lrp[zp] = np.nan
    out = {"recording_id": rid, "T": T, "end_sample_orig": end, "act_ok": act_ok, "rest_ok": rest_ok,
           "pre_ok": pre_ok, "rms_a": rms_a, "rms_r": rms_r, "rms_p": rms_p, "lr": lr, "lrp": lrp,
           "n_zero": int(zero.sum())}
    if do_onset:
        out.update(on=on, off=off, mu=mu, sd=sd, base_ok=base_ok)
    return out


def write_results(md: Path, text: str) -> str:
    cur = md.read_text(encoding="utf-8")
    if MARKER not in cur:
        raise E3Error(f"{md}: marker line missing; method text must not be regenerated")
    head = cur.split(MARKER)[0]
    sha = hashlib.sha256(head.encode("utf-8")).hexdigest()
    md.write_text(head + MARKER + "\n\n" + text.replace("{METHOD_SHA}", sha), encoding="utf-8")
    return sha


def pct(v, ps=(0, 5, 25, 50, 75, 95, 100)):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return "n/a" if v.size == 0 else " / ".join(f"{np.percentile(v, p):.3f}" for p in ps)


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return u.statistic / (a.size * b.size), u.pvalue


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="test: only the first N recordings (no reports written)")
    ap.add_argument("--only", default="", help="test: comma-separated recording ids (no reports written)")
    args = ap.parse_args()
    test = bool(args.limit or args.only)

    LOGS.mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOGS / f"emg_e3_{ts}.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    t_start = time.time()

    trials = pd.read_csv(EEG_DIR / "trials.csv", low_memory=False)
    segs = pd.read_csv(EEG_DIR / "segments.csv")
    idx = pd.read_csv(EMG_DIR / "index.csv")
    if len(idx) != 450 or (idx.status != "OK").any():
        raise E3Error("EMG index is not 450 x OK")
    kept = segs[segs.status == "KEPT"].set_index("segment_id")
    miss = set(trials.segment_id) - set(kept.index)
    if miss:
        raise E3Error(f"trials in non-KEPT segments: {sorted(miss)[:5]}")
    trials["seg_lo"] = trials.segment_id.map(kept.start_s) * FS
    trials["seg_hi"] = trials.segment_id.map(kept.end_s) * FS
    late_me = sorted(trials[(trials.condition == "realMove") & (trials.late_end.astype(bool))].recording_id.unique())
    log.info("trials %d, recordings %d, onset recordings (realMove with late_end) %d: %s",
             len(trials), trials.recording_id.nunique(), len(late_me), ", ".join(late_me))

    rec_ids = sorted(trials.recording_id.unique())
    if args.only:
        rec_ids = [r for r in rec_ids if r in set(args.only.split(","))]
    elif args.limit:
        rec_ids = rec_ids[: args.limit]
    cdir = idx.set_index("canonical_id").cache_dir
    nsamp = idx.set_index("canonical_id").n_samples
    groups = {r: g.sort_values("cue_sample_orig") for r, g in trials.groupby("recording_id")}
    jobs = []
    for r in sorted(rec_ids, key=lambda r: -int(nsamp[r])):
        g = groups[r]
        p = Path(cdir[r])
        if not p.is_absolute():
            p = EMG_DIR / p
        if not (p / "signal.npy").is_file():
            raise E3Error(f"{r}: no signal.npy in {p}")
        jobs.append({"recording_id": r, "cache_dir": str(p), "onset": r in late_me,
                     **{c: g[c].to_numpy() for c in ["cue_sample_orig", "cue_code", "cue_to_end_s", "seg_lo", "seg_hi"]}})

    results = {}
    tot = sum(int(nsamp[j["recording_id"]]) for j in jobs)
    done = 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process, j): j["recording_id"] for j in jobs}
        for k, f in enumerate(cf.as_completed(futs), 1):
            r = futs[f]
            results[r] = f.result()  # any error stops the run (no silent fallback)
            done += int(nsamp[r])
            el = time.time() - t_start
            log.info("[%d/%d] %s | elapsed %.1f min | ETA %.1f min", k, len(jobs), r, el / 60,
                     el / done * (tot - done) / 60)

    # ---------- per-trial table (A) ----------
    rows = []
    for r in rec_ids:
        g, o = groups[r], results[r]
        lr = o["lr"]
        lrmax = np.where(np.isfinite(lr[:, MUSCLE]).all(1), np.nanmax(np.where(np.isfinite(lr[:, MUSCLE]), lr[:, MUSCLE], -np.inf), 1), np.nan)
        lrmax[~np.isfinite(lrmax)] = np.nan
        argm = np.where(np.isfinite(lrmax), np.nanargmax(np.where(np.isfinite(lr[:, MUSCLE]), lr[:, MUSCLE], -np.inf), 1), -1)
        df = pd.DataFrame({"trial_id": g.trial_id.to_numpy(), "recording_id": r, "condition": g.condition.to_numpy(),
                           "late_end": g.late_end.astype(bool).to_numpy(), "cue_sample_orig": g.cue_sample_orig.to_numpy(),
                           "end_sample_orig": o["end_sample_orig"], "action_ok": o["act_ok"], "rest_ok": o["rest_ok"]})
        for k, c in enumerate(CLAB):
            df[f"LR_{c}"] = lr[:, k]
        df["LR_max"] = lrmax
        df["argmax_channel"] = [CLAB[a] if a >= 0 else "" for a in argm]
        df["valid"] = np.isfinite(lrmax)
        df["clear_activation"] = np.where(df.valid, lrmax >= ACT_THR, pd.NA)
        df["ref_activation"] = np.where(np.isfinite(lr[:, REF]), lr[:, REF] >= ACT_THR, pd.NA)
        for k in MUSCLE + [REF]:
            df[f"rmsA_uV_{CLAB[k]}"] = o["rms_a"][:, k]
            df[f"rmsR_uV_{CLAB[k]}"] = o["rms_r"][:, k]
        # post-hoc diagnostic: action vs pre-cue (cue -1..0 s)
        lp = o["lrp"][:, MUSCLE]
        fin = np.isfinite(lp).all(1)
        df["posthoc_pre_ok"] = o["pre_ok"]
        for k in MUSCLE + [REF]:
            df[f"posthoc_LRpre_{CLAB[k]}"] = o["lrp"][:, k]
            df[f"posthoc_rmsP_uV_{CLAB[k]}"] = o["rms_p"][:, k]
        df["posthoc_LRpre_max"] = np.where(fin, np.max(np.where(fin[:, None], lp, 0.0), 1), np.nan)
        df["posthoc_act_pre"] = np.where(fin, df["posthoc_LRpre_max"] >= ACT_THR, pd.NA)
        rows.append(df)
    tt = pd.concat(rows, ignore_index=True)

    # ---------- per-recording table (A) ----------
    meta = trials.groupby("recording_id").agg(subject=("subject", "first"), session=("session", "first"),
                                              task=("task", "first"), condition=("condition", "first"),
                                              shared_recording=("shared_recording", "first"),
                                              segment_id=("segment_id", "first"),
                                              n_late_end=("late_end", "sum"))
    rec = []
    for r in rec_ids:
        d = tt[tt.recording_id == r]
        v = d[d.valid]
        row = {"recording_id": r, **meta.loc[r].to_dict(),
               "segment_start_s": kept.start_s[meta.segment_id[r]], "segment_end_s": kept.end_s[meta.segment_id[r]],
               "n_trials": len(d), "n_valid": len(v), "n_action_na": int((~d.action_ok).sum()),
               "n_rest_na": int((~d.rest_ok).sum()), "n_zero_rms": results[r]["n_zero"],
               "median_LR_max": v.LR_max.median(), "frac_act": v.clear_activation.astype(bool).mean() if len(v) else np.nan}
        for c in CLAB:
            row[f"median_LR_{c}"] = d[f"LR_{c}"].median()
        fr = d.ref_activation.dropna()
        row["frac_act_EMG_ref"] = fr.astype(bool).mean() if len(fr) else np.nan
        for c in CLAB:
            row[f"median_rmsA_uV_{c}"] = d[f"rmsA_uV_{c}"].median()
            row[f"median_rmsR_uV_{c}"] = d[f"rmsR_uV_{c}"].median()
        dom = int(np.nanargmax([row[f"median_LR_{CLAB[k]}"] for k in MUSCLE]))
        row["dominant_channel"] = CLAB[dom]
        fa = row["frac_act"]
        row["emg_verdict"] = "movement" if fa >= VERDICT_THR else "no movement"
        row["label_match"] = (row["emg_verdict"] == "movement") == (row["condition"] == "realMove")
        row["ambiguous"] = AMBIG[0] <= fa <= AMBIG[1]
        pv = d[d.posthoc_LRpre_max.notna()]
        row["posthoc_n_valid_pre"] = len(pv)
        row["posthoc_median_LRpre_max"] = pv.posthoc_LRpre_max.median()
        row["posthoc_frac_act_pre"] = pv.posthoc_act_pre.astype(bool).mean() if len(pv) else np.nan
        row["posthoc_median_LRpre_EMG_ref"] = d.posthoc_LRpre_EMG_ref.median()
        row["posthoc_verdict_pre"] = "movement" if row["posthoc_frac_act_pre"] >= VERDICT_THR else "no movement"
        row["posthoc_label_match_pre"] = (row["posthoc_verdict_pre"] == "movement") == (row["condition"] == "realMove")
        for c in CLAB:
            row[f"posthoc_median_rmsP_uV_{c}"] = d[f"posthoc_rmsP_uV_{c}"].median()
        rec.append(row)
    rt = pd.DataFrame(rec)

    if test:
        cols = ["recording_id", "condition", "n_valid", "n_rest_na", "median_LR_max", "frac_act",
                "median_LR_EMG_ref", "dominant_channel", "emg_verdict", "label_match"]
        log.info("TEST run (no reports written):\n%s", rt[cols].to_string(index=False))
        for r in rec_ids:
            if "on" in results[r]:
                o = results[r]
                log.info("onset test %s: detected primary %d/%d", r, np.isfinite(o["on"]).any(1).sum(), len(o["on"]))
        log.info("elapsed %.1f min", (time.time() - t_start) / 60)
        return 0

    tt.to_csv(REPORTS / "emg_condition_check_trials.csv", index=False)
    rt.to_csv(REPORTS / "emg_condition_check.csv", index=False)
    sha_a = write_results(REPORTS / "emg_condition_check.md", report_a(rt, tt, ts, time.time() - t_start))

    # ---------- B ----------
    ob = []
    for r in late_me:
        g, o = groups[r], results[r]
        dom = rt.set_index("recording_id").dominant_channel[r]
        kd = CLAB.index(dom)
        on, off = o["on"], o["off"]
        any_on = np.where(np.isfinite(on).any(1), np.nanmin(np.where(np.isfinite(on), on, np.inf), 1), np.nan)
        ob.append(pd.DataFrame({
            "trial_id": g.trial_id.to_numpy(), "recording_id": r, "task": g.task.to_numpy(),
            "late_end": g.late_end.astype(bool).to_numpy(), "cue_to_end_s": g.cue_to_end_s.to_numpy(),
            "baseline_ok": o["base_ok"], "dominant_channel": dom,
            "baseline_mean_uV": o["mu"][:, kd], "baseline_sd_uV": o["sd"][:, kd],
            "onset_s": on[:, kd], "onset_any_s": any_on, "offset_minus_end_s": off[:, kd],
            **{f"onset_s_{CLAB[k]}": on[:, k] for k in MUSCLE}}))
    bt = pd.concat(ob, ignore_index=True)
    bt.to_csv(REPORTS / "emg_onset_check.csv", index=False)
    sha_b = write_results(REPORTS / "emg_onset_check.md", report_b(bt, rt, ts))
    log.info("method sha256: A %s, B %s", sha_a, sha_b)
    log.info("E3 done: %d recordings, %d trials; elapsed %.1f min", len(rt), len(tt), (time.time() - t_start) / 60)
    return 0


def report_a(rt: pd.DataFrame, tt: pd.DataFrame, ts: str, el: float) -> str:
    me, mi = rt[rt.condition == "realMove"], rt[rt.condition == "MI"]
    L = [f"## Results (run {ts}, {el/60:.1f} min; method text above unchanged, sha256 {{METHOD_SHA}})", ""]
    L += [f"- Recordings {len(rt)} (realMove {len(me)}, MI {len(mi)}); trials {len(tt)}, valid {int(tt.valid.sum())}; "
          f"action-window NA {int((~tt.action_ok).sum())}, rest-window NA {int((~tt.rest_ok).sum())} "
          f"(outside the KEPT segment); zero-RMS cases {int(rt.n_zero_rms.sum())}.", ""]
    a1, p1 = auc(me.median_LR_max, mi.median_LR_max)
    a2, p2 = auc(me.frac_act, mi.frac_act)
    vt = tt[tt.valid]
    a3, _ = auc(vt[vt.condition == "realMove"].LR_max, vt[vt.condition == "MI"].LR_max)
    L += ["### Separation", "",
          "| measure | ME percentiles 0/5/25/50/75/95/100 | MI percentiles 0/5/25/50/75/95/100 | AUC (ME>MI) | gap min(ME)-max(MI) |",
          "|---|---|---|---|---|",
          f"| per-recording median LR_max | {pct(me.median_LR_max)} | {pct(mi.median_LR_max)} | {a1:.4f} (p={p1:.2g}) | {me.median_LR_max.min()-mi.median_LR_max.max():+.3f} |",
          f"| per-recording frac_act | {pct(me.frac_act)} | {pct(mi.frac_act)} | {a2:.4f} (p={p2:.2g}) | {me.frac_act.min()-mi.frac_act.max():+.3f} |",
          f"| trial LR_max (pooled) | {pct(vt[vt.condition=='realMove'].LR_max)} | {pct(vt[vt.condition=='MI'].LR_max)} | {a3:.4f} | |",
          "", "Binned per-recording median LR_max (log10 RMS ratio; 0.301 = 2x):", "",
          "| bin | ME | MI |", "|---|---|---|"]
    edges = [-np.inf, 0, 0.1, 0.2, ACT_THR, 0.5, 0.75, 1.0, 1.5, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        L.append(f"| [{lo:.3g}, {hi:.3g}) | {int(((me.median_LR_max>=lo)&(me.median_LR_max<hi)).sum())} | {int(((mi.median_LR_max>=lo)&(mi.median_LR_max<hi)).sum())} |")
    L += ["", "Binned per-recording frac_act:", "", "| bin | ME | MI |", "|---|---|---|"]
    fe = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0000001]
    for lo, hi in zip(fe[:-1], fe[1:]):
        L.append(f"| [{lo:.2f}, {min(hi,1):.2f}{']' if hi>1 else ')'} | {int(((me.frac_act>=lo)&(me.frac_act<hi)).sum())} | {int(((mi.frac_act>=lo)&(mi.frac_act<hi)).sum())} |")
    L += ["", "Per-channel median of per-recording median LR (EMG_ref reported separately, not in LR_max):", "",
          "| channel | ME | MI | AUC (ME>MI) |", "|---|---|---|---|"]
    for c in CLAB:
        a, _ = auc(me[f"median_LR_{c}"], mi[f"median_LR_{c}"])
        L.append(f"| {c} | {me[f'median_LR_{c}'].median():.3f} | {mi[f'median_LR_{c}'].median():.3f} | {a:.4f} |")
    L += ["", f"EMG_ref alone (LR_ref >= 0.301): fraction of trials, percentiles over recordings: ME {pct(me.frac_act_EMG_ref)}; MI {pct(mi.frac_act_EMG_ref)}.",
          f"Dominant channel counts (ME): {me.dominant_channel.value_counts().to_dict()}.",
          f"Median rest RMS (µV, 20-45 Hz) over recordings, EMG_1..6 / EMG_ref: " +
          ", ".join(f"{c} {rt[f'median_rmsR_uV_{c}'].median():.2f}" for c in CLAB) + ".", ""]
    mm = rt[~rt.label_match]
    L += ["### Recordings whose EMG does not match the label (fixed rule: frac_act >= 0.5 = movement)", ""]
    cols = ["recording_id", "condition", "median_LR_max", "frac_act", "median_LR_EMG_ref", "n_valid", "shared_recording"]
    L += [tbl(mm[cols]) if len(mm) else "- none", ""]
    am = rt[rt.ambiguous]
    L += ["### Ambiguous recordings (0.25 <= frac_act <= 0.75)", "", tbl(am[cols]) if len(am) else "- none", ""]
    sh = rt[rt.recording_id.isin(["sub17_ses1_twist_MI", "sub17_ses1_twist_realMove", "sub14_ses1_multigrasp_MI",
                                   "sub14_ses1_twist_realMove", "sub16_ses1_multigrasp_MI", "sub16_ses1_twist_realMove"])]
    L += ["### Shared files (EMG signals byte-identical within each pair; each file's trials lie in its own segment)", "",
          tbl(sh[["recording_id", "condition", "segment_start_s", "segment_end_s", "n_valid", "median_LR_max", "frac_act",
                  "median_LR_EMG_ref", "emg_verdict", "label_match"]]), ""]
    s17 = sh[sh.recording_id.str.startswith("sub17")].set_index("recording_id")
    if len(s17) == 2:
        mv = [f"{s17.segment_start_s[r]:.1f}-{s17.segment_end_s[r]:.1f} s (assigned {s17.condition[r]})"
              for r in s17.index if s17.emg_verdict[r] == "movement"]
        L += [f"**sub17 ses1 twist:** segment(s) that look like movement by the fixed rule: {'; '.join(mv) if mv else 'none'}. "
              f"Authors' assignment {'confirmed' if s17.label_match.all() else 'NOT confirmed'} by EMG.", ""]
    L += ["### MI recordings: fraction of trials with clear EMG activation", "",
          f"Percentiles 0/5/25/50/75/95/100: {pct(mi.frac_act)}; recordings with frac_act > 0: {int((mi.frac_act>0).sum())}/{len(mi)}; "
          f"> 0.1: {int((mi.frac_act>0.1).sum())}; > 0.25: {int((mi.frac_act>0.25).sum())}.", "",
          "MI recordings with frac_act > 0.10:", ""]
    hi_mi = mi[mi.frac_act > 0.10].sort_values("frac_act", ascending=False)
    L += [tbl(hi_mi[["recording_id", "frac_act", "median_LR_max", "n_valid"]]) if len(hi_mi) else "- none", ""]
    # ---- post-hoc diagnostic ----
    b1, q1 = auc(me.posthoc_median_LRpre_max, mi.posthoc_median_LRpre_max)
    b2, q2 = auc(me.posthoc_frac_act_pre, mi.posthoc_frac_act_pre)
    L += ["### POST-HOC diagnostic (not part of the fixed method)", "",
          "Added after a 4-recording test run, in which one realMove recording (sub08_ses1_reaching_realMove) fell below the rule. "
          "A possible reason is EMG in the post-code-8 rest window (e.g. returning the arm). Same band, same action window and same "
          "thresholds, but the reference is the pre-cue window cue - 1.0 .. 0 s (2500 samples, inside the KEPT segment). "
          "This window follows the class-specific pre-cue S 9/S 10 (cue - 3 s; see gigadb_docs_summary.md). "
          "The pre-registered result above stands as the primary result; this is only a diagnostic.", "",
          "| measure | ME percentiles 0/5/25/50/75/95/100 | MI percentiles | AUC (ME>MI) | gap min(ME)-max(MI) |", "|---|---|---|---|---|",
          f"| median LRpre_max | {pct(me.posthoc_median_LRpre_max)} | {pct(mi.posthoc_median_LRpre_max)} | {b1:.4f} (p={q1:.2g}) | {me.posthoc_median_LRpre_max.min()-mi.posthoc_median_LRpre_max.max():+.3f} |",
          f"| frac_act_pre | {pct(me.posthoc_frac_act_pre)} | {pct(mi.posthoc_frac_act_pre)} | {b2:.4f} (p={q2:.2g}) | {me.posthoc_frac_act_pre.min()-mi.posthoc_frac_act_pre.max():+.3f} |",
          "", "Median rest-window vs pre-cue RMS (µV) over recordings, per channel (ME | MI): " +
          ", ".join(f"{c} {me[f'median_rmsR_uV_{c}'].median():.2f}/{me[f'posthoc_median_rmsP_uV_{c}'].median():.2f} | "
                    f"{mi[f'median_rmsR_uV_{c}'].median():.2f}/{mi[f'posthoc_median_rmsP_uV_{c}'].median():.2f}" for c in CLAB) + ".", "",
          "Recordings whose label match differs between the primary rule and the post-hoc pre-cue variant, or that mismatch in the post-hoc variant:", ""]
    dd = rt[(rt.label_match != rt.posthoc_label_match_pre) | (~rt.posthoc_label_match_pre)]
    L += [tbl(dd[["recording_id", "condition", "frac_act", "label_match", "posthoc_frac_act_pre", "posthoc_label_match_pre",
                  "posthoc_median_LRpre_max"]]) if len(dd) else "- none", "",
          "Per-recording values for all 450: reports/emg_condition_check.csv; per trial: reports/emg_condition_check_trials.csv "
          "(posthoc_* columns are the diagnostic).", ""]
    return "\n".join(L)


def report_b(bt: pd.DataFrame, rt: pd.DataFrame, ts: str) -> str:
    L = [f"## Results (run {ts}; method text above unchanged, sha256 {{METHOD_SHA}})", ""]
    L += [f"- Recordings: {bt.recording_id.nunique()}; trials {len(bt)} (late_end {int(bt.late_end.sum())}, normal {int((~bt.late_end).sum())}); "
          f"baseline NA {int((~bt.baseline_ok).sum())}.", ""]
    L += ["| recording | dominant ch | late n / detected | normal n / detected | median onset late (s) | median onset normal (s) | late - normal (s) | MWU p | median offset-8 late (s) | median offset-8 normal (s) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    diffs = []
    for r, g in bt.groupby("recording_id"):
        la, no = g[g.late_end], g[~g.late_end]
        ld, nd = la.onset_s.dropna(), no.onset_s.dropna()
        p = stats.mannwhitneyu(ld, nd, alternative="two-sided").pvalue if len(ld) >= 3 and len(nd) >= 3 else np.nan
        dif = ld.median() - nd.median() if len(ld) and len(nd) else np.nan
        if np.isfinite(dif):
            diffs.append(dif)
        L.append(f"| {r} | {g.dominant_channel.iloc[0]} | {len(la)} / {len(ld)} | {len(no)} / {len(nd)} | {ld.median():.3f} | {nd.median():.3f} | "
                 f"{dif:+.3f} | {p:.3g} | {la.offset_minus_end_s.median():.3f} | {no.offset_minus_end_s.median():.3f} |")
    la, no = bt[bt.late_end], bt[~bt.late_end]
    ld, nd = la.onset_s.dropna(), no.onset_s.dropna()
    pp = stats.mannwhitneyu(ld, nd, alternative="two-sided").pvalue
    lo_, no_ = la.offset_minus_end_s.dropna(), no.offset_minus_end_s.dropna()
    po = stats.mannwhitneyu(lo_, no_, alternative="two-sided").pvalue if len(lo_) >= 3 and len(no_) >= 3 else np.nan
    la_any, no_any = la.onset_any_s.dropna(), no.onset_any_s.dropna()
    L += ["", "### Pooled", "",
          f"- Primary (dominant channel) onset: late_end median {ld.median():.3f} s (detected {len(ld)}/{len(la)}), "
          f"normal median {nd.median():.3f} s (detected {len(nd)}/{len(no)}); Mann-Whitney p = {pp:.3g}; "
          f"median of per-recording differences {np.median(diffs):+.3f} s over {len(diffs)} recordings.",
          f"- Percentiles 5/25/50/75/95 onset: late {pct(ld,(5,25,50,75,95))}; normal {pct(nd,(5,25,50,75,95))}.",
          f"- Secondary (earliest over EMG_1..6): late median {la_any.median():.3f} s, normal {no_any.median():.3f} s.",
          f"- Offset relative to code 8 (primary channel): late median {lo_.median():.3f} s (n {len(lo_)}), normal {no_.median():.3f} s (n {len(no_)}); Mann-Whitney p = {po:.3g}.",
          f"- Quality: detected onsets < 0.10 s after the cue: late {int((ld<0.1).sum())}/{len(ld)}, normal {int((nd<0.1).sum())}/{len(nd)}.",
          "", "Per-trial values: reports/emg_onset_check.csv.", ""]
    return "\n".join(L)


def tbl(df: pd.DataFrame) -> str:
    def f(x):
        return f"{x:.3f}" if isinstance(x, (float, np.floating)) else str(x)
    h = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return h + "\n" + "\n".join("| " + " | ".join(f(x) for x in row) + " |" for row in df.itertuples(index=False))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except E3Error as e:
        log.error("E3 STOPPED: %s", e)
        sys.exit(2)
