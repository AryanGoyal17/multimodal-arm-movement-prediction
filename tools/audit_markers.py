"""Phase 3: marker audit of the 250 Hz EEG cache (reads ONLY the cache, never the archive).

Uses markers.npz (mrk + mrk.misc table) and info.json of every recording listed OK in the cache index.
Judgement uses marker codes and positions only: never EEG amplitude, never the class labels in mrk.y
(y-derived class counts are reported for information only).

Expected structure per (task, condition) is inferred from the majority pattern across recordings
(stated in the summary with recording counts) and from the dataset description (Jeong et al. 2020:
50 trials per class per session; each trial = cue marker then code 8 after the 4 s task period).

Outputs: reports/marker_audit.csv (one row per recording, CLEAN/IRREGULAR + reasons),
         reports/marker_sequences.csv (full code sequence and 250 Hz positions per recording),
         reports/marker_audit_summary.md (irregularities grouped by type, examples, proposed repair rules).
No repair is applied.

Usage: .venv\\Scripts\\python.exe -I -u tools\\audit_markers.py
"""
import csv
import datetime as dt
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "eeg_250hz"
INDEX = CACHE / "index.csv"
REPORTS = ROOT / "reports"
OUT_CSV = REPORTS / "marker_audit.csv"
OUT_SEQ = REPORTS / "marker_sequences.csv"
OUT_MD = REPORTS / "marker_audit_summary.md"
TMP = ROOT / "data" / "tmp" / "audit"

FS = 2500.0
END_CODE = 8                 # code following every cue in the majority pattern (verified + reported below)
START_CODE, STOP_CODE = 13, 14   # mrk.misc Start / End
TIMING_TOL_S = 0.25          # fixed: |interval - group median| > 0.25 s is a timing irregularity
GAP_FACTOR = 2.0             # end->cue interval > 2 x group median is a pause (reported; judged by count)

FIELDS = ["canonical_id", "session", "subject", "task", "condition", "status", "reasons", "n_markers",
          "code_counts", "expected_code_counts", "n_trials_paired", "n_orphan_cue", "n_orphan_end",
          "cue_to_end_median_s", "cue_to_end_min_s", "cue_to_end_max_s", "end_to_cue_median_s",
          "end_to_cue_min_s", "n_pauses", "max_pause_s", "misc_sequence", "first_marker_s", "last_marker_s",
          "duration_s", "class_counts_from_y_info", "details", "notes", "proposed_rules_dry_run"]
EPOCH_S = 4.0                # task period of the protocol; used only to judge the proposed cue-anchored repair


def t_s(pos_orig):
    return (float(pos_orig) - 1.0) / FS     # 0-based seconds from the first sample


def rle(codes):
    out, prev, n = [], None, 0
    for c in codes:
        if c == prev:
            n += 1
        else:
            if prev is not None:
                out.append(f"{prev}" + (f"x{n}" if n > 1 else ""))
            prev, n = c, 1
    if prev is not None:
        out.append(f"{prev}" + (f"x{n}" if n > 1 else ""))
    return " ".join(out)


def load(cid, row):
    d = CACHE / row["cache_dir"]
    with np.load(d / "markers.npz", allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    return m, info


def analyse(cid, row, m, info):
    src = m["source"]
    main = src == "mrk"
    codes = m["toe"][main].astype(np.int64)
    pos = m["pos_orig"][main]
    p250 = m["pos_250"][main]
    inr = m["in_range"][main]
    misc_codes = m["toe"][~main].astype(np.int64)
    misc_pos = m["pos_orig"][~main]
    T = int(info["row"]["n_samples_orig"])
    r = {"cid": cid, "codes": codes, "pos": pos, "p250": p250, "T": T, "misc_codes": misc_codes,
         "misc_pos": misc_pos, "issues": defaultdict(list)}
    iss = r["issues"]
    # order / duplicates / range
    dpos = np.diff(pos)
    for i in np.flatnonzero(dpos < 0):
        iss["NONMONOTONIC"].append(f"#{i + 1} code {codes[i + 1]} at {t_s(pos[i + 1]):.3f}s before #{i} at {t_s(pos[i]):.3f}s")
    for i in np.flatnonzero(dpos == 0):
        kind = "same code" if codes[i] == codes[i + 1] else "different codes"
        iss["DUPLICATE"].append(f"#{i}/#{i + 1} codes {codes[i]},{codes[i + 1]} both at {t_s(pos[i]):.3f}s ({kind})")
    for i in np.flatnonzero(~inr | (pos < 1) | (pos > T)):
        iss["OUT_OF_RANGE"].append(f"#{i} code {codes[i]} pos {pos[i]:.0f} (T={T})")
    # pairing: cue (code != END) immediately followed by END
    trials, orphan_cue, orphan_end = [], [], []
    i = 0
    while i < len(codes):
        if codes[i] != END_CODE:
            if i + 1 < len(codes) and codes[i + 1] == END_CODE:
                trials.append((i, i + 1))
                i += 2
                continue
            orphan_cue.append(i)
        else:
            orphan_end.append(i)
        i += 1
    r.update(trials=trials, orphan_cue=orphan_cue, orphan_end=orphan_end)
    r["cue_to_end"] = np.array([(pos[b] - pos[a]) / FS for a, b in trials])
    r["end_to_cue"] = np.array([(pos[trials[k + 1][0]] - pos[trials[k][1]]) / FS for k in range(len(trials) - 1)])
    # stand-alone code-8 markers: time since the previous code-8 marker (trial-slot spacing check)
    r["orphan_end_gap_prev8"] = [(pos[i] - pos[j]) / FS for i in orphan_end
                                 for j in [max([q for q in range(i) if codes[q] == END_CODE], default=-1)] if j >= 0]
    # Start/End segments from mrk.misc (in position order). A Start while a segment is open closes it
    # as "unterminated"; an End with no open segment is "End without Start".
    segs, open_s, seg_notes = [], None, []
    for c_, p_ in sorted(zip(misc_codes.tolist(), misc_pos.tolist()), key=lambda x: x[1]):
        if c_ == START_CODE:
            if open_s is not None:
                segs.append((open_s, p_, "unterminated"))
            open_s = p_
        elif c_ == STOP_CODE:
            if open_s is None:
                seg_notes.append(f"End without Start at {t_s(p_):.1f}s")
            else:
                segs.append((open_s, p_, "closed"))
                open_s = None
    if open_s is not None:
        segs.append((open_s, float(T), "unterminated"))
    r["segments"] = []
    for s_, e_, kind in segs:
        m_ = (pos >= s_) & (pos <= e_)
        r["segments"].append({"start_s": t_s(s_), "end_s": t_s(e_), "kind": kind,
                              "counts": dict(sorted(Counter(codes[m_].tolist()).items()))})
    r["seg_notes"] = seg_notes
    # misc
    r["misc_seq"] = " ".join(f"{c}@{t_s(p):.1f}s" for c, p in zip(misc_codes, misc_pos))
    other_misc = sorted(set(misc_codes.tolist()) - {START_CODE, STOP_CODE})
    if other_misc:
        iss["MISC_UNEXPECTED_CODE"].append(f"mrk.misc codes {other_misc}: {r['misc_seq']}")
    if not segs:
        iss["SEGMENTS"].append(f"no Start/End segment in mrk.misc ({r['misc_seq'] or 'empty'})")
    elif len(pos):
        inside = np.zeros(len(pos), dtype=bool)
        for s_, e_, _ in segs:
            inside |= (pos >= s_) & (pos <= e_)
        outside = np.flatnonzero(~inside)
        if outside.size:
            iss["MARKERS_OUTSIDE_SEGMENTS"].append(
                f"{outside.size} markers outside every Start..End segment, e.g. #{outside[0]} code {codes[outside[0]]} "
                f"at {t_s(pos[outside[0]]):.1f}s")
    # class counts from y (information only)
    cn = m["class_name"][main]
    r["y_counts"] = " ".join(f"{k}:{v}" for k, v in sorted(Counter(cn.tolist()).items()))
    return r


def simulate_rules(r, exp_cues):
    """Dry run of the proposed repair rules (nothing is written or applied):
    1) if mrk.misc defines several segments, keep only the single Start..End segment whose cue counts match
       the expected cue counts (none or several -> unresolved);
    2) a trial is a cue immediately followed by code 8; stand-alone code-8 markers and unpaired cues are ignored;
    3) trials are anchored on the cue with a fixed EPOCH_S window, usable when cue->8 >= EPOCH_S.
    Returns (status, text): RESOLVED_COMPLETE / RESOLVED_SHORT / UNRESOLVED."""
    codes, pos = r["codes"], r["pos"]
    scope = np.ones(len(codes), dtype=bool)
    segtxt = ""
    if len(r["segments"]) > 1 or r["seg_notes"]:
        m = r.get("matching_segments", [])
        if len(m) != 1:
            return "UNRESOLVED", f"{len(m)} segments match the expected cue counts"
        sg = r["segments"][m[0]]
        scope = (pos >= sg["start_s"] * FS + 1) & (pos <= sg["end_s"] * FS + 1)
        segtxt = f"segment {sg['start_s']:.1f}-{sg['end_s']:.1f}s; "
    idx = np.flatnonzero(scope)
    usable, too_short = Counter(), 0
    for a, b in zip(idx[:-1], idx[1:]):
        if codes[a] != END_CODE and codes[b] == END_CODE:
            if (pos[b] - pos[a]) / FS >= EPOCH_S:
                usable[int(codes[a])] += 1
            else:
                too_short += 1
    short = {k: v - usable.get(k, 0) for k, v in exp_cues.items() if usable.get(k, 0) != v}
    txt = f"{segtxt}usable cue-anchored trials {dict(sorted(usable.items()))}"
    if too_short:
        txt += f"; {too_short} trials with cue->8 < {EPOCH_S:g}s"
    if not short:
        return "RESOLVED_COMPLETE", txt
    return "RESOLVED_SHORT", txt + f"; differs from expected by {short} (+ missing / - extra)"


def mode(items):
    c = Counter(items)
    v, n = c.most_common(1)[0]
    return v, n


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    with open(INDEX, newline="", encoding="utf-8") as f:
        index = {r["canonical_id"]: r for r in csv.DictReader(f)}
    ok = {c: r for c, r in index.items() if r["status"] == "OK"}
    print(f"index rows {len(index)}, OK {len(ok)}")
    # recordings whose cached signal is byte-identical (same signal.npy sha256 in the cache index)
    by_sig = defaultdict(list)
    for c, r in ok.items():
        by_sig[r["signal_sha256"]].append(c)
    shared = {c: [o for o in cs if o != c] for cs in by_sig.values() if len(cs) > 1 for c in cs}
    recs = {}
    for cid in sorted(ok):
        m, info = load(cid, ok[cid])
        recs[cid] = analyse(cid, ok[cid], m, info)

    # ---- infer expected structure per (task, condition) from the majority
    groups = defaultdict(list)
    for cid, r in recs.items():
        groups[(ok[cid]["task"], ok[cid]["condition"])].append(cid)
    expect = {}
    for g, cids in sorted(groups.items()):
        cc = [tuple(sorted(Counter(recs[c]["codes"].tolist()).items())) for c in cids]
        counts, n_counts = mode(cc)
        cue_codes = sorted(k for k, _ in counts if k != END_CODE)
        clean_seq = [c for c in cids if not recs[c]["orphan_cue"] and not recs[c]["orphan_end"]]
        c2e = np.concatenate([recs[c]["cue_to_end"] for c in cids if len(recs[c]["cue_to_end"])] or [np.array([])])
        e2c = np.concatenate([recs[c]["end_to_cue"] for c in cids if len(recs[c]["end_to_cue"])] or [np.array([])])
        med_c2e = float(np.median(c2e)) if c2e.size else float("nan")
        med_e2c = float(np.median(e2c)) if e2c.size else float("nan")
        npause = [int(np.sum(recs[c]["end_to_cue"] > GAP_FACTOR * med_e2c)) for c in cids]
        pause_mode, pause_mode_n = mode(npause)
        expect[g] = {"n": len(cids), "counts": dict(counts), "counts_n": n_counts, "cue_codes": cue_codes,
                     "alternating_n": len(clean_seq), "cue_to_end_median": med_c2e, "end_to_cue_median": med_e2c,
                     "pause_counts": dict(sorted(Counter(npause).items())), "pause_mode": pause_mode,
                     "pause_mode_n": pause_mode_n}

    # ---- judge every recording against its group expectation
    out_rows, by_type, info_by_type = [], defaultdict(list), defaultdict(list)
    for cid in sorted(recs):
        r, row = recs[cid], ok[cid]
        g = (row["task"], row["condition"])
        e = expect[g]
        iss = r["issues"]
        codes = r["codes"]
        cnt = dict(sorted(Counter(codes.tolist()).items()))
        unexpected = sorted(set(cnt) - set(e["counts"]))
        if unexpected:
            idx = [i for i, c in enumerate(codes) if c in unexpected][:3]
            iss["UNEXPECTED_CODE"].append(f"codes {unexpected}; e.g. " + ", ".join(
                f"#{i} code {codes[i]} at {t_s(r['pos'][i]):.3f}s" for i in idx))
        diff = {k: cnt.get(k, 0) - e["counts"].get(k, 0) for k in sorted(set(cnt) | set(e["counts"]))
                if cnt.get(k, 0) != e["counts"].get(k, 0)}
        cue_diff = {k: v for k, v in diff.items() if k != END_CODE}
        if cue_diff:
            iss["CODE_COUNT_CUES"].append(f"cue-code count differences vs expected (+extra/-missing): {cue_diff}")
        if END_CODE in diff:
            iss["CODE_COUNT_END8"].append(f"code-{END_CODE} count {cnt.get(END_CODE, 0)} vs expected "
                                          f"{e['counts'].get(END_CODE, 0)} ({diff[END_CODE]:+d})")
        if r["orphan_end"]:
            oe = r["orphan_end"]
            g = np.array(r["orphan_end_gap_prev8"])
            gtxt = (f"; time since previous code-{END_CODE}: median {np.median(g):.3f}s, min {g.min():.3f}s"
                    if g.size else "")
            iss["SEQUENCE_ORPHAN_END"].append(
                f"{len(oe)} code-{END_CODE} markers without a preceding cue; first at #{oe[0]} {t_s(r['pos'][oe[0]]):.3f}s, "
                f"last at #{oe[-1]} {t_s(r['pos'][oe[-1]]):.3f}s{gtxt}; pattern {rle(codes.tolist())[:120]}")
        if cid in shared:
            iss["SHARED_SIGNAL"].append(f"signal.npy is byte-identical to {shared[cid]} (same sha256 in the cache index): "
                                        f"one continuous recording stored under two names")
        if len(r["segments"]) > 1 or r["seg_notes"]:
            exp_cues = {k: v for k, v in e["counts"].items() if k != END_CODE}
            segtxt, match = [], []
            for j, sg in enumerate(r["segments"]):
                sc = {k: v for k, v in sg["counts"].items() if k != END_CODE}
                if sc == exp_cues:
                    match.append(j)
                segtxt.append(f"seg{j} {sg['start_s']:.1f}-{sg['end_s']:.1f}s ({sg['kind']}) codes {sg['counts']}")
            r["matching_segments"] = match
            iss["SEGMENTS"].append(
                "; ".join(segtxt + r["seg_notes"]) +
                (f" -> segment(s) matching the expected cue counts {exp_cues}: {['seg%d' % j for j in match]}"
                 if match else f" -> no single segment matches the expected cue counts {exp_cues}"))
        if r["orphan_cue"]:
            oc = r["orphan_cue"]
            iss["SEQUENCE_ORPHAN_CUE"].append(
                f"{len(oc)} cues not followed by code {END_CODE}; e.g. " + ", ".join(
                    f"#{i} code {codes[i]} at {t_s(r['pos'][i]):.3f}s (next: "
                    f"{codes[i + 1] if i + 1 < len(codes) else 'end of list'})" for i in oc[:3]))
        bad = [(k, x) for k, x in enumerate(r["cue_to_end"]) if abs(x - e["cue_to_end_median"]) > TIMING_TOL_S]
        if bad:
            a = r["trials"][bad[0][0]][0]
            n_short = sum(x < e["cue_to_end_median"] for _, x in bad)
            iss["TIMING_CUE_TO_END"].append(
                f"{len(bad)} trials with cue->{END_CODE} interval off the group median {e['cue_to_end_median']:.3f}s by "
                f">{TIMING_TOL_S}s ({len(bad) - n_short} longer, {n_short} shorter); e.g. trial {bad[0][0]} cue at "
                f"{t_s(r['pos'][a]):.3f}s, interval {bad[0][1]:.3f}s; range {min(x for _, x in bad):.3f}-"
                f"{max(x for _, x in bad):.3f}s; trial indices {[k for k, _ in bad][:12]}")
        short = [(k, x) for k, x in enumerate(r["end_to_cue"]) if x < e["end_to_cue_median"] - TIMING_TOL_S]
        if short:
            a = r["trials"][short[0][0]][1]
            iss["TIMING_END_TO_CUE_SHORT"].append(
                f"{len(short)} {END_CODE}->next-cue intervals shorter than group median {e['end_to_cue_median']:.3f}s "
                f"- {TIMING_TOL_S}s; e.g. after #{a} at {t_s(r['pos'][a]):.3f}s: {short[0][1]:.3f}s")
        pauses = r["end_to_cue"][r["end_to_cue"] > GAP_FACTOR * e["end_to_cue_median"]]
        notes = []
        if len(pauses) != e["pause_mode"]:
            # informational only (decided 2026-12-14 after review: pauses between runs do not affect trial
            # validity; e.g. 6 reaching recordings with complete, normally timed trials have a break of
            # 7-14 s that is below the 2 x median pause threshold)
            notes.append(f"PAUSE_COUNT: {len(pauses)} pauses (> {GAP_FACTOR:g} x {e['end_to_cue_median']:.2f}s) vs group "
                         f"mode {e['pause_mode']}; lengths {[round(float(p), 1) for p in pauses][:10]}s; longest "
                         f"{END_CODE}->cue {float(r['end_to_cue'].max()) if len(r['end_to_cue']) else float('nan'):.2f}s")
            info_by_type["PAUSE_COUNT"].append((cid, notes[-1]))
        status = "IRREGULAR" if iss else "CLEAN"
        sim_status, sim_txt = simulate_rules(r, {k: v for k, v in e["counts"].items() if k != END_CODE})
        r["sim"] = (sim_status, sim_txt)
        for k, v in iss.items():
            by_type[k].append((cid, v))
        c2e, e2c = r["cue_to_end"], r["end_to_cue"]
        f = lambda a, fn: f"{fn(a):.3f}" if len(a) else ""
        out_rows.append({
            "canonical_id": cid, "session": row["session"], "subject": row["subject"], "task": row["task"],
            "condition": row["condition"], "status": status, "reasons": ";".join(sorted(iss)),
            "n_markers": len(codes), "code_counts": " ".join(f"{k}:{v}" for k, v in cnt.items()),
            "expected_code_counts": " ".join(f"{k}:{v}" for k, v in e["counts"].items()),
            "n_trials_paired": len(r["trials"]), "n_orphan_cue": len(r["orphan_cue"]),
            "n_orphan_end": len(r["orphan_end"]), "cue_to_end_median_s": f(c2e, np.median),
            "cue_to_end_min_s": f(c2e, np.min), "cue_to_end_max_s": f(c2e, np.max),
            "end_to_cue_median_s": f(e2c, np.median), "end_to_cue_min_s": f(e2c, np.min),
            "n_pauses": len(pauses), "max_pause_s": f"{pauses.max():.1f}" if len(pauses) else "",
            "misc_sequence": r["misc_seq"],
            "first_marker_s": f"{t_s(r['pos'][0]):.3f}" if len(codes) else "",
            "last_marker_s": f"{t_s(r['pos'][-1]):.3f}" if len(codes) else "",
            "duration_s": r["T"] / FS, "class_counts_from_y_info": r["y_counts"],
            "details": " || ".join(f"{k}: {' | '.join(v)}" for k, v in sorted(iss.items())),
            "notes": " || ".join(notes),
            "proposed_rules_dry_run": f"{sim_status}: {sim_txt}",
        })
        r["expected_cues"] = {k: v for k, v in e["counts"].items() if k != END_CODE}
        r["c2e_median"] = e["cue_to_end_median"]

    def atomic_csv(path, fields, rows):
        tmp = TMP / (path.name + ".partial")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)

    atomic_csv(OUT_CSV, FIELDS, out_rows)
    atomic_csv(OUT_SEQ, ["canonical_id", "n_markers", "codes", "pos_250", "misc_codes", "misc_pos_250"],
               [{"canonical_id": c, "n_markers": len(recs[c]["codes"]),
                 "codes": " ".join(map(str, recs[c]["codes"].tolist())),
                 "pos_250": " ".join(map(str, recs[c]["p250"].tolist())),
                 "misc_codes": " ".join(map(str, recs[c]["misc_codes"].tolist())),
                 "misc_pos_250": " ".join(str(int(np.floor((p - 1) / 10 + 0.5))) for p in recs[c]["misc_pos"])}
                for c in sorted(recs)])

    # ---- summary
    REPAIR = {
        "SEQUENCE_ORPHAN_END": "R1 (markers + timing): define a trial strictly as a cue immediately followed by code 8 and "
                               "ignore stand-alone code-8 markers. They sit at the 10 s trial-slot spacing after the previous "
                               "code 8, consistent with rest-only slots, but their meaning cannot be confirmed from markers "
                               "alone, so they are not proposed as rest trials.",
        "CODE_COUNT_END8": "Resolved by R1 (stand-alone code-8 markers are not trials) and R2 (markers of other segments "
                           "are dropped); no change to cue trials.",
        "SHARED_SIGNAL": "No marker repair. R2 selects each file's own segment; any processing beyond cue-anchored epochs "
                         "(normalisation, ICA, whole-recording statistics) must use only that segment, and the shared "
                         "signal must not be counted twice as independent data.",
        "SEGMENTS": "R2 (markers + timing): keep only the single Start..End segment whose cue-code counts equal the "
                    "expected counts for the file's task; drop markers of the other segments (the other run's markers, "
                    "aborted short segments, false starts before a repeated Start). Unresolved if no single segment matches.",
        "CODE_COUNT_CUES": "Resolved where the extra/missing cues lie outside the R2 segment; otherwise not repairable "
                           "from markers alone (missing trials cannot be recreated, extra trials cannot be attributed).",
        "SEQUENCE_ORPHAN_CUE": "Resolved by R2 where the unpaired cue lies outside the selected segment (false start); "
                               "otherwise not repairable from markers alone: drop the cue.",
        "TIMING_CUE_TO_END": "R3 (markers + timing): anchor each trial on its cue with a fixed 4 s window (the protocol's "
                             "task period) and ignore the code-8 position. Valid only where cue->8 >= 4 s, so the window "
                             "stays inside the task period. All deviations here are LONGER intervals, with the following "
                             "rest also longer and the cues off the regular cue-to-cue grid, i.e. the presentation lagged. "
                             "Trials with cue->8 < 4 s: not repairable from markers alone (exclude).",
        "TIMING_END_TO_CUE_SHORT": "Resolved by R2 where they lie outside the selected segment; otherwise not repairable "
                                   "from markers alone (exclude the trial whose rest is cut short).",
        "UNEXPECTED_CODE": "Not repairable from markers alone; exclude those markers and the trials they belong to.",
        "MISC_UNEXPECTED_CODE": "Not repairable from markers alone; ignore those misc markers.",
        "DUPLICATE": "Same code at the same position: drop the duplicate (repairable). Different codes at the same "
                     "position: not repairable from markers alone.",
        "NONMONOTONIC": "Not repairable from markers alone (cannot tell which position is wrong); exclude affected trials.",
        "OUT_OF_RANGE": "Drop markers outside the signal and any trial they belong to (repairable by exclusion).",
        "MARKERS_OUTSIDE_SEGMENTS": "Drop trials outside every Start..End segment (repairable by exclusion).",
    }
    n_irr = sum(r["status"] == "IRREGULAR" for r in out_rows)
    lines = [
        "# Marker audit (cache only)", "",
        f"- Run: {dt.datetime.now().isoformat(timespec='seconds')}; recordings audited: {len(out_rows)} "
        f"(index OK rows); CLEAN {len(out_rows) - n_irr}, IRREGULAR {n_irr}",
        "- Evidence used: mrk/mrk.misc codes and positions only (no EEG amplitude, no class labels from mrk.y).",
        f"- Fixed rules: timing tolerance +/-{TIMING_TOL_S}s around the group median; pause = 8->cue interval > "
        f"{GAP_FACTOR:g} x group median (informational only); a trial = a cue immediately followed by code {END_CODE}; "
        f"segments = Start..End spans in mrk.misc; shared signal = identical signal.npy sha256 in the cache index.",
        "- Rule changes after the first full run (2026-12-14), made after reviewing the results: PAUSE_COUNT is now "
        "informational (it had marked 6 reaching recordings with complete, normally timed trials as IRREGULAR); "
        "CODE_COUNT was split into cue and code-8 counts; SEGMENTS (replacing MISC_START_END) and SHARED_SIGNAL were added.",
        "", "## Inferred expected structure (majority pattern per task x condition)", "",
        "| task | condition | recordings | modal code counts (n matching) | cue codes | alternating cue/8 (n) | "
        "cue->8 median s | 8->cue median s | pauses per recording (count: n recordings) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (t, c), e in sorted(expect.items()):
        lines.append(f"| {t} | {c} | {e['n']} | {' '.join(f'{k}:{v}' for k, v in e['counts'].items())} ({e['counts_n']}) | "
                     f"{e['cue_codes']} | {e['alternating_n']} | {e['cue_to_end_median']:.3f} | "
                     f"{e['end_to_cue_median']:.3f} | {e['pause_counts']} |")
    lines += ["", f"Code {END_CODE} follows each cue (it carries the 'Rest' label in mrk.y); Start={START_CODE}/End={STOP_CODE} "
              "are in mrk.misc. Dataset description (Jeong et al. 2020): 50 trials per class per session; the modal "
              "counts above are compared with that.", "",
              "## Irregularities by type", ""]
    for k in sorted(by_type, key=lambda k: -len(by_type[k])):
        items = by_type[k]
        lines += [f"### {k}: {len(items)} recordings", "",
                  "Recordings: " + ", ".join(c for c, _ in items), "", "Examples:"]
        lines += [f"- {c}: {v[0]}" for c, v in items[:4]]
        if k == "SEQUENCE_ORPHAN_END":
            g = np.concatenate([np.array(recs[c]["orphan_end_gap_prev8"]) for c, _ in items] or [np.array([])])
            if g.size:
                lines += ["", f"Across these recordings: {sum(len(recs[c]['orphan_end']) for c, _ in items)} stand-alone "
                          f"code-{END_CODE} markers; time since the previous code-{END_CODE} marker: percentiles 0/5/50/95/100 = "
                          f"{np.percentile(g, [0, 5, 50, 95, 100]).round(3).tolist()} s (one trial slot = cue->8 + 8->cue "
                          f"~ 10.06 s for multigrasp/twist)."]
        lines += ["", f"Proposed repair (not applied): {REPAIR.get(k, 'not repairable from markers alone')}", ""]
    if info_by_type:
        lines += ["## Informational (does not make a recording IRREGULAR)", ""]
        for k, items in info_by_type.items():
            lines += [f"### {k}: {len(items)} recordings", "",
                      "Pause count differs from the group mode. Pauses between runs do not affect trial validity. "
                      "In recordings that are otherwise CLEAN this is a mid-session break shorter than the pause "
                      "threshold. In IRREGULAR recordings it follows from stand-alone code-8 markers or extra segments.",
                      "", "Examples:"] + [f"- {c}: {v}" for c, v in items[:4]] + [""]
    sim = Counter(recs[r["canonical_id"]]["sim"][0] for r in out_rows if r["status"] == "IRREGULAR")
    lines += ["## Dry run of the proposed rules R1-R3 (NOT applied)", "",
              f"For the {n_irr} IRREGULAR recordings: {dict(sim)}. Per-recording result: column "
              "`proposed_rules_dry_run` in marker_audit.csv.", ""]
    lines += [f"- {r['canonical_id']}: {r['proposed_rules_dry_run']}" for r in out_rows
              if r["status"] == "IRREGULAR" and not r["proposed_rules_dry_run"].startswith("RESOLVED_COMPLETE")]
    clean_bad = [r["canonical_id"] for r in out_rows if r["status"] == "CLEAN"
                 and not r["proposed_rules_dry_run"].startswith("RESOLVED_COMPLETE")]
    lines += ["", f"Sanity check: CLEAN recordings whose dry run is not complete: {clean_bad or 'none'}", ""]
    rm = [r for r in out_rows if r["condition"] == "realMove"]
    rm_irr = [r for r in rm if r["status"] == "IRREGULAR"]
    old12 = {f"sub{s:02d}_ses1_{t}_realMove" for s in (10, 12, 14, 16, 17, 18) for t in ("multigrasp", "twist")}
    seq_types = {"SEQUENCE_ORPHAN_END", "SEQUENCE_ORPHAN_CUE", "CODE_COUNT_CUES", "CODE_COUNT_END8", "UNEXPECTED_CODE",
                 "SEGMENTS"}
    found12 = sorted(c for c in old12 if c in recs and seq_types & set(recs[c]["issues"]))
    timing = sorted(r["canonical_id"] for r in rm if {"TIMING_CUE_TO_END", "TIMING_END_TO_CUE_SHORT"} & set(r["reasons"].split(";")))
    lines += [
        "## Comparison with the earlier import (realMove only)", "",
        "Earlier import: 19 of 225 realMove recordings failed (12 session-1 sequence problems for subjects 10, 12, 14, "
        "16, 17, 18 in multigrasp/twist; 6 timing; 1 odd count).", "",
        f"- This audit: {len(rm_irr)} of {len(rm)} audited realMove recordings IRREGULAR.",
        f"- The 12 session-1 recordings (subjects 10/12/14/16/17/18 x multigrasp/twist) audited: "
        f"{sum(c in recs for c in old12)}; with a sequence/count/misc irregularity here: {len(found12)} {found12}",
        f"- Not flagged here among those 12: {sorted(c for c in old12 if c in recs and c not in found12)}",
        f"- realMove recordings with timing irregularities here: {len(timing)} {timing}",
        f"- MI recordings IRREGULAR (not covered by the earlier import): "
        f"{sum(r['status'] == 'IRREGULAR' for r in out_rows if r['condition'] == 'MI')} of "
        f"{sum(r['condition'] == 'MI' for r in out_rows)}",
    ]
    tmp = TMP / "summary.partial"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_MD)
    print(f"audited {len(out_rows)}: CLEAN {len(out_rows) - n_irr}, IRREGULAR {n_irr}")
    for k in sorted(by_type, key=lambda k: -len(by_type[k])):
        print(f"  {k}: {len(by_type[k])}")
    for k, v in info_by_type.items():
        print(f"  (info) {k}: {len(v)}")
    print(f"  dry run of proposed rules on IRREGULAR: {dict(sim)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
