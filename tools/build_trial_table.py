"""Build the trial table from the 250 Hz EEG cache (reads the cache only; never modifies per-recording files).

Rules (fixed 2026-12-14, before any model results):
  R1  trial = a cue code immediately followed by code 8 in mrk (position order as stored). Stand-alone code-8
      markers are not trials; each stand-alone-8 slot (previous code 8 -> stand-alone 8) is written to
      unlabeled_intervals.csv and must never be used as rest, baseline or normalisation data.
  R2  each recording keeps exactly one Start..End segment (mrk.misc). With several segments, the kept one
      is the single segment whose R1 trials have exactly the expected cue counts for the file's task (the
      file's own markers decide). If none or several match, nothing is guessed: the check fails.
      Recording-level processing (normalisation, ICA, bad channels) must use only the kept segment.
  R3  epochs are located from the cue (never from code 8). Every trial is kept; late_end = cue->8 > 4.2 s;
      cue_to_end_s is stored for a with/without sensitivity analysis.
  class_name comes from the file's own marker metadata (mrk.y column -> mrk.className, as tabulated in
  markers.npz). Empty if the file does not define it; nothing is guessed.

  E3 EMG decisions (user decisions 2026-12-14, after E3): read from the E3 outputs in reports/
  (emg_condition_check.csv, emg_condition_check_trials.csv, emg_onset_check.csv; tools/emg_e3_checks.py):
    - condition_check = confirmed_EMG on sub17 ses1 twist realMove/MI (only if the EMG verdicts still confirm it)
    - trials.csv column mi_emg_active_trial (MI trials only; the primary activation rule fixed before E3)
    - data/cache/recordings.csv: one row per recording with E3 metrics and emg_note
  EOG damage (user decision 2026-12-14, documented exception EOG-GIGADB-SERVED-2026-12-14): recordings.csv column
  damaged_channels, copied from the EOG cache index (data/cache/eog_2500hz/index.csv); the EMG cache has none.
  No class or condition label is changed and no trial or recording is dropped.

Outputs (installed only if every check passes; otherwise left in data/tmp/trial_table and exit 1):
  data/cache/eeg_250hz/trials.csv, segments.csv, unlabeled_intervals.csv (+ copies in inventory/)
  data/cache/recordings.csv (+ copy inventory/recordings.csv)
  reports/trial_table_summary.md (always written)

Usage: .venv\\Scripts\\python.exe -I -u tools\\build_trial_table.py
"""
import csv
import datetime as dt
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "eeg_250hz"
INDEX = CACHE / "index.csv"
INV = ROOT / "inventory"
TMP = ROOT / "data" / "tmp" / "trial_table"
SUMMARY = ROOT / "reports" / "trial_table_summary.md"

FS_ORIG, FS = 2500, 250
END_CODE, START_CODE, STOP_CODE = 8, 13, 14
# Expected cue codes per task: majority pattern of the marker audit (reports/marker_audit_summary.md:
# reaching 75/75, multigrasp 69/75, twist 68-69/75 per condition) and 50 trials per class (Jeong et al. 2020).
EXPECTED = {"reaching": [11, 21, 31, 41, 51, 61], "multigrasp": [11, 21, 61], "twist": [91, 101]}
PER_CLASS = 50
TOTAL_EXPECTED = 82500
LATE_END_S = 4.2
WIN_PRE_S, WIN_POST_S = 2.0, 8.0          # window [cue - 2 s, cue + 8 s) for window_clipped
# condition_check = "pending_EMG" (user decision 2026-12-14): the sub17 ses1 twist realMove/MI files hold the
# same EEG (identical signal.npy) and are known to be mixed up in the authors' conversion, so their
# file-to-marker assignment (which run is realMove, which is MI) is itself the thing to verify, with EMG.
# Update (user decision 2026-12-14, after E3): the EMG confirms the authors' assignment -> "confirmed_EMG".
# The builder re-checks the E3 verdicts on every run and fails if they no longer confirm it.
CONFIRMED_EMG = {"sub17_ses1_twist_realMove", "sub17_ses1_twist_MI"}
CONFIRMED_EMG_REASON = ("sub17 ses1 twist realMove and MI share one EEG recording (and one EMG recording) and were "
                        "known to be mixed up in the authors' conversion; E3 (reports/emg_condition_check.md) shows "
                        "movement-level EMG only in the segment the authors assign to realMove")
# ---- E3 inputs and decisions (user decisions 2026-12-14)
E3_REC = ROOT / "reports" / "emg_condition_check.csv"
E3_TRIALS = ROOT / "reports" / "emg_condition_check_trials.csv"
E3_ONSET = ROOT / "reports" / "emg_onset_check.csv"
RECORDINGS = ROOT / "data" / "cache" / "recordings.csv"
EMG_INDEX = ROOT / "data" / "cache" / "emg_2500hz" / "index.csv"
EOG_INDEX = ROOT / "data" / "cache" / "eog_2500hz" / "index.csv"
DAMAGED_RE = r"(emg|eog):[A-Za-z0-9_]+:\d+:\d+"
E3_ACT_RULE = "LR_max >= log10(2): action RMS (cue+0.5..+3.5 s) >= 2x rest RMS (code 8+0.5..+3.0 s) in at least one of EMG_1..EMG_6, 20-45 Hz zero-phase band"
E3_REC_RULE = 0.5            # frac_act >= 0.5 = movement (primary rule fixed before E3)
MI_EMG_ACTIVE_NAMED = {f"sub06_ses{s}_{t}_MI" for s in (1, 2, 3) for t in ("reaching", "multigrasp", "twist")}
ME_EMG_WEAK_NAMED = {"sub09_ses1_reaching_realMove", "sub15_ses1_multigrasp_realMove", "sub15_ses2_multigrasp_realMove"}
N_PAIRS_MI_GE_ME = {"primary": 8, "posthoc_pre": 4}   # counts the decision was made on; a change fails the build
LAG_MIN_S, LAG_P, LAG_MIN_N = 0.1, 0.05, 3            # cue_display_lag rule
EMG_NOTES = ["ok", "mi_emg_active", "condition_emg_ambiguous", "me_emg_weak", "cue_display_lag"]
REC_FIELDS = ["recording_id", "subject", "session", "task", "condition", "segment_id", "start_sample_250",
              "end_sample_250", "start_s", "end_s", "n_trials", "n_late_end", "shared_recording", "condition_check",
              "e3_n_valid", "e3_median_lr_max", "e3_frac_act", "e3_emg_verdict",
              "posthoc_pre_median_lr_max", "posthoc_pre_frac_act",
              "pair_diff_lr_max", "pair_me_gt_mi", "posthoc_pair_diff_pre", "posthoc_pair_me_gt_mi_pre",
              "late_onset_n_late", "late_onset_n_normal", "late_onset_diff_s", "late_onset_p", "emg_note",
              "damaged_channels"]
# Fixed class map keyed by (task, cue_code), never cue_code alone (multigrasp reuses 11/21/61 from reaching).
# Canonical names are the files' own mrk.className spellings; twist uses the 'Twist_' spelling found in the
# files so that names are unique across tasks. Every file spelling must normalise to the canonical name
# (normalise = lower case, leading '<task>_' removed); checked below.
CLASS_MAP = {
    ("reaching", 11): (0, "Forward"), ("reaching", 21): (1, "Backward"), ("reaching", 31): (2, "Left"),
    ("reaching", 41): (3, "Right"), ("reaching", 51): (4, "Up"), ("reaching", 61): (5, "Down"),
    ("multigrasp", 11): (6, "Cylindrical"), ("multigrasp", 21): (7, "Spherical"), ("multigrasp", 61): (8, "Lumbrical"),
    ("twist", 91): (9, "Twist_Left"), ("twist", 101): (10, "Twist_Right"),
}
CLASS_MAP_CSV = ROOT / "reports" / "class_map.csv"


def norm_name(task, name):
    n = name.strip().lower()
    return n[len(task) + 1:] if n.startswith(task.lower() + "_") else n

TRIAL_FIELDS = ["trial_id", "recording_id", "subject", "session", "task", "condition", "cue_code", "class_name",
                "class_id", "class_name_canonical", "trial_index_in_class", "cue_sample_orig", "cue_sample_250", "end_sample_250", "cue_to_end_s",
                "segment_id", "late_end", "shared_recording", "condition_check", "window_clipped",
                "mi_emg_active_trial"]
SEG_FIELDS = ["recording_id", "segment_id", "status", "kind", "start_sample_250", "end_sample_250", "start_s",
              "end_s", "n_trials", "cue_counts", "reason"]
UNL_FIELDS = ["interval_id", "recording_id", "segment_id", "start_sample_250", "end_sample_250", "duration_s",
              "start_is_segment_start", "previous_8_is_standalone", "note"]


def load_recording(row):
    d = CACHE / row["cache_dir"]
    with np.load(d / "markers.npz", allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    return m, int(info["row"]["n_samples_cache"])


def segments_from_misc(codes, pos, p250):
    """Start..End spans in position order. Start while open -> previous span 'unterminated' (ends at the new
    Start); End with nothing open -> 'end_without_start' (not a segment)."""
    out, stray, cur = [], [], None
    for c, p, q in sorted(zip(codes.tolist(), pos.tolist(), p250.tolist()), key=lambda x: x[1]):
        if c == START_CODE:
            if cur is not None:
                out.append({"start": cur[0], "start250": cur[1], "end": p, "end250": q, "kind": "unterminated"})
            cur = (p, q)
        elif c == STOP_CODE:
            if cur is None:
                stray.append({"end": p, "end250": q})
            else:
                out.append({"start": cur[0], "start250": cur[1], "end": p, "end250": q, "kind": "closed"})
                cur = None
        else:
            stray.append({"other_code": c, "end": p, "end250": q})
    if cur is not None:
        out.append({"start": cur[0], "start250": cur[1], "end": None, "end250": None, "kind": "unterminated_at_end"})
    return out, stray


def _f(x):
    return float(x) if x not in ("", None) else float("nan")


def _b(x):
    if x == "True":
        return True
    if x == "False":
        return False
    if x in ("", None):
        return None
    raise ValueError(f"not a boolean: {x!r}")


def _r(x, nd=6):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def damaged_channels(index, failures):
    """recordings.csv damaged_channels from the EMG and EOG cache indexes -> ({cid: str}, summary lines)."""
    import re
    out = {cid: [] for cid in index}
    lines = ["", "## Damaged channels (EMG/EOG caches)", ""]
    for mod, path in (("emg", EMG_INDEX), ("eog", EOG_INDEX)):
        if not path.is_file():
            failures.append(f"damaged_channels: {mod} cache index missing: {path}")
            continue
        with open(path, newline="", encoding="utf-8") as fh:
            rows = {r["canonical_id"]: r for r in csv.DictReader(fh)}
        if set(rows) != set(index) or any(r["status"] != "OK" for r in rows.values()):
            failures.append(f"damaged_channels: {mod} index does not hold the 450 cache ids all with status OK")
            continue
        has = "damaged_channels" in next(iter(rows.values()))
        vsum = ROOT / "reports" / f"verify_{mod}_cache_summary.md"
        vlines = vsum.read_text(encoding="utf-8").splitlines() if vsum.is_file() else []
        e2 = f"{mod.upper()} VERIFY PASSED 450/450" in vlines
        if not e2:
            failures.append(f"damaged_channels: {vsum.relative_to(ROOT)} does not contain '{mod.upper()} VERIFY PASSED 450/450'")
        n = 0
        for cid, r in rows.items():
            v = r.get("damaged_channels", "") if has else ""
            for e in filter(None, v.split(";")):
                if not re.fullmatch(DAMAGED_RE, e) or not e.startswith(mod + ":"):
                    failures.append(f"damaged_channels: {cid}: malformed entry {e!r} in the {mod} index")
                    continue
                out[cid].append(e)
                n += 1
        lines.append(f"- {mod}: {path.relative_to(ROOT)}; E2 ({vsum.relative_to(ROOT)}): "
                     f"{'VERIFY PASSED 450/450' if e2 else 'NOT PASSED'}; " + (f"{n} damaged channel(s)" if has else
                     "the index predates the damaged_channels field, which the converter only fills under a documented "
                     "exception; none exists for this modality, so no channel is damaged"))
        if not has and mod in ("eog",):
            failures.append(f"damaged_channels: the {mod} index has no damaged_channels column")
    res = {cid: ";".join(v) for cid, v in out.items()}
    lines += ["- damaged_channels (recordings.csv): entries '<modality>:<channel label>:<valid_start>:<valid_stop>' "
              "separated by ';'; samples [valid_start, valid_stop) of that channel (0-based, 2500 Hz) are the only valid "
              "ones; all other samples of the channel are missing (channel_valid.npy False, stored value -32768). "
              "Empty = all channels complete. Documented exception EOG-GIGADB-SERVED-2026-12-14 "
              "(reports/eog_damage_assessment.md); nothing is filled, interpolated or reconstructed. No trial or "
              "recording is dropped because of it; the EEG is unaffected.",
              "- recordings with damaged channels: " + (", ".join(f"{c} ({v})" for c, v in sorted(res.items()) if v) or "none")]
    return res, lines


def apply_e3(trials, segrows, index, failures):
    """E3 decisions: sub17 confirmation check, mi_emg_active_trial, recordings.csv rows + summary lines."""
    from scipy import stats
    missing = [str(p) for p in (E3_REC, E3_TRIALS, E3_ONSET) if not p.is_file()]
    if missing:
        failures.append(f"E3 inputs missing: {missing}")
        return [], ["- E3 inputs missing (see Failures)"]
    with open(E3_REC, newline="", encoding="utf-8") as fh:
        rec = {r["recording_id"]: r for r in csv.DictReader(fh)}
    if set(rec) != set(index):
        failures.append(f"E3 recording table has {len(rec)} ids, not the 450 cache ids")
        return [], ["- E3 recording table does not match the cache (see Failures)"]

    # sub17 confirmation
    for cid in sorted(CONFIRMED_EMG):
        r = rec[cid]
        want = "movement" if r["condition"] == "realMove" else "no movement"
        if r["emg_verdict"] != want:
            failures.append(f"{cid}: E3 verdict '{r['emg_verdict']}' does not confirm condition {r['condition']}")

    # mi_emg_active_trial
    keep_cols = ("trial_id", "condition", "late_end", "cue_sample_orig", "valid", "LR_max", "clear_activation")
    with open(E3_TRIALS, newline="", encoding="utf-8") as fh:
        e3t = {r["trial_id"]: {k: r[k] for k in keep_cols} for r in csv.DictReader(fh)}
    if set(e3t) != {t["trial_id"] for t in trials}:
        failures.append(f"E3 trial ids ({len(e3t)}) differ from the trial table ids ({len(trials)})")
    bad = 0
    for t in trials:
        e = e3t.get(t["trial_id"])
        if e is None:
            continue
        if (e["condition"] != t["condition"] or int(e["cue_sample_orig"]) != t["cue_sample_orig"]
                or _b(e["late_end"]) != t["late_end"]):
            bad += 1
            continue
        valid, act = _b(e["valid"]), _b(e["clear_activation"])
        if valid and (act is None or act != (_f(e["LR_max"]) >= np.log10(2.0))):
            bad += 1
            continue
        if t["condition"] == "MI":
            t["mi_emg_active_trial"] = act if valid else ""   # "" = rule not evaluable (rest window outside segment)
        else:
            t["mi_emg_active_trial"] = ""
    if bad:
        failures.append(f"{bad} trials whose E3 row disagrees with the trial table (condition/cue/late_end/activation)")
    mi_t = [t for t in trials if t["condition"] == "MI"]
    n_mi_true = sum(t["mi_emg_active_trial"] is True for t in mi_t)
    n_mi_false = sum(t["mi_emg_active_trial"] is False for t in mi_t)
    n_mi_na = sum(t["mi_emg_active_trial"] == "" for t in mi_t)

    # within-session pairs (subject, session, task): ME - MI
    pairs = defaultdict(dict)
    for cid, r in rec.items():
        pairs[(int(r["subject"]), int(r["session"]), r["task"])][r["condition"]] = r
    diff = {}
    for key, d in pairs.items():
        if set(d) != {"realMove", "MI"}:
            failures.append(f"pair {key}: conditions {sorted(d)}")
            continue
        me, mi = d["realMove"], d["MI"]
        diff[key] = (_f(me["median_LR_max"]) - _f(mi["median_LR_max"]),
                     _f(me["posthoc_median_LRpre_max"]) - _f(mi["posthoc_median_LRpre_max"]))
    n_ge = {"primary": sum(v[0] <= 0 for v in diff.values()), "posthoc_pre": sum(v[1] <= 0 for v in diff.values())}
    if n_ge != N_PAIRS_MI_GE_ME:
        failures.append(f"pairs with MI >= ME {n_ge} != {N_PAIRS_MI_GE_ME} (the counts the decision was made on)")
    amb = {k for k, v in diff.items() if v[0] <= 0 or v[1] <= 0}

    # cue_display_lag from the E3-B per-trial onsets
    on = defaultdict(lambda: ([], []))
    with open(E3_ONSET, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["onset_s"] != "":
                on[r["recording_id"]][0 if _b(r["late_end"]) else 1].append(float(r["onset_s"]))
    want_b = {t["recording_id"] for t in trials if t["condition"] == "realMove" and t["late_end"]}
    if set(on) != want_b:
        failures.append(f"E3-B recordings {sorted(on)} != realMove recordings with late_end {sorted(want_b)}")
    lag = {}
    for rid, (la, no) in on.items():
        d = float(np.median(la) - np.median(no)) if la and no else float("nan")
        p = float(stats.mannwhitneyu(la, no, alternative="two-sided").pvalue) if len(la) >= LAG_MIN_N and len(no) >= LAG_MIN_N else float("nan")
        lag[rid] = (len(la), len(no), d, p, len(la) >= LAG_MIN_N and len(no) >= LAG_MIN_N and d > LAG_MIN_S and p < LAG_P)

    for nm in MI_EMG_ACTIVE_NAMED | ME_EMG_WEAK_NAMED:
        if nm not in rec:
            failures.append(f"named recording {nm} not in the cache")
    kept = {r["recording_id"]: r for r in segrows if r["status"] == "KEPT"}
    tr_by = defaultdict(list)
    for t in trials:
        tr_by[t["recording_id"]].append(t)
    rows = []
    for cid in sorted(index):
        r, ts, sg = rec[cid], tr_by[cid], kept.get(cid, {})
        key = (int(r["subject"]), int(r["session"]), r["task"])
        frac, fpre = _f(r["frac_act"]), _f(r["posthoc_frac_act_pre"])
        if len(ts) != int(r["n_trials"]):
            failures.append(f"{cid}: {len(ts)} trials vs E3 n_trials {r['n_trials']}")
        notes = []
        if r["condition"] == "MI" and (cid in MI_EMG_ACTIVE_NAMED or frac >= E3_REC_RULE):
            notes.append("mi_emg_active")
        if key in amb:
            notes.append("condition_emg_ambiguous")
        if r["condition"] == "realMove" and (cid in ME_EMG_WEAK_NAMED or
                                             (r["task"] != "twist" and frac < E3_REC_RULE and fpre < E3_REC_RULE)):
            notes.append("me_emg_weak")
        lg = lag.get(cid)
        if lg and lg[4]:
            notes.append("cue_display_lag")
        dp, dq = diff.get(key, (float("nan"), float("nan")))
        rows.append({
            "recording_id": cid, "subject": int(r["subject"]), "session": int(r["session"]), "task": r["task"],
            "condition": r["condition"], "segment_id": sg.get("segment_id", ""),
            "start_sample_250": sg.get("start_sample_250", ""), "end_sample_250": sg.get("end_sample_250", ""),
            "start_s": sg.get("start_s", ""), "end_s": sg.get("end_s", ""), "n_trials": len(ts),
            "n_late_end": sum(t["late_end"] for t in ts), "shared_recording": ts[0]["shared_recording"] if ts else "",
            "condition_check": "confirmed_EMG" if cid in CONFIRMED_EMG else "",
            "e3_n_valid": int(r["n_valid"]), "e3_median_lr_max": _r(_f(r["median_LR_max"])), "e3_frac_act": _r(frac),
            "e3_emg_verdict": r["emg_verdict"],
            "posthoc_pre_median_lr_max": _r(_f(r["posthoc_median_LRpre_max"])), "posthoc_pre_frac_act": _r(fpre),
            "pair_diff_lr_max": _r(dp), "pair_me_gt_mi": bool(dp > 0),
            "posthoc_pair_diff_pre": _r(dq), "posthoc_pair_me_gt_mi_pre": bool(dq > 0),
            "late_onset_n_late": lg[0] if lg else "", "late_onset_n_normal": lg[1] if lg else "",
            "late_onset_diff_s": _r(lg[2], 4) if lg else "", "late_onset_p": _r(lg[3], 6) if lg else "",
            "emg_note": ";".join(notes) or "ok"})
    for row in rows:
        if any(n not in EMG_NOTES for n in row["emg_note"].split(";")):
            failures.append(f"{row['recording_id']}: emg_note value outside {EMG_NOTES}")

    # ---- summary lines
    ev = [rec[c] for c in sorted(CONFIRMED_EMG)]
    by_note = {n: [x["recording_id"] for x in rows if n in x["emg_note"].split(";")] for n in EMG_NOTES}
    L = ["", "## E3 EMG decisions (user decisions 2026-12-14; inputs: reports/emg_condition_check*.csv, emg_onset_check.csv)", "",
         f"- condition_check = 'confirmed_EMG' on all trials of {sorted(CONFIRMED_EMG)} (replaces pending_EMG). "
         f"Reason: {CONFIRMED_EMG_REASON}. Re-checked on every build; the build fails if the E3 verdicts no longer confirm it.",
         "  Evidence (E3-A; 20-45 Hz; primary = action vs code 8 + 0.5..3.0 s; pre-cue variant post-hoc):", "",
         "  | file (segment) | condition | median LR_max | frac_act | post-hoc pre-cue median LR | post-hoc pre-cue frac_act | E3 verdict |",
         "  |---|---|---|---|---|---|---|"]
    L += [f"  | {r['recording_id']} ({float(r['segment_start_s']):.1f}-{float(r['segment_end_s']):.1f} s) | {r['condition']} | "
          f"{_f(r['median_LR_max']):.3f} | {_f(r['frac_act']):.2f} | {_f(r['posthoc_median_LRpre_max']):.3f} | "
          f"{_f(r['posthoc_frac_act_pre']):.2f} | {r['emg_verdict']} |" for r in ev]
    L += ["",
          f"- mi_emg_active_trial (trials.csv): MI trials only. True/False = the primary E3 activation rule fixed before the run "
          f"({E3_ACT_RULE}). Empty for every realMove trial, and for MI trials where the rule cannot be evaluated "
          f"(rest window outside the kept segment, normally the last trial of the segment). "
          f"MI: True {n_mi_true}, False {n_mi_false}, empty {n_mi_na}.",
          f"- data/cache/recordings.csv (copy inventory/recordings.csv): one row per recording ({len(rows)}); kept segment "
          "bounds as in segments.csv; e3_* = primary E3-A values; posthoc_* = post-hoc pre-cue diagnostic (reference "
          "cue - 1.0..0 s, added after a test run, not part of the fixed method); pair_diff_lr_max / pair_me_gt_mi = "
          "realMove minus MI median LR_max of the same subject, session and task (same value on both rows of a pair); "
          "late_onset_* = E3-B onset comparison (realMove recordings with late_end trials only).",
          "- emg_note values (several separated by ';'):",
          "  - ok: none of the notes below.",
          "  - mi_emg_active: a subject-level flag on all 9 MI recordings of sub06 (user decision 2026-12-14; sub06 shows EMG "
          "activation during MI across tasks and sessions, frac_act 0.09-0.75; no recording-level threshold was chosen "
          f"after seeing the data), plus any MI recording with frac_act >= {E3_REC_RULE} (the primary rule fixed before E3; "
          "currently none outside sub06).",
          "  - condition_emg_ambiguous: both recordings of every subject/session/task pair whose MI median LR_max is >= the "
          "realMove one, by the primary comparison or by the post-hoc pre-cue diagnostic.",
          "  - me_emg_weak: realMove recording, not twist, with frac_act < 0.5 by the primary rule and by the post-hoc "
          "pre-cue diagnostic; includes by decision sub09_ses1_reaching_realMove and sub15 ses1/ses2 multigrasp_realMove. "
          "(Twist is excluded because twist gives little EMG in this band; a missing activation there is not evidence.)",
          f"  - cue_display_lag: realMove recording whose late_end trials start moving later after the cue: at least "
          f"{LAG_MIN_N} detected onsets in each group, median onset (late_end) - median onset (normal) > {LAG_MIN_S} s "
          f"and two-sided Mann-Whitney p < {LAG_P} (E3-B, dominant channel). Cue-anchored windows start early for "
          "those late_end trials.",
          "- emg_note counts: " + ", ".join(f"{n} {len(v)}" for n, v in by_note.items()) + "."]
    for n in EMG_NOTES[1:]:
        L.append(f"  - {n}: {', '.join(by_note[n]) or 'none'}")
    L += ["", "- Within-session pairs with MI >= ME (pair_diff = realMove - MI median LR_max; "
          f"primary {n_ge['primary']}, post-hoc pre-cue {n_ge['posthoc_pre']}):", "",
          "  | subject | session | task | diff primary | diff post-hoc pre-cue | MI >= ME by |", "  |---|---|---|---|---|---|"]
    for k in sorted(amb):
        dp, dq = diff[k]
        by = " and ".join(x for x, c in (("primary", dp <= 0), ("pre-cue", dq <= 0)) if c)
        L.append(f"  | sub{k[0]:02d} | {k[1]} | {k[2]} | {dp:+.3f} | {dq:+.3f} | {by} |")
    L += ["", "- E3-B onset comparison per recording (late_end vs normal, dominant channel):", "",
          "  | recording | detected late / normal | median late - normal (s) | Mann-Whitney p | cue_display_lag |",
          "  |---|---|---|---|---|"]
    L += [f"  | {k} | {v[0]} / {v[1]} | {v[2]:+.3f} | {v[3]:.3g} | {v[4]} |" for k, v in sorted(lag.items())]
    return rows, L


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    with open(INDEX, newline="", encoding="utf-8") as f:
        index = {r["canonical_id"]: r for r in csv.DictReader(f)}
    failures = []
    if len(index) != 450 or any(r["status"] != "OK" for r in index.values()):
        failures.append(f"index: {len(index)} rows, not all OK")
    by_sig = defaultdict(list)
    for c, r in index.items():
        by_sig[r["signal_sha256"]].append(c)
    shared = {c: sorted(o for o in cs if o != c) for cs in by_sig.values() if len(cs) > 1 for c in cs}

    trials, segrows, unl = [], [], []
    kept_seg = {}
    per_rec = {}
    names_seen = defaultdict(Counter)
    for cid in sorted(index):
        row = index[cid]
        task = row["task"]
        m, n_cache = load_recording(row)
        main_ = m["source"] == "mrk"
        codes = m["toe"][main_].astype(np.int64)
        pos = m["pos_orig"][main_]
        p250 = m["pos_250"][main_]
        cname = m["class_name"][main_]
        segs, stray = segments_from_misc(m["toe"][~main_].astype(np.int64), m["pos_orig"][~main_], m["pos_250"][~main_])
        for j, sg in enumerate(segs):
            sg["id"] = f"{cid}_seg{j}"
            sg["end_eff"] = sg["end"] if sg["end"] is not None else float("inf")
            sg["end250_eff"] = sg["end250"] if sg["end250"] is not None else n_cache - 1
        # R1: trials over the full marker list
        pairs = [(i, i + 1) for i in range(len(codes) - 1) if codes[i] != END_CODE and codes[i + 1] == END_CODE]

        def seg_of(p):
            hit = [sg for sg in segs if sg["start"] <= p <= sg["end_eff"]]
            return hit[0] if len(hit) == 1 else None

        exp = {c: PER_CLASS for c in EXPECTED[task]}
        for sg in segs:
            sg["trials"] = [(a, b) for a, b in pairs if seg_of(pos[a]) is sg]
            sg["cue_counts"] = dict(sorted(Counter(int(codes[a]) for a, _ in sg["trials"]).items()))
        # R2: kept segment
        if len(segs) == 1:
            keep, reason = segs[0], "only segment"
        else:
            match = [sg for sg in segs if sg["cue_counts"] == exp]
            keep = match[0] if len(match) == 1 else None
            reason = "single segment whose trial cue counts equal the expected counts for the task"
            if keep is None:
                failures.append(f"{cid}: {len(match)} of {len(segs)} segments match the expected cue counts; nothing kept")
        for sg in segs:
            st = "KEPT" if sg is keep else "EXCLUDED"
            why = reason if sg is keep else (
                "aborted segment (Start followed by another Start)" if sg["kind"] == "unterminated"
                else f"other run in this file (trial cue counts {sg['cue_counts']} != expected {exp})")
            segrows.append({"recording_id": cid, "segment_id": sg["id"], "status": st, "kind": sg["kind"],
                            "start_sample_250": sg["start250"], "end_sample_250": sg["end250"] if sg["end250"] is not None else "",
                            "start_s": round((sg["start"] - 1) / FS_ORIG, 3),
                            "end_s": round((sg["end"] - 1) / FS_ORIG, 3) if sg["end"] is not None else "",
                            "n_trials": len(sg["trials"]),
                            "cue_counts": " ".join(f"{k}:{v}" for k, v in sg["cue_counts"].items()), "reason": why})
        for s_ in stray:
            segrows.append({"recording_id": cid, "segment_id": "", "status": "EXCLUDED", "kind": "stray_misc_marker",
                            "start_sample_250": "", "end_sample_250": s_["end250"], "start_s": "",
                            "end_s": round((s_["end"] - 1) / FS_ORIG, 3), "n_trials": 0, "cue_counts": "",
                            "reason": "End marker without a Start" if "other_code" not in s_ else f"misc code {s_['other_code']}"})
        if not segs:
            failures.append(f"{cid}: no Start..End segment in mrk.misc")
        outside = [a for a, _ in pairs if seg_of(pos[a]) is None]
        if outside:
            failures.append(f"{cid}: {len(outside)} trials whose cue lies in no single segment")
        kept_seg[cid] = keep
        if keep is None:
            per_rec[cid] = {}
            continue
        # trials of the kept segment
        cls_idx = Counter()
        rec_trials = []
        for k, (a, b) in enumerate(keep["trials"]):
            code = int(codes[a])
            cls_idx[code] += 1
            nm = str(cname[a])
            names_seen[(task, code)][nm] += 1
            cmap = CLASS_MAP.get((task, code))
            if cmap is None:
                failures.append(f"{cid}: trial {k + 1} (task {task}, cue {code}) has no class_id")
                cmap = ("", "")
            elif norm_name(task, nm) != norm_name(task, cmap[1]):
                failures.append(f"{cid}: trial {k + 1} file class name '{nm}' does not normalise to '{cmap[1]}'")
            c250, e250 = int(p250[a]), int(p250[b])
            lo, hi = c250 - int(WIN_PRE_S * FS), c250 + int(WIN_POST_S * FS)      # [lo, hi)
            clipped = lo < 0 or hi > n_cache or lo < keep["start250"] or hi - 1 > keep["end250_eff"]
            if not (keep["start"] <= pos[b] <= keep["end_eff"]):
                failures.append(f"{cid}: trial {k + 1} code 8 at {pos[b]} lies outside the kept segment")
            rec_trials.append({
                "trial_id": f"{cid}_t{k + 1:03d}", "recording_id": cid, "subject": int(row["subject"]),
                "session": int(row["session"]), "task": task, "condition": row["condition"], "cue_code": code,
                "class_name": nm, "class_id": cmap[0], "class_name_canonical": cmap[1],
                "trial_index_in_class": cls_idx[code], "cue_sample_orig": int(pos[a]),
                "cue_sample_250": c250, "end_sample_250": e250,
                "cue_to_end_s": round((pos[b] - pos[a]) / FS_ORIG, 4),
                "segment_id": keep["id"], "late_end": bool((pos[b] - pos[a]) / FS_ORIG > LATE_END_S),
                "shared_recording": "|".join(shared.get(cid, [])),
                "condition_check": "confirmed_EMG" if cid in CONFIRMED_EMG else "",
                "window_clipped": bool(clipped), "mi_emg_active_trial": None})
        trials += rec_trials
        per_rec[cid] = dict(sorted(Counter(t["cue_code"] for t in rec_trials).items()))
        # stand-alone 8s inside the kept segment -> unlabeled intervals
        in_keep = [i for i in range(len(codes)) if keep["start"] <= pos[i] <= keep["end_eff"]]
        paired_ends = {b for _, b in keep["trials"]}
        n_u = 0
        for i in in_keep:
            if codes[i] != END_CODE or i in paired_ends:
                continue
            prev = [j for j in in_keep if j < i and codes[j] == END_CODE]
            n_u += 1
            if prev:
                j = prev[-1]
                unl.append({"interval_id": f"{cid}_u{n_u:03d}", "recording_id": cid, "segment_id": keep["id"],
                            "start_sample_250": int(p250[j]), "end_sample_250": int(p250[i]),
                            "duration_s": round((pos[i] - pos[j]) / FS_ORIG, 4), "start_is_segment_start": False,
                            "previous_8_is_standalone": j not in paired_ends, "note": ""})
            else:
                unl.append({"interval_id": f"{cid}_u{n_u:03d}", "recording_id": cid, "segment_id": keep["id"],
                            "start_sample_250": int(keep["start250"]), "end_sample_250": int(p250[i]),
                            "duration_s": round((pos[i] - keep["start"]) / FS_ORIG, 4), "start_is_segment_start": True,
                            "previous_8_is_standalone": "",
                            "note": "no previous code 8 in the kept segment; start = kept segment's Start marker"})

    # ---- checks
    bad_counts = {c: v for c, v in per_rec.items()
                  if v != {k: PER_CLASS for k in EXPECTED[index[c]["task"]]}}
    if bad_counts:
        failures.append(f"recordings without exactly {PER_CLASS} trials per class: {len(bad_counts)} "
                        f"e.g. {list(bad_counts.items())[:5]}")
    if len(trials) != TOTAL_EXPECTED:
        failures.append(f"total trials {len(trials)} != {TOTAL_EXPECTED}")
    pair_checks = []
    done = set()
    tr_by_rec = defaultdict(list)
    for t in trials:
        tr_by_rec[t["recording_id"]].append(t)
    for c, others in shared.items():
        for o in others:
            key = tuple(sorted((c, o)))
            if key in done:
                continue
            done.add(key)
            A, B = kept_seg.get(key[0]), kept_seg.get(key[1])
            if A is None or B is None:
                pair_checks.append((key, "no kept segment", False))
                continue
            seg_ov = not (A["end250_eff"] < B["start250"] or B["end250_eff"] < A["start250"])
            def span(rec):
                ts = tr_by_rec[rec]
                return (min(t["cue_sample_250"] for t in ts) - int(WIN_PRE_S * FS),
                        max(t["cue_sample_250"] for t in ts) + int(WIN_POST_S * FS) - 1)
            wa, wb = span(key[0]), span(key[1])
            win_ov = not (wa[1] < wb[0] or wb[1] < wa[0])
            ok = not seg_ov and not win_ov
            pair_checks.append((key, f"kept {A['start250']}-{A['end250_eff']} vs {B['start250']}-{B['end250_eff']} "
                                     f"(250 Hz samples); epoch-window spans {wa} vs {wb}", ok))
            if not ok:
                failures.append(f"shared pair {key}: kept segments or epoch windows overlap")
    # class map checks
    ids = sorted(v[0] for v in CLASS_MAP.values())
    canon = [v[1] for v in CLASS_MAP.values()]
    if ids != list(range(11)):
        failures.append(f"class_id values are not exactly 0..10: {ids}")
    if len(set(canon)) != len(canon):
        failures.append(f"canonical class names are not unique: {canon}")
    if {k for k in CLASS_MAP} != {(t, c) for t, cs in EXPECTED.items() for c in cs}:
        failures.append("class map keys differ from the expected (task, cue_code) set")
    no_id = [t["trial_id"] for t in trials if t["class_id"] == "" or
             sum(1 for key in CLASS_MAP if key == (t["task"], t["cue_code"])) != 1]
    if no_id:
        failures.append(f"{len(no_id)} trials do not map to exactly one class_id, e.g. {no_id[:5]}")
    per_class = Counter(t["class_id"] for t in trials)
    exp_per_class = {cid_: 150 * PER_CLASS for cid_ in range(11)}
    if dict(per_class) != exp_per_class:
        failures.append(f"trials per class_id {dict(sorted(per_class.items()))} != 7500 each")
    cm_rows = [{"class_id": v[0], "task": k[0], "cue_code": k[1], "class_name_canonical": v[1],
                "file_spellings": " | ".join(f"{n}:{c}" for n, c in sorted(names_seen[k].items())),
                "n_trials": per_class.get(v[0], 0)} for k, v in sorted(CLASS_MAP.items(), key=lambda kv: kv[1][0])]
    empty_names = sum(1 for t in trials if not t["class_name"])
    n_clip = sum(t["window_clipped"] for t in trials)
    n_late = sum(t["late_end"] for t in trials)
    n_shared = sum(bool(t["shared_recording"]) for t in trials)
    rec_rows, e3_lines = apply_e3(trials, segrows, index, failures)
    dmg_by, dmg_lines = damaged_channels(index, failures)
    for r in rec_rows:
        r["damaged_channels"] = dmg_by.get(r["recording_id"], "")
    e3_lines = e3_lines + dmg_lines
    n_conf = sum(t["condition_check"] == "confirmed_EMG" for t in trials)
    n_pend = sum(t["condition_check"] == "pending_EMG" for t in trials)
    if n_pend:
        failures.append(f"{n_pend} trials still pending_EMG")
    if any(t["mi_emg_active_trial"] is None for t in trials):
        failures.append("mi_emg_active_trial not set on some trials")

    # ---- write (tmp first; install only if all checks pass)
    def wcsv(path, fields, rows):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    outs = {"trials.csv": (TRIAL_FIELDS, trials), "segments.csv": (SEG_FIELDS, segrows),
            "unlabeled_intervals.csv": (UNL_FIELDS, unl)}
    for name, (fields, rows) in outs.items():
        wcsv(TMP / name, fields, rows)
    wcsv(TMP / "class_map.csv", ["class_id", "task", "cue_code", "class_name_canonical", "file_spellings", "n_trials"],
         cm_rows)
    wcsv(TMP / "recordings.csv", REC_FIELDS, rec_rows)
    installed = not failures
    if installed:
        for name in outs:
            shutil.copyfile(TMP / name, TMP / (name + ".inv"))
            os.replace(TMP / name, CACHE / name)
            os.replace(TMP / (name + ".inv"), INV / name)
        os.replace(TMP / "class_map.csv", CLASS_MAP_CSV)
        shutil.copyfile(TMP / "recordings.csv", TMP / "recordings.csv.inv")
        os.replace(TMP / "recordings.csv", RECORDINGS)
        os.replace(TMP / "recordings.csv.inv", INV / "recordings.csv")

    per_group = Counter((t["task"], t["condition"]) for t in trials)
    late_rec = Counter(t["recording_id"] for t in trials if t["late_end"])
    clip_rec = Counter(t["recording_id"] for t in trials if t["window_clipped"])
    excl = [r for r in segrows if r["status"] == "EXCLUDED"]
    lines = [
        "# Trial table", "",
        f"- Built {dt.datetime.now().isoformat(timespec='seconds')} from the cache only (markers.npz, info.json, index.csv).",
        f"- Status: **{'ALL CHECKS PASSED - installed' if installed else 'CHECKS FAILED - NOT installed (outputs in data/tmp/trial_table)'}**",
        "", "## Rules as applied",
        "- R1: trial = cue code immediately followed by code 8; stand-alone code-8 slots (previous code 8 -> "
        "stand-alone 8, inside the kept segment) are in unlabeled_intervals.csv. They are never rest, baseline or normalisation data.",
        "- R2: one kept Start..End segment per recording. With several, the kept one is the single segment whose trial cue "
        "counts equal the expected counts for the task (decided by each file's own markers, not by segment order). "
        "Recording-level processing must use only the kept segment.",
        f"- R3: epochs are located from the cue; all trials kept; late_end = cue->8 > {LATE_END_S} s; cue_to_end_s stored.",
        f"- condition_check = 'confirmed_EMG' on all trials of {sorted(CONFIRMED_EMG)} (was 'pending_EMG' until E3). "
        "(Segment assignment within the pair: the realMove file's own markers all lie in 9.3-2032.7 s, the MI "
        "file's in 2680.5-4719.3 s.) Evidence: section 'E3 EMG decisions' below.",
        "- class_name: from each file's own mrk.y/mrk.className, as written in that file. class_id (0-10) and "
        "class_name_canonical come from one fixed map keyed by (task, cue_code), never cue_code alone "
        "(reports/class_map.csv). Every file spelling must normalise (lower case, leading '<task>_' removed) to "
        "the canonical name; twist uses the files' 'Twist_' spelling so that names are unique across tasks.",
        "- unlabeled_intervals: a stand-alone 8 with no previous code 8 in the kept segment starts at the kept "
        "segment's Start marker (start_is_segment_start = true).",
        f"- window_clipped: [cue - {WIN_PRE_S:g} s, cue + {WIN_POST_S:g} s) leaves the kept segment or the recording. "
        "Trials are kept.",
        "- Sample conventions: cue_sample_orig = mrk.pos as stored (1-based MATLAB index at 2500 Hz); cue_sample_250 / "
        "end_sample_250 = 0-based cache index, floor((pos - 1)/10 + 0.5).",
        "", "## Counts",
        f"- Trials: {len(trials)} (expected {TOTAL_EXPECTED}); recordings with trials: {sum(bool(v) for v in per_rec.values())}",
    ] + [f"  - {t} {c}: {n}" for (t, c), n in sorted(per_group.items())] + [
        f"- late_end: {n_late} trials in {len(late_rec)} recordings: " + ", ".join(f"{k} {v}" for k, v in sorted(late_rec.items())),
        f"- window_clipped: {n_clip} trials in {len(clip_rec)} recordings",
        f"- shared_recording: {n_shared} trials (recordings: {sorted({t['recording_id'] for t in trials if t['shared_recording']})})",
        f"- condition_check=confirmed_EMG: {n_conf}; pending_EMG: {n_pend}",
        f"- empty class_name: {empty_names}",
        f"- unlabeled intervals: {len(unl)} in {len({u['recording_id'] for u in unl})} recordings "
        f"({sum(1 for u in unl if u['start_is_segment_start'] is True)} start at the kept segment's start)",
        f"- trials per class_id: {dict(sorted(per_class.items()))}",
        f"- excluded segments/markers: {len(excl)}",
    ] + [f"  - {r['recording_id']} {r['segment_id'] or '(misc)'} {r['kind']} {r['start_s']}-{r['end_s']} s, "
         f"{r['n_trials']} trials: {r['reason']}" for r in excl] + [
        "", "## Class names (from the files' metadata) per task and cue code",
    ] + [f"- {t} {c}: {dict(v)}" for (t, c), v in sorted(names_seen.items())] + e3_lines + [
        "", "## Checks",
        f"- every recording has exactly {PER_CLASS} trials per class of its task: "
        f"{'PASS' if not bad_counts else 'FAIL ' + str(list(bad_counts.items())[:10])}",
        f"- total trials = {TOTAL_EXPECTED}: {'PASS' if len(trials) == TOTAL_EXPECTED else 'FAIL (' + str(len(trials)) + ')'}",
    ] + [f"- shared pair {k[0]} / {k[1]}: {'PASS' if ok else 'FAIL'}: {txt}" for k, txt, ok in pair_checks] + [
        f"- every trial maps to exactly one class_id; 7500 trials per class_id: "
        f"{'PASS' if not no_id and dict(per_class) == exp_per_class else 'FAIL'}",
        f"- class map: ids 0..10 unique, canonical names unique, keys = expected (task, cue_code) set, all file "
        f"spellings normalise to the canonical name: "
        f"{'PASS' if not any('class' in x for x in failures) else 'FAIL'}",
        f"- window_clipped count (reported, not dropped): {n_clip}",
        f"- E3: sub17 verdicts confirm the assignment, E3 trial rows match the trial table (ids, condition, cue, late_end, "
        f"activation rule), pair counts MI >= ME = {N_PAIRS_MI_GE_ME}, recordings.csv has 450 rows with valid emg_note: "
        f"{'PASS' if not any(k in x for x in failures for k in ('E3', 'confirm', 'pair', 'emg_note', 'named', 'mi_emg')) else 'FAIL'}",
        f"- damaged_channels: EMG and EOG cache indexes hold the 450 ids, all OK, entries well-formed, E2 passed for both: "
        f"{'PASS' if not any('damaged_channels' in x for x in failures) else 'FAIL'}",
        "", "## Failures", *(f"- {x}" for x in failures or ["none"]),
    ]
    tmp = TMP / "summary.partial"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, SUMMARY)
    print(f"trials {len(trials)} | late_end {n_late} | window_clipped {n_clip} | shared {n_shared} | "
          f"confirmed_EMG {n_conf} | pending_EMG {n_pend} | unlabeled {len(unl)} | empty class names {empty_names} | "
          f"recordings.csv {len(rec_rows)} rows")
    for k, txt, ok in pair_checks:
        print(f"shared pair {k}: {'PASS' if ok else 'FAIL'}")
    if failures:
        print("CHECKS FAILED (outputs NOT installed):")
        for x in failures:
            print("  " + x)
        return 1
    print("ALL CHECKS PASSED; installed trials.csv, segments.csv, unlabeled_intervals.csv, recordings.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
