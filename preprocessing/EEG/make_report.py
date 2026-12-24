"""Assemble <paths.reports>/pilot_report.md from the JSON results of step 0, the run, the verify run, tests, figures.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\make_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_io  # noqa: E402


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    cfg = eeg_io.load_config()
    rep = eeg_io.rpath(cfg, "reports")
    s0, res, run, ver = (load(rep / f) for f in ("step0_checks.json", "pilot_results.json", "pilot_run_log.json",
                                                  "verify_run.json"))
    tests = load(rep / "tests.json")
    figs = load(rep / "figures.json") if (rep / "figures.json").exists() else {}
    gb = 1e9
    L = ["# EEG preprocessing v1: stage 1 pilot report", "",
         f"Subjects {cfg['run']['subjects']}, sessions {cfg['run']['sessions']}, 36 recordings. Config hash "
         f"`{run['config_hash'][:16]}`. Step 0: `step0_checks.md`. Tests: `tests.md`.", ""]
    # bad channels
    L += ["## Bad channels (sessions 1-2, fixed per subject)", "",
          "| subject | bad (repaired) | n | > 6? | fail in one session only | channels failing in >= 1 recording "
          "(n of 12; rules) |", "|---|---|---|---|---|---|"]
    for sub, s in res.items():
        b = s["bad_channels"]
        fails = "; ".join(f"{c} {n} ({', '.join(f'{r} {k}' for r, k in b['rule_counts'][c].items() if k)})"
                          for c, n in sorted(b["failing_recordings_per_channel"].items(), key=lambda x: -x[1]))
        L.append(f"| {sub} | {', '.join(b['bad']) or 'none'} | {b['n_bad']} | {b['more_than_limit']} | "
                 f"{', '.join(b['fail_one_session_only']) or 'none'} | {fails or 'none'} |")
    L += ["", "Per-recording ranges (all 60 channels): smallest median window SD, neighbour-amplitude ratio range, "
          "lowest max-|r| with a neighbour, largest spike-window fraction:", ""]
    for sub, s in res.items():
        pr = s["bad_channels"]["per_recording"]
        L.append(f"- {sub}: min SD {min(v['min_median_sd_uv'] for v in pr.values()):.2f} uV; ratio "
                 f"{min(v['ratio_range'][0] for v in pr.values()):.2f}-{max(v['ratio_range'][1] for v in pr.values()):.2f};"
                 f" min max-|r| {min(v['min_max_neighbour_r'] for v in pr.values()):.2f}; max spike fraction "
                 f"{max(v['max_spike_fraction'] for v in pr.values()):.4f}")
    # spikes
    L += ["", "## Spike marking (usable windows of sessions 1-2)", "",
          "Large V deflection = V window peak-to-peak above the subject's 90th percentile (so 10 % of all windows).", "",
          "| subject | k | flagged cells % (good ch.) | windows with a flag % | flagged windows | of which large V | "
          "large V % | frontal share of flagged cells % |", "|---|---|---|---|---|---|---|---|"]
    for sub, s in res.items():
        for k, v in s["spikes"]["by_k"].items():
            L.append(f"| {sub} | {float(k):g} | {v['flagged_cells_pct_good_channels']:.3f} | "
                     f"{v['flagged_windows_pct']:.2f} | {v['flagged_windows']} | {v['flagged_windows_large_veog']} | "
                     f"{v['flagged_windows_large_veog_pct']:.1f} | {v['frontal_share_of_flagged_cells_pct']:.1f} |")
    L += ["", "| subject | V p90 threshold (uV) | trials | spike in prep | spike in action | either | "
          "prep inside settling | eye-clean unavailable |", "|---|---|---|---|---|---|---|---|"]
    for sub, s in res.items():
        t = s["trials"]
        L.append(f"| {sub} | {s['spikes']['large_veog_ptp_threshold_uv']:.0f} | {t['n']} | {t['spike_prep']} | "
                 f"{t['spike_action']} | {t['spike_either']} | {t['hp_settling_overlap']} | "
                 f"{t['eye_clean_unavailable']} |")
    # eye removal
    L += ["", "## Eye removal: learn on one session, test on the other", "",
          "Correlation with V and H at the frontal channels (mean |r| over "
          f"{', '.join(cfg['eye']['frontal_channels'])}), and % variance removed at C3/Cz/C4 (negative = the "
          "subtraction adds variance). Folds learn_sesX_test_sesX are the within-session (in-sample) reference; "
          "the cross-session folds are the check.", "",
          "| subject | fold | mean abs r_V before -> after | mean abs r_H before -> after | var. removed broadband "
          "C3/Cz/C4 | below 3 Hz C3/Cz/C4 | 8-30 Hz C3/Cz/C4 |", "|---|---|---|---|---|---|---|"]
    for sub, s in res.items():
        for fold, v in s["eye"]["cross_session"].items():
            fr = v["frontal"]
            rvb = np.mean([abs(x["r_V_before"]) for x in fr.values()])
            rva = np.mean([abs(x["r_V_after"]) for x in fr.values()])
            rhb = np.mean([abs(x["r_H_before"]) for x in fr.values()])
            rha = np.mean([abs(x["r_H_after"]) for x in fr.values()])
            vr = v["variance_removed_pct"]
            fmt = lambda d: "/".join(f"{d[c]:.1f}" for c in cfg["eye"]["variance_channels"])  # noqa: E731
            L.append(f"| {sub} | {fold} | {rvb:.2f} -> {rva:.2f} | {rhb:.2f} -> {rha:.2f} | {fmt(vr['broadband'])} | "
                     f"{fmt(vr['below_3hz'])} | {fmt(vr['8_30hz'])} |")
    L += ["", "Per frontal channel (r before -> after):", ""]
    for sub, s in res.items():
        for fold, v in s["eye"]["cross_session"].items():
            L.append(f"- {sub} {fold}: " + "; ".join(
                f"{c} V {x['r_V_before']:+.2f}->{x['r_V_after']:+.2f}, H {x['r_H_before']:+.2f}->{x['r_H_after']:+.2f}"
                for c, x in v["frontal"].items()))
    L += ["", "Eye-fit samples per session: " + "; ".join(
        f"{sub} {s['eye']['fit_samples_per_session']}" for sub, s in res.items()), ""]
    if figs.get("blink"):
        L += ["Average blink at the V peak (pooled weights): " + "; ".join(
            f"{sub}: {v['n_blinks']} blinks, V {v['V_peak_uv']:.0f} uV, Fp1 {v['Fp1_at_peak_before_uv']:.1f} -> "
            f"{v['Fp1_at_peak_after_uv']:.1f} uV, Fp2 {v['Fp2_at_peak_before_uv']:.1f} -> {v['Fp2_at_peak_after_uv']:.1f} uV"
            for sub, v in figs["blink"].items()), ""]
    # tests
    nr = sum(v["group"] == "required" for v in tests.values())
    pr = sum(v["group"] == "required" and v["passed"] for v in tests.values())
    na = sum(v["group"] == "additional" for v in tests.values())
    pa = sum(v["group"] == "additional" and v["passed"] for v in tests.values())
    L += ["## Tests", "", f"Required {pr}/{nr}, additional {pa}/{na} (details in `tests.md`).", ""]
    for n, v in tests.items():
        L.append(f"- {'PASS' if v['passed'] else 'FAIL'} {n}")
    # run time and size
    n_s = sum(int(pd.read_csv(eeg_io.rpath(cfg, "eeg_cache") / "index.csv").set_index("canonical_id")
                  .loc[r, "n_samples_cache"]) for s in res.values() for r in s["settings_recordings"])
    tot = s0["d"]["total_samples_250"]
    L += ["", "## Run time and size", "",
          f"Pilot: {run['n_recordings']} recordings, {n_s:,} samples at 250 Hz; first run {run['elapsed_s'] / 60:.1f} "
          f"min ({run['per_subject_s']} s per subject), verify run {ver['elapsed_s'] / 60:.1f} min; output "
          f"{run['output_bytes'] / gb:.2f} GB in {run['output_files']} files.",
          f"Estimate for all 450 recordings ({tot:,} samples, linear in samples): run "
          f"{run['elapsed_s'] * tot / n_s / 3600:.1f} h, output {run['output_bytes'] * tot / n_s / gb:.1f} GB "
          f"(step 0d: {s0['d']['total_bytes'] / gb:.1f} GB; free on D: {s0['d']['free_bytes']['D:/'] / gb:.0f} GB).", ""]
    if figs:
        L += ["## Figures", "", "- `fig_example_20s.png`: " + json.dumps(figs.get("example")),
              "- `fig_psd.png`, `fig_blink_average.png`", ""]
    (rep / "pilot_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {rep / 'pilot_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
