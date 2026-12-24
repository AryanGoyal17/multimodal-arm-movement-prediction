"""EEG preprocessing v1, stage 2 Part A (all subjects, sessions 1-3, steps 1-5). See stage2.py.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage2.py settings [--subjects 1 2 ...]
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage2.py summary      # settings report (sessions 1-2)
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage2.py process  [--subjects ...]
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage2.py seal          # session 3, sealed CSV
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_stage2.py finish        # manifest + run log

Every phase is resumable and may run in several processes on disjoint --subjects lists. Each invocation writes
<paths.reports>/runs/<phase>_<time>.json (elapsed time, log, data files opened per session).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_io  # noqa: E402  (sets sys.path for to_250hz and tools/load_data)
import pipeline  # noqa: E402
import stage2  # noqa: E402


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(pipeline.jsonable(obj), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def settings_summary(s2: stage2.Stage2, log) -> dict:
    """Bad channels and spike percentages per subject (sessions 1-2) -> settings_summary.json / .md."""
    rows, missing = {}, []
    for subject in s2.run["subjects"]:
        have = stage2.load_subject_settings(s2, subject)
        if have is None:
            missing.append(subject)
            continue
        js = have[1]
        bk = js["spikes"]["by_k"]
        rows[f"sub{subject:02d}"] = {
            "bad": js["bad_channels"]["bad"], "n_bad": js["bad_channels"]["n_bad"], "skipped": js["skipped"],
            "fail_one_session_only": js["bad_channels"]["fail_one_session_only"],
            "failing_recordings_per_channel": js["bad_channels"]["failing_recordings_per_channel"],
            "spikes_by_k": bk, "n_pooled_windows": js["spikes"]["n_pooled_windows"],
            "settings_files_opened_by_session": js["audit"]["sessions_of_opened_files"]}
    out = {"config_hash": s2.ctx.config_hash, "subjects": rows, "missing": missing,
           "skipped": [k for k, v in rows.items() if v["skipped"]],
           "max_bad_channels": s2.run["max_bad_channels"], "k": s2.cfg["spikes"]["k"]}
    write_json(s2.reports / "settings_summary.json", out)
    L = ["# Stage 2 settings (sessions 1-2 only)", "",
         f"Config hash `{s2.ctx.config_hash[:16]}`. Spike limit k = 6 (median + 6 x 1.4826 x MAD of log10 "
         f"peak-to-peak, 1 s windows). Percentages over the usable windows of the 12 settings recordings. "
         f"A subject with more than {s2.run['max_bad_channels']} bad channels is skipped.", "",
         "| subject | bad channels (repaired) | n | skipped | fail in one session only | flagged cells % (good ch.) "
         "k=6 | windows with a flag % k=6 | k=5 / k=8 cells % |", "|---|---|---|---|---|---|---|---|"]
    for k, v in rows.items():
        b = v["spikes_by_k"]
        L.append(f"| {k} | {', '.join(v['bad']) or 'none'} | {v['n_bad']} | {'YES' if v['skipped'] else 'no'} | "
                 f"{', '.join(v['fail_one_session_only']) or 'none'} | "
                 f"{b['6.0']['flagged_cells_pct_good_channels']:.3f} | {b['6.0']['flagged_windows_pct']:.2f} | "
                 f"{b['5.0']['flagged_cells_pct_good_channels']:.3f} / {b['8.0']['flagged_cells_pct_good_channels']:.3f} |")
    if missing:
        L += ["", f"Settings missing for: {missing}"]
    (s2.reports / "settings_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"settings summary: {len(rows)} subjects, missing {missing}, skipped {out['skipped']}")
    return out


def finish(s2: stage2.Stage2, log) -> int:
    files, problems, n_rec, n_rows, skipped = {}, [], 0, 0, []
    for subject in s2.run["subjects"]:
        have = stage2.load_subject_settings(s2, subject)
        if have is None:
            problems.append(f"sub{subject:02d}: settings missing or invalid")
            continue
        st, js = have
        if js["skipped"]:
            skipped.append(subject)
            continue
        sub = f"sub{subject:02d}"
        files[f"{sub}/subject_settings.json"] = eeg_io.sha256_file(s2.sub_dir(subject) / "subject_settings.json")
        files.update({f"{sub}/{k}": v for k, v in js["files_sha256"].items()})
        for rid in s2.rids(subject):
            if not stage2.finished(s2, rid, js["settings_digest"]):
                problems.append(f"{rid}: not finished")
                continue
            d = s2.out / sub / rid
            info = json.loads((d / "info.json").read_text(encoding="utf-8"))
            files.update({f"{sub}/{rid}/{k}": v for k, v in info["files_sha256"].items()})
            files[f"{sub}/{rid}/info.json"] = eeg_io.sha256_file(d / "info.json")
            n_rec += 1
            n_rows += info["trials"]["n"]
    if problems:
        log(f"FINISH FAILED: {len(problems)} problems, first: {problems[:5]}")
        return 1
    manifest = {"config_hash": s2.ctx.config_hash, "code_sha256": s2.ctx.code_sha256, "n_recordings": n_rec,
                "skipped_subjects": skipped, "files": files}
    write_json(s2.out / "manifest.json", manifest)
    runs = sorted((s2.reports / "runs").glob("*.json"))
    phases: dict = {}
    for r in runs:
        j = json.loads(r.read_text(encoding="utf-8"))
        ph = phases.setdefault(j["phase"], {"invocations": 0, "elapsed_s_sum": 0.0, "first_start": j["start"],
                                            "last_end": j["end"]})
        ph["invocations"] += 1
        ph["elapsed_s_sum"] += j["elapsed_s"]
        ph["first_start"] = min(ph["first_start"], j["start"])
        ph["last_end"] = max(ph["last_end"], j["end"])
    for ph in phases.values():
        ph["wall_s"] = ph["last_end"] - ph["first_start"]
    size = stage2.dir_size(s2.out)
    runlog = {"config_hash": s2.ctx.config_hash, "n_recordings": n_rec, "trial_rows": n_rows,
              "manifest_files": len(files), "output_files_on_disk": sum(1 for f in s2.out.rglob("*") if f.is_file()),
              "output_bytes": size, "skipped_subjects": skipped, "phases": phases}
    write_json(s2.reports / "run_log.json", runlog)
    log(f"finish: {n_rec} recordings, {n_rows} trial rows, {len(files)} files in the manifest, "
        f"{size / 1e9:.2f} GB, skipped subjects {skipped}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["settings", "summary", "process", "seal", "finish"])
    ap.add_argument("--subjects", type=int, nargs="*", help="default: all subjects in the config")
    args = ap.parse_args()
    _, cfg_a, _ = stage2.load_configs()
    eeg_io.install_session_guard(cfg_a)
    s2 = stage2.Stage2(cfg_a)
    subjects = args.subjects or s2.run["subjects"]
    if not set(subjects) <= set(s2.run["subjects"]):
        raise SystemExit(f"unknown subjects {sorted(set(subjects) - set(s2.run['subjects']))}")
    t0 = time.time()
    lines: list = []

    def log(msg):
        lines.append(msg)
        print(msg, flush=True)

    log(f"phase {args.phase}; config {s2.ctx.config_hash[:12]}; subjects {subjects}")
    start_opened = len(eeg_io.OPENED_DATA_FILES)
    rc, extra = 0, {}
    if args.phase == "settings":
        for subject in subjects:
            stage2.settings_subject(s2, subject, log)
    elif args.phase == "summary":
        settings_summary(s2, log)
    elif args.phase == "process":
        for subject in subjects:
            extra[f"sub{subject:02d}"] = stage2.process_subject(s2, subject, log)
    elif args.phase == "seal":
        if set(subjects) != set(s2.run["subjects"]):
            raise SystemExit("seal writes one file for all subjects: run it without --subjects")
        rows = []
        for subject in subjects:
            have = stage2.load_subject_settings(s2, subject)
            if have is None:
                raise SystemExit(f"sub{subject:02d}: settings missing")
            if not have[1]["skipped"]:
                rows += stage2.seal_subject(s2, subject)
        res = stage2.write_sealed(s2, rows)
        extra["sealed_file"] = res
        log(f"sealed file written: {res['path']} ({res['bytes']} bytes, sha256 {res['sha256'][:16]}...)")
    elif args.phase == "finish":
        rc = finish(s2, log)
    opened = eeg_io.OPENED_DATA_FILES[start_opened:]
    t1 = time.time()
    tag = time.strftime("%Y%m%d_%H%M%S", time.localtime(t0))
    sub_tag = "all" if set(subjects) == set(s2.run["subjects"]) else f"s{min(subjects):02d}-{max(subjects):02d}"
    write_json(s2.reports / "runs" / f"{args.phase}_{sub_tag}_{tag}.json",
               {"phase": args.phase, "subjects": subjects, "start": t0, "end": t1, "elapsed_s": round(t1 - t0, 1),
                "config_hash": s2.ctx.config_hash, "data_files_opened": len(opened),
                "sessions_of_opened_files": stage2.sessions_of_paths(opened), "log": lines, **extra})
    log(f"phase {args.phase} done in {t1 - t0:.0f} s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
