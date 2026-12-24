"""Run EEG preprocessing v1 for the subjects in config.yaml (stage 1: pilot, sessions 1-2).

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_pipeline.py            # first run: write outputs
    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\run_pipeline.py --verify   # second run: recompute every
                                                                                  # output, compare sha256 only
Outputs: <paths.output>/sub{NN}/<recording_id>/{eeg.npy, spike_mask.npy, spike_logptp.npy, trials.csv, info.json},
<paths.output>/sub{NN}/{subject_settings.json, repair_matrix.npy, spike_limits.npy, eye_weights.npy},
<paths.output>/manifest.json. Reports: <paths.reports>/pilot_results.json, pilot_run_log.json (verify_run.json).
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


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="recompute everything and compare hashes; write nothing")
    args = ap.parse_args()
    cfg = eeg_io.load_config()
    eeg_io.install_session_guard(cfg)
    t0 = time.time()
    lines = []

    def log(msg):
        lines.append(msg)
        print(msg, flush=True)

    ctx = pipeline.Context(cfg)
    out = eeg_io.rpath(cfg, "output")
    reports = eeg_io.rpath(cfg, "reports")
    reports.mkdir(parents=True, exist_ok=True)
    if args.verify:
        man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if man["config_hash"] != ctx.config_hash or man["code_sha256"] != ctx.code_sha256:
            raise SystemExit("config or code changed since the first run; the hash comparison would be meaningless")
        writer = pipeline.Writer(out, "verify", man["files"])
    else:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} is not empty; refusing to overwrite (delete it to rerun)")
        writer = pipeline.Writer(out, "write")
    log(f"config {ctx.config_hash[:12]}  settle {ctx.settle} samples ({ctx.settle / ctx.fs:.3f} s)  "
        f"mode {'verify' if args.verify else 'write'}")
    results, timing = {}, {}
    for subject in cfg["run"]["subjects"]:
        ts = time.time()
        log(f"sub{subject:02d}")
        a = pipeline.pass_a(ctx, subject, log)
        b = pipeline.pass_b(ctx, a, writer, log)
        s = pipeline.finalize_subject(ctx, a, b, writer)
        s["bad_channels"].pop("neighbours", None)
        results[f"sub{subject:02d}"] = s
        timing[f"sub{subject:02d}"] = round(time.time() - ts, 1)
        log(f"sub{subject:02d}: bad {s['bad_channels']['bad']}  ({timing[f'sub{subject:02d}']} s)")
    opened = sorted({str(Path(p)).replace("\\", "/") for p in eeg_io.OPENED_DATA_FILES})
    root = str(eeg_io.ROOT).replace("\\", "/") + "/"
    opened_rel = sorted({p[len(root):] if p.startswith(root) else p for p in opened})
    ses3 = [p for p in opened_rel if eeg_io.SES_IN_PATH_RE.search(p)
            and int(eeg_io.SES_IN_PATH_RE.search(p).group(1)) in cfg["run"]["forbidden_sessions"]]
    if ses3:
        raise SystemExit(f"forbidden-session files were opened: {ses3[:3]}")
    elapsed = round(time.time() - t0, 1)
    if args.verify:
        missing = sorted(set(man["files"]) - set(writer.files))
        extra = sorted(set(writer.files) - set(man["files"]))
        ok = not writer.mismatches and not missing and not extra
        rep = {"passed": ok, "n_files": len(writer.files), "n_mismatch": len(writer.mismatches),
               "mismatches": writer.mismatches, "missing": missing, "extra": extra,
               "config_hash": ctx.config_hash, "manifest_config_hash": man["config_hash"],
               "elapsed_s": elapsed, "n_opened_data_files": len(opened_rel), "forbidden_session_files_opened": ses3}
        (reports / "verify_run.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        log(f"VERIFY {'PASSED' if ok else 'FAILED'}: {len(writer.files)} files, {len(writer.mismatches)} mismatches, "
            f"{len(missing)} missing, {len(extra)} extra ({elapsed} s)")
        return 0 if ok else 1
    manifest = {"config_hash": ctx.config_hash, "code_sha256": ctx.code_sha256, "files": writer.files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (reports / "pilot_results.json").write_text(
        json.dumps(pipeline.jsonable(results), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    size = dir_size(out)
    n_rec = sum(len(r["settings_recordings"]) for r in results.values())
    runlog = {"elapsed_s": elapsed, "per_subject_s": timing, "n_recordings": n_rec, "output_bytes": size,
              "output_files": len(writer.files) + 1, "opened_data_files": opened_rel,
              "forbidden_session_files_opened": ses3, "config_hash": ctx.config_hash, "log": lines}
    (reports / "pilot_run_log.json").write_text(json.dumps(runlog, indent=1) + "\n", encoding="utf-8")
    log(f"done: {n_rec} recordings, {size / 1e9:.2f} GB, {elapsed} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
