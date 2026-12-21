"""Check a built EMG/EOG sample against its source data. Read-only everywhere. Exit 0 only if every check passes.

  .venv\\Scripts\\python.exe -I -u tools\\share_sample\\check_sample.py --data-version data-v1 --out-root C:\\EXO-Project-Data

Checks: selection == meta/files.csv == folders on disk; no session 3; SHA-256 of every copied file == source (and
== info.json files_sha256); load_recording(copy) == load_recording(source) (signal, mask, fs, channels, markers);
mask == damaged_channels; meta tables == the source rows of the selected recordings with load_tables dtypes equal
to the full tables; trial counts (reaching 300, multigrasp 150, twist 100); flag columns unchanged;
MANIFEST.sha256 covers every file and matches. Also prints flag counts and the MI trials without
mi_emg_active_trial.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from load_data import load_recording, load_tables, read_table  # noqa: E402
from selection import MOD_DIR, select, version_paths  # noqa: E402

EXPECTED_TRIALS = {"reaching": 300, "multigrasp": 150, "twist": 100}
TRIAL_FLAGS = ["late_end", "shared_recording", "condition_check", "window_clipped", "mi_emg_active_trial"]
REC_FLAGS = ["n_late_end", "shared_recording", "condition_check", "emg_note", "damaged_channels"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Checks:
    def __init__(self):
        self.n = self.ok = 0

    def __call__(self, cond, what):
        self.n += 1
        self.ok += bool(cond)
        if not cond:
            print(f"  FAIL: {what}")
        return cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", default="data-v1")
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    out = Path(a.out_root)
    paths = version_paths(a.data_version)
    df = select(a.data_version, verbose=False)
    chk = Checks()

    # ---- selection vs disk
    chk((df["session"] != 3).all(), "session 3 in selection")
    files = pd.read_csv(out / "meta" / "files.csv", dtype=str, keep_default_na=False)
    chk(files["relative_path"].tolist() == df["rel_dir"].tolist(), "meta/files.csv != selection")
    on_disk = sorted(p.relative_to(out).as_posix() for top in MOD_DIR.values() for p in (out / top).glob("*/*"))
    chk(on_disk == sorted(df["rel_dir"]), f"folders on disk {on_disk} != selection")
    for top in MOD_DIR.values():
        for c in ("ME", "MI"):
            print(f"{top}/{c}: {sorted(p.name for p in (out / top / c).iterdir())}")

    # ---- hashes and loads
    n_files = n_files_ok = 0
    n_rec_ok = 0
    rec_tab = pd.read_csv(paths["tables"]["recordings"], dtype=str, keep_default_na=False).set_index("recording_id")
    for r in df.itertuples():
        src, dst = Path(r.src_dir), out / r.rel_dir
        names = sorted(p.name for p in src.iterdir())
        chk(sorted(p.name for p in dst.iterdir()) == names, f"{r.rel_dir}: file list")
        info = json.loads((src / "info.json").read_text(encoding="utf-8"))
        for n in names:
            n_files += 1
            h = sha256(src / n)
            good = h == sha256(dst / n) and info["files_sha256"].get(n, h) == h
            n_files_ok += good
            chk(good, f"{r.rel_dir}/{n}: SHA-256")
        A, B = load_recording(src), load_recording(dst)
        dmg = rec_tab.loc[r.recording_id, "damaged_channels"] if r.modality == "eog" else ""
        want = np.ones_like(B.valid)
        if dmg:
            mod, lab, v0, v1 = dmg.split(":")
            k = B.channels.index(lab)
            want[:, k] = False
            want[int(v0):int(v1), k] = True
        same = (A.signal.tobytes() == B.signal.tobytes() and np.array_equal(A.valid, B.valid) and A.fs == B.fs
                and A.channels == B.channels and A.markers.keys() == B.markers.keys()
                and all(np.array_equal(A.markers[k], B.markers[k]) for k in A.markers)
                and np.array_equal(B.valid, want) and np.array_equal(np.isnan(B.signal), ~B.valid))
        n_rec_ok += chk(same, f"{r.rel_dir}: load_recording copy != source or mask != damaged_channels")
        print(f"  {r.modality} {r.recording_id}: {B.signal.shape} fs {B.fs} masked {int((~B.valid).sum())} "
              f"{'OK' if same else 'FAIL'}")
        del A, B
    print(f"SHA-256 copy == source: {n_files_ok}/{n_files} files; load_recording copy == source: "
          f"{n_rec_ok}/{len(df)} recordings")

    # ---- tables
    ts = load_tables(out)
    tf = {n: read_table(p, n) for n, p in paths["tables"].items()}
    ids = set(df["recording_id"])
    for name in tf:
        sub = tf[name] if name == "class_map" else tf[name][tf[name]["recording_id"].isin(ids)]
        same_dt = all(ts[name][c].dtype == tf[name][c].dtype for c in tf[name].columns)
        try:
            pd.testing.assert_frame_equal(ts[name].reset_index(drop=True), sub.reset_index(drop=True))
            same_rows = True
        except AssertionError as e:
            same_rows = False
            print(e)
        chk(same_dt and same_rows, f"meta/{name}.csv dtypes or rows")
        print(f"  meta/{name}.csv: {len(ts[name])} rows, dtypes == full {same_dt}, rows == source subset {same_rows}")
    tr, rc, ui = ts["trials"], ts["recordings"], ts["unlabeled_intervals"]
    cnt = tr.groupby(["recording_id", "task"]).size()
    for (rid, task), n in cnt.items():
        chk(n == EXPECTED_TRIALS[task], f"{rid}: {n} trials, expected {EXPECTED_TRIALS[task]}")
    chk(set(cnt.index.get_level_values(0)) == ids, "trials missing for a selected recording")
    print(f"trial counts: {dict(cnt.droplevel(1))}")
    full_tr = tf["trials"].set_index("trial_id")
    chk(full_tr.loc[tr["trial_id"], TRIAL_FLAGS].reset_index(drop=True).equals(tr[TRIAL_FLAGS]), "trial flags changed")
    full_rc = tf["recordings"].set_index("recording_id")
    chk(full_rc.loc[rc["recording_id"], REC_FLAGS].reset_index(drop=True).equals(rc[REC_FLAGS]), "recording flags changed")

    # ---- flag counts
    print(f"FLAGS ({len(tr)} trials):")
    for c in TRIAL_FLAGS:
        print(f"  {c}: {tr[c].astype('string').fillna('<empty>').replace('', '<empty>').value_counts().to_dict()}")
    print("  per recording:")
    per = tr.groupby("recording_id").agg(trials=("trial_id", "size"), late_end=("late_end", "sum"),
                                         window_clipped=("window_clipped", "sum"),
                                         mi_emg_true=("mi_emg_active_trial", lambda x: int((x == True).sum())),  # noqa: E712
                                         mi_emg_empty=("mi_emg_active_trial", lambda x: int(x.isna().sum())))
    per["unlabeled_intervals"] = ui.groupby("recording_id").size().reindex(per.index).fillna(0).astype(int)
    per = per.join(rc.set_index("recording_id")[["emg_note", "damaged_channels"]])
    print(per.to_string())
    print(f"  unlabeled intervals: {len(ui)} in {ui['recording_id'].nunique()} recording(s)")

    # ---- MI trials with empty mi_emg_active_trial
    seg = ts["segments"].set_index("segment_id")
    last = tr.loc[tr.groupby("segment_id")["cue_sample_orig"].idxmax(), "trial_id"]
    e = tr[(tr["condition"] == "MI") & tr["mi_emg_active_trial"].isna()].copy()
    e["is_last_in_segment"] = e["trial_id"].isin(last)
    e["segment_end_sample_250"] = seg.loc[e["segment_id"], "end_sample_250"].to_numpy()
    # *_250 columns are 250 Hz sample indices by definition
    e["code8_to_segment_end_s"] = (e["segment_end_sample_250"] - e["end_sample_250"]) / 250
    print("MI trials with empty mi_emg_active_trial (E3 rest window = code 8 + 0.5..3.0 s):")
    print(e[["trial_id", "window_clipped", "is_last_in_segment", "cue_to_end_s", "code8_to_segment_end_s"]].to_string(index=False))
    clipped = tr[tr["window_clipped"]]
    print("window_clipped trials:", clipped["trial_id"].tolist(),
          "all last in segment:", bool(clipped["trial_id"].isin(last).all()))

    # ---- manifest
    man = (out / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()
    listed = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in man}
    allf = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    chk(sorted(listed) == allf, "MANIFEST does not list exactly the files on disk")
    n_man_ok = sum(sha256(out / p) == h for p, h in listed.items())
    chk(n_man_ok == len(listed), "MANIFEST hash mismatch")
    print(f"MANIFEST.sha256: {n_man_ok}/{len(listed)} files match")
    print(f"CHECKS {'PASSED' if chk.ok == chk.n else 'FAILED'} {chk.ok}/{chk.n}")
    return 0 if chk.ok == chk.n else 1


if __name__ == "__main__":
    sys.exit(main())
