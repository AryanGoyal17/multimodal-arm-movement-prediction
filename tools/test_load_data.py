"""Tests for tools/load_data.py (read-only on the cache).

  .venv\\Scripts\\python.exe -I -u tools\\test_load_data.py --sample-root C:\\EXO-Project-Data
        [--scan [--scan-csv out.csv]]

1. load_recording == direct np.load + scale, mask included, for every recording in the sample plus 20 random EMG
   and 20 random EOG recordings (sessions 1-2) of the full cache, numpy.random.default_rng(20261221).
2. load_tables on the sample and on the full tables: identical dtype for every column; the sample rows equal the
   full rows of the same recordings.
3. --scan: counts of -32768 and +32767 outside masked regions in the full EMG and EOG caches (report only).
Exit 0 if every test passes, 1 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from load_data import load_recording, load_tables, validity_mask  # noqa: E402

ROOT = TOOLS.parent
CACHE = ROOT / "data" / "cache"
SEED = 20261221


def direct(d: Path):
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    raw = np.load(d / "signal.npy", allow_pickle=False)
    res = np.asarray(info["signal"]["resolution"], dtype=np.float64)
    f = d / "channel_valid.npy"
    mask = np.load(f, allow_pickle=False) if f.exists() else np.ones(raw.shape, dtype=bool)
    x = np.where(mask, raw.astype(np.float64) * res, np.nan)
    with np.load(d / "markers.npz", allow_pickle=False) as z:
        mk = {k: z[k] for k in z.files}
    return x, mask, info["signal"]["fs"], info["signal"]["clab"], mk


def check_recording(d: Path) -> list:
    r = load_recording(d)
    x, mask, fs, clab, mk = direct(d)
    errs = []
    if r.signal.dtype != np.float64 or r.signal.shape != x.shape: errs.append("dtype/shape")
    elif r.signal.tobytes() != x.tobytes(): errs.append("signal bytes")
    if r.valid.dtype != np.bool_ or not np.array_equal(r.valid, mask): errs.append("mask")
    if not np.array_equal(np.isnan(r.signal), ~mask): errs.append("NaN != ~mask")
    if r.fs != fs or list(r.channels) != clab: errs.append("fs/channels")
    if r.markers.keys() != mk.keys() or not all(np.array_equal(r.markers[k], mk[k]) for k in mk): errs.append("markers")
    return errs, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-root", required=True)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--scan-csv")
    a = ap.parse_args()
    sample = Path(a.sample_root)
    ok_all = True

    # ---- 1. recordings
    dirs = sorted(p.parent for p in sample.glob("E[MO]G/M[EI]/*/info.json"))
    rec = pd.read_csv(CACHE / "recordings.csv", dtype=str, keep_default_na=False)
    ids = sorted(rec.loc[rec["session"].isin(["1", "2"]), "recording_id"])
    rng = np.random.default_rng(SEED)
    rand = {m: list(rng.choice(ids, 20, replace=False)) for m in ("emg", "eog")}
    for m, rids in rand.items():
        dirs += [CACHE / f"{m}_2500hz" / r[:5] / r for r in rids]
    n_ok = 0
    for d in dirs:
        errs, r = check_recording(d)
        n_ok += not errs
        tag = "sample" if str(d).startswith(str(sample)) else "cache "
        print(f"  [{tag}] {r.modality} {r.recording_id}: {r.signal.shape} masked {int((~r.valid).sum())} "
              f"-> {'OK' if not errs else errs}")
        del r
    print(f"TEST 1 load_recording == direct load+scale: {n_ok}/{len(dirs)}")
    ok_all &= n_ok == len(dirs)

    # ---- 2. tables
    ts, tf = load_tables(sample), load_tables(ROOT)
    n_col = n_same = 0
    for name in tf:
        for c in tf[name].columns:
            n_col += 1
            n_same += ts[name][c].dtype == tf[name][c].dtype
        sub = tf[name][tf[name]["recording_id"].isin(ts["recordings"]["recording_id"])] if name != "class_map" else tf[name]
        pd.testing.assert_frame_equal(ts[name].reset_index(drop=True), sub.reset_index(drop=True))
        print(f"  {name}: sample rows {len(ts[name])}, full rows {len(tf[name])}, rows equal to full subset: yes")
    print(f"TEST 2 load_tables dtypes sample == full: {n_same}/{n_col} columns")
    ok_all &= n_same == n_col

    # ---- 3. scan
    if a.scan:
        rows = []
        for m in ("emg", "eog"):
            idx = pd.read_csv(CACHE / f"{m}_2500hz" / "index.csv", dtype=str, keep_default_na=False)
            for cd, rid in zip(idx["cache_dir"], idx["canonical_id"]):
                d = CACHE / f"{m}_2500hz" / cd.replace("\\", "/")
                sig = np.load(d / "signal.npy", mmap_mode="r", allow_pickle=False)
                valid = validity_mask(d, sig.shape)
                clab = json.loads((d / "info.json").read_text(encoding="utf-8"))["signal"]["clab"]
                lo = np.zeros(sig.shape[1], np.int64)
                hi = np.zeros(sig.shape[1], np.int64)
                for i in range(0, sig.shape[0], 1 << 21):
                    s, v = np.asarray(sig[i:i + (1 << 21)]), valid[i:i + (1 << 21)]
                    lo += ((s == -32768) & v).sum(0)
                    hi += ((s == 32767) & v).sum(0)
                for k, ch in enumerate(clab):
                    rows.append({"modality": m, "recording_id": rid, "channel": ch, "n_samples": sig.shape[0],
                                 "n_min_-32768": int(lo[k]), "n_max_+32767": int(hi[k])})
            print(f"  scanned {m}: {len(idx)} recordings", flush=True)
        df = pd.DataFrame(rows)
        if a.scan_csv:
            df.to_csv(a.scan_csv, index=False)
        df["n_total"] = df["n_min_-32768"] + df["n_max_+32767"]
        for m, g in df.groupby("modality"):
            per = g.groupby("recording_id")[["n_min_-32768", "n_max_+32767", "n_total"]].sum()
            print(f"SCAN {m}: total -32768 {int(per['n_min_-32768'].sum())}, +32767 {int(per['n_max_+32767'].sum())}, "
                  f"recordings affected {int((per.n_total > 0).sum())}/{len(per)}")
            print("  per channel:", g.groupby("channel")[["n_min_-32768", "n_max_+32767"]].sum().to_dict("index"))
            top = per[per.n_total > 0].sort_values("n_total", ascending=False).head(20)
            print(top.to_string())
    print("ALL TESTS PASSED" if ok_all else "TESTS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
