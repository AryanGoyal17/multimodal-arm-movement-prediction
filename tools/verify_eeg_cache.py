"""Independent verification of the 250 Hz EEG cache against the archive (does NOT import convert_eeg.py).

Re-streams the archive (tarfile "r|gz", read-only) and checks, per recording:
  1. index.csv and disk hold all 450 canonical ids (full grid), status OK, files load with allow_pickle=False
  2. SHA-256 of the archive member == hash recorded at conversion (index.csv and info.json)
  3. every non-signal variable/field (incl. MAT header and variable listing) equals the original exactly
     (values, dtypes, shapes); marker table equals mrk / mrk.misc; derived 250 Hz positions recomputed
  4. signal: expected length/dtype; scale = 2 x nfo.resolution (int16) or 1 (float32); then
     a) Welch PSD cache vs original, 0.5-95 Hz, per channel: median |dB difference| <= 0.2 dB, over the
        bins where the original PSD is >= 20 dB above the cache quantization floor (user decision 2026-12-13)
     b) independent 250 Hz reference (FFT band-limit < 125 Hz, every 10th sample), same zero-phase
        0.5-90 Hz band-pass on both, first/last 2 s excluded: per channel r >= 0.9999, rel. RMS err <= 1 %
  5. each reference_raw file's SHA-256 equals its archive member
Thresholds are fixed below and are never changed after seeing results.

Usage (from ROOT): .venv\\Scripts\\python.exe -I -u tools\\verify_eeg_cache.py [--limit N] [--workers 3]
Outputs: reports/verify_eeg_cache.csv, reports/verify_eeg_cache_channels.csv, reports/verify_eeg_cache_summary.md
Final line: "VERIFY PASSED 450/450" or "VERIFY FAILED n/450" (+ list); with --limit a PARTIAL line instead.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(r"D:\EXO-project\data\archive\EEG_ConvertedData.tar.gz")
CACHE = ROOT / "data" / "cache" / "eeg_250hz"
INDEX = CACHE / "index.csv"
REFRAW = ROOT / "data" / "reference_raw"
TMP = ROOT / "data" / "tmp" / "verify"
REPORTS = ROOT / "reports"
OUT_CSV = REPORTS / "verify_eeg_cache.csv"
OUT_CH = REPORTS / "verify_eeg_cache_channels.csv"
OUT_MD = REPORTS / "verify_eeg_cache_summary.md"
LOGS = ROOT / "logs"
CHUNK = 16 * 1024 * 1024

# ---- fixed expectations and thresholds (set before looking at any result) ----
FS_ORIG, DECIM, FS_CACHE, N_CH = 2500, 10, 250, 60
RES_FACTOR = 2.0                       # user decision 2026-12-12 (cache resolution = 2 x nfo.resolution)
PSD_BAND = (0.5, 95.0)
PSD_SEG_S = 4.0                        # Welch: 4 s Hann segments, 50 % overlap -> 0.25 Hz bins at both rates
PSD_MEDIAN_ABS_DB_MAX = 0.2
# User decision 2026-12-13 (rule fixed before the full run): the original EEG is already low-passed at
# ~45 Hz, so bins above it hold only the original's quantization noise, and any 250 Hz re-quantization
# raises that floor. The PSD check therefore uses only bins where the ORIGINAL PSD is >= 20 dB above
# the cache's theoretical quantization-noise floor, scale^2 / (12 * 125) (one-sided density at 250 Hz;
# 0 for float32 recordings). A channel with fewer than PSD_MIN_BINS usable bins fails.
PSD_FLOOR_MARGIN_DB = 20.0
PSD_MIN_BINS = 20
BP_LOW, BP_HIGH = 0.5, 90.0            # zero-phase band-pass for the time-domain check
EDGE_S = 2.0
CORR_MIN = 0.9999
RELRMS_MAX = 0.01
# zero-variance rule (fixed in advance): if the band-passed reference channel has zero RMS the
# channel passes only if the band-passed cache channel also has zero RMS; zero PSD bins fail check a.

SUBJECTS, SESSIONS = range(1, 26), (1, 2, 3)
TASKS, CONDS = ("reaching", "multigrasp", "twist"), ("realMove", "MI")
NAME_RE = re.compile(r"^EEG_ConvertedData/EEG_session(\d+)_sub(\d+)_(reaching|multigrasp|twist)_(realMove|MI)\.mat$")
TYPO = {"EEG_ConvertedData/EEG_session2_sub2_twist_reaMove.mat": ("2", "2", "twist", "realMove")}

log = logging.getLogger("verify_eeg")


def member_to_cid(name):
    if name in TYPO:
        s, n, t, c = TYPO[name]
    else:
        m = NAME_RE.match(name)
        if not m:
            return None
        s, n, t, c = m.groups()
    return f"sub{int(n):02d}_ses{int(s)}_{t}_{c}"


def grid_ids():
    return sorted(f"sub{n:02d}_ses{s}_{t}_{c}" for n in SUBJECTS for s in SESSIONS for t in TASKS for c in CONDS)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ filters for the time check
def bandpass_design():
    import scipy.signal as ss
    hp = ss.butter(4, BP_LOW, btype="highpass", fs=FS_CACHE, output="sos")
    lp = ss.remez(201, [0, BP_HIGH, 100.0, FS_CACHE / 2], [1, 0], weight=[1, 10], fs=FS_CACHE)
    lp = lp / lp.sum()
    return hp, lp


def welch_psd(x, fs, nperseg):
    """Welch PSD: Hann window, 50 % overlap, per-segment mean removal, one-sided density.
    Same definition as scipy.signal.welch(window='hann', noverlap=nperseg//2, detrend='constant'),
    computed in blocks of segments (faster)."""
    import scipy.fft as sfft
    import scipy.signal as ss
    step = nperseg // 2
    w = ss.get_window("hann", nperseg)
    n = (len(x) - nperseg) // step + 1
    seg = np.lib.stride_tricks.as_strided(x, shape=(n, nperseg), strides=(x.strides[0] * step, x.strides[0]),
                                          writeable=False)
    acc = np.zeros(nperseg // 2 + 1)
    for i in range(0, n, 64):
        s = seg[i:i + 64]
        s = (s - s.mean(axis=1, keepdims=True)) * w
        acc += (np.abs(sfft.rfft(s, axis=1)) ** 2).sum(axis=0)
    P = acc / n / (fs * (w * w).sum())
    P[1:] *= 2
    if nperseg % 2 == 0:
        P[-1] /= 2
    return sfft.rfftfreq(nperseg, 1 / fs), P


def bandpass(x, hp, lp):
    """Zero-phase: forward-backward Butterworth high-pass + centred odd symmetric FIR low-pass."""
    import scipy.signal as ss
    y = ss.sosfiltfilt(hp, x)
    return ss.oaconvolve(y, lp, mode="same")


def describe_bandpass(hp, lp):
    import scipy.signal as ss
    f, H = ss.freqz(lp, worN=2 ** 16, fs=FS_CACHE)
    db = 20 * np.log10(np.maximum(np.abs(H), 1e-300))
    _, Hh = ss.sosfreqz(hp, worN=f, fs=FS_CACHE)
    # LP applied once (centred), HP applied forward-backward (squared magnitude)
    tot = 20 * np.log10(np.maximum(np.abs(H) * np.abs(Hh) ** 2, 1e-300))
    pb = (f >= 2) & (f <= BP_HIGH)
    return {
        "hp": "Butterworth order 4 high-pass 0.5 Hz, sosfiltfilt (zero-phase, effective order 8)",
        "lp": "201-tap equiripple FIR, pass 0-90 Hz, stop 100-125 Hz, applied centred (zero-phase)",
        "lp_passband_ripple_db": float(db[f <= BP_HIGH].max() - db[f <= BP_HIGH].min()),
        "lp_stop_atten_db": float(-db[f >= 100].max()),
        "total_gain_db_2_to_90Hz_min": float(tot[pb].min()),
        "total_gain_db_at_0.5Hz": float(tot[np.argmin(np.abs(f - 0.5))]),
    }


# ---------------------------------------------------------------------------- meta decoding
def decode(node, z):
    k = node["k"]
    if k == "array":
        return z[node["key"]]
    shape = tuple(node["shape"])
    if k == "cell":
        out = np.empty(shape, dtype=object)
        for idx, el in zip(np.ndindex(shape), node["el"]):
            out[idx] = decode(el, z)
        return out
    if k == "struct":
        fields = node["fields"]
        out = np.empty(shape, dtype=[(f, object) for f in fields])
        for idx, el in zip(np.ndindex(shape), node["el"]):
            for f, sub in zip(fields, el):
                out[f][idx] = decode(sub, z)
        return out
    raise ValueError(f"unknown node kind {k}")


def compare(a, b, path, diffs, limit=20):
    if len(diffs) >= limit:
        return
    if type(a) is not np.ndarray or type(b) is not np.ndarray:
        diffs.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
        return
    if a.shape != b.shape:
        diffs.append(f"{path}: shape {a.shape} vs {b.shape}")
        return
    an, bn = a.dtype.names, b.dtype.names
    if an is not None or bn is not None:
        if an != bn:
            diffs.append(f"{path}: struct fields {an} vs {bn}")
            return
        for idx in np.ndindex(a.shape):
            for f in an:
                compare(a[idx][f], b[idx][f], f"{path}{list(idx)}.{f}", diffs, limit)
        return
    if a.dtype == object or b.dtype == object:
        if a.dtype != b.dtype:
            diffs.append(f"{path}: dtype {a.dtype} vs {b.dtype}")
            return
        for idx in np.ndindex(a.shape):
            compare(a[idx], b[idx], f"{path}{{{list(idx)}}}", diffs, limit)
        return
    if a.dtype != b.dtype:
        diffs.append(f"{path}: dtype {a.dtype} vs {b.dtype}")
        return
    if not np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
        diffs.append(f"{path}: values differ")


# ----------------------------------------------------------------------------------- worker
def verify_one(job):
    t0 = time.time()
    res = {"canonical_id": job["cid"], "status": "FAIL", "reasons": [], "channels": []}
    try:
        _verify(job, res)
    except Exception as e:
        res["reasons"].append(f"exception {type(e).__name__}: {e}")
    finally:
        Path(job["tmp_path"]).unlink(missing_ok=True)
    if not res["reasons"]:
        res["status"] = "PASS"
    res["seconds"] = round(time.time() - t0, 1)
    return res


def _verify(job, res):
    import scipy.fft as sfft
    import scipy.io as sio
    import scipy.signal as ss

    R = res["reasons"]
    d = Path(job["cache_dir"])
    path = job["tmp_path"]

    # 1. loadability (allow_pickle=False everywhere)
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    sig = np.load(d / "signal.npy", mmap_mode="r", allow_pickle=False)
    with np.load(d / "meta.npz", allow_pickle=False) as z:
        mz = {k: z[k] for k in z.files}
    with np.load(d / "markers.npz", allow_pickle=False) as z:
        mk = {k: z[k] for k in z.files}
    res["loadable"] = True
    for p, hx in info["files_sha256"].items():
        if sha256_file(d / p) != hx:
            R.append(f"cache file {p} sha256 differs from info.json")

    # 2. member hash
    res["sha256_archive"] = job["sha256"]
    res["sha_match"] = job["sha256"] == job["index_sha256"] == info.get("member_sha256")
    if not res["sha_match"]:
        R.append(f"member sha256 {job['sha256']} vs index {job['index_sha256']} vs info {info.get('member_sha256')}")
    if info.get("source_member") != job["member"]:
        R.append(f"info.json source_member {info.get('source_member')} != {job['member']}")

    # 3. non-signal content
    whos = sio.whosmat(path)
    names = [w[0] for w in whos]
    signames = [n for n in names if re.fullmatch(r"ch\d+", n)]
    other = [n for n in names if n not in signames]
    orig = sio.loadmat(path, variable_names=other, mat_dtype=True, chars_as_strings=False,
                       squeeze_me=False, struct_as_record=True)
    schema = json.loads(str(mz["__schema__"][()]))
    diffs = []
    if [[w[0], list(w[1]), w[2]] for w in whos] != schema["whosmat"]:
        diffs.append("whosmat listing differs")
    if bytes(mz["__header__"].tobytes()) != orig["__header__"]:
        diffs.append("__header__ differs")
    if schema["header"]["__version__"] != str(orig["__version__"]):
        diffs.append("__version__ differs")
    if schema["header"]["__globals__"] != [str(g) for g in orig["__globals__"]]:
        diffs.append("__globals__ differs")
    if sorted(schema["variables"]) != sorted(other):
        diffs.append(f"stored variables {sorted(schema['variables'])} != original non-signal {sorted(other)}")
    for n in other:
        if n in schema["variables"]:
            compare(orig[n], decode(schema["variables"][n], mz), n, diffs)
    res["meta_equal"] = not diffs
    if diffs:
        R.append("meta differs: " + "; ".join(diffs[:5]))

    nfo = orig["nfo"][0, 0]
    T = int(np.asarray(nfo["T"]).item())
    fs = float(np.asarray(nfo["fs"]).item())
    resol = np.asarray(nfo["resolution"], dtype=np.float64).ravel()
    clab = ["".join(np.asarray(c).ravel().tolist()) for c in nfo["clab"].ravel(order="F")]
    if fs != FS_ORIG:
        R.append(f"nfo.fs {fs}")
    if signames != [f"ch{i}" for i in range(1, N_CH + 1)]:
        R.append(f"signal variable order {signames[:3]}...")
    n_cache = math.ceil(T / DECIM)

    # markers vs original
    mdiff = []
    srcs = [("mrk", orig["mrk"][0, 0])]
    if "misc" in orig["mrk"].dtype.names:
        srcs.append(("mrk.misc", orig["mrk"][0, 0]["misc"][0, 0]))
    exp_pos, exp_toe, exp_src = [], [], []
    for s, el in srcs:
        p = np.asarray(el["pos"]).ravel().astype(np.float64)
        exp_pos.append(p)
        exp_toe.append(np.asarray(el["toe"]).ravel().astype(np.float64))
        exp_src += [s] * p.size
    exp_pos, exp_toe = np.concatenate(exp_pos), np.concatenate(exp_toe)
    if not (np.array_equal(mk["pos_orig"], exp_pos) and np.array_equal(mk["toe"], exp_toe)
            and mk["source"].tolist() == exp_src):
        mdiff.append("pos/toe/source differ from mrk")
    else:
        pi = exp_pos.astype(np.int64)
        if np.array_equal(pi, exp_pos):          # integer positions: integer arithmetic
            p250 = (pi - 1 + DECIM // 2) // DECIM
        else:
            p250 = np.floor((exp_pos - 1) / DECIM + 0.5).astype(np.int64)
        if not np.array_equal(mk["pos_250"], p250):
            mdiff.append("pos_250 differs from independent recomputation")
        if not np.array_equal(mk["in_range"], (p250 >= 0) & (p250 < n_cache)):
            mdiff.append("in_range differs")
    res["markers_equal"] = not mdiff
    res["n_markers"] = int(exp_pos.size)
    if mdiff:
        R.append("markers: " + "; ".join(mdiff))

    # 4. signal shape/scale
    row = job["index_row"]
    res["length_ok"] = sig.shape == (n_cache, N_CH) and int(row["n_samples_cache"]) == n_cache \
        and int(row["n_samples_orig"]) == T
    if not res["length_ok"]:
        R.append(f"signal shape {sig.shape} / index {row['n_samples_orig']},{row['n_samples_cache']} "
                 f"vs expected ({n_cache},{N_CH}) T={T}")
        return
    res["dtype"] = str(sig.dtype)
    scale = np.asarray(info["signal"]["scale_per_channel"], dtype=np.float64)
    if sig.dtype == np.int16:
        exp_scale = resol * RES_FACTOR
        res["scale_ok"] = bool(np.array_equal(scale, exp_scale)
                               and np.array_equal(np.asarray(info["signal"]["resolution_orig"]), resol))
    elif sig.dtype == np.float32:
        res["scale_ok"] = bool(np.array_equal(scale, np.ones(N_CH)))
    else:
        res["scale_ok"] = False
    if res["dtype"] != row["dtype"]:
        R.append(f"dtype {res['dtype']} != index {row['dtype']}")
    if not res["scale_ok"]:
        R.append("scale differs from expected (2 x nfo.resolution for int16, 1 for float32)")
        return

    hp, lp = job["bp_hp"], job["bp_lp"]
    nps_o, nps_c = int(PSD_SEG_S * FS_ORIG), int(PSD_SEG_S * FS_CACHE)
    e = int(EDGE_S * FS_CACHE)
    nyq_c = FS_CACHE / 2
    psd_fail = corr_fail = rms_fail = 0
    for c in range(N_CH):
        name = f"ch{c + 1}"
        x = sio.loadmat(path, variable_names=[name], mat_dtype=True)[name].ravel()
        xo = x.astype(np.float64) * resol[c]
        xc = np.asarray(sig[:, c], dtype=np.float64) * scale[c]
        # a) Welch PSD
        fo, Po = welch_psd(xo, FS_ORIG, nps_o)
        fc, Pc = welch_psd(xc, FS_CACHE, nps_c)
        so = (fo >= PSD_BAND[0]) & (fo <= PSD_BAND[1])
        sc = (fc >= PSD_BAND[0]) & (fc <= PSD_BAND[1])
        if not np.allclose(fo[so], fc[sc], rtol=0, atol=1e-9):
            raise RuntimeError("Welch frequency grids differ")
        Po_b, Pc_b = Po[so], Pc[sc]
        floor = (scale[c] ** 2 / (12 * FS_CACHE / 2)) if sig.dtype == np.int16 else 0.0
        use = Po_b >= floor * 10 ** (PSD_FLOOR_MARGIN_DB / 10)
        n_used = int(use.sum())
        if n_used < PSD_MIN_BINS or np.any(Po_b[use] <= 0) or np.any(Pc_b[use] <= 0):
            psd_med = psd_max = float("inf")
        else:
            dd = np.abs(10 * np.log10(Pc_b[use]) - 10 * np.log10(Po_b[use]))
            psd_med, psd_max = float(np.median(dd)), float(np.max(dd))
        f_used = fo[so][use]
        # b) independent reference: remove end-to-end line, ideal FFT low-pass < 125 Hz, add line, take x[10k].
        # After line removal both ends are 0, so zero-padding to a fast FFT length keeps continuity.
        line = xo[0] + (xo[-1] - xo[0]) * np.arange(T) / max(T - 1, 1)
        L = sfft.next_fast_len(T, real=True)
        F = sfft.rfft(xo - line, n=L)
        F[sfft.rfftfreq(L, 1 / FS_ORIG) >= nyq_c] = 0
        ref = (sfft.irfft(F, n=L)[:T] + line)[::DECIM]
        del F
        if ref.shape != xc.shape:
            raise RuntimeError(f"reference length {ref.shape} != cache {xc.shape}")
        rb = bandpass(ref, hp, lp)[e:-e]
        cb = bandpass(xc, hp, lp)[e:-e]
        rms_r = float(np.sqrt(np.mean(rb ** 2)))
        rms_d = float(np.sqrt(np.mean((cb - rb) ** 2)))
        if rms_r == 0:
            corr = float("nan")
            relrms = 0.0 if float(np.sqrt(np.mean(cb ** 2))) == 0 else float("inf")
            corr_ok = relrms == 0.0
        else:
            corr = float(np.corrcoef(cb, rb)[0, 1])
            relrms = rms_d / rms_r
            corr_ok = corr >= CORR_MIN
        p_ok, r_ok = psd_med <= PSD_MEDIAN_ABS_DB_MAX, relrms <= RELRMS_MAX
        psd_fail += not p_ok
        corr_fail += not corr_ok
        rms_fail += not r_ok
        res["channels"].append({"canonical_id": job["cid"], "channel": c + 1, "clab": clab[c],
                                "psd_median_absdiff_db": psd_med, "psd_max_absdiff_db": psd_max,
                                "psd_bins_used": n_used, "psd_bins_excluded": int(so.sum() - n_used),
                                "psd_used_fmax_hz": float(f_used.max()) if n_used else "",
                                "quant_floor_psd": floor,
                                "corr": corr, "relrms": relrms, "rms_ref_bp": rms_r,
                                "pass": bool(p_ok and corr_ok and r_ok)})
    ch = res["channels"]
    wp = max(ch, key=lambda r: r["psd_median_absdiff_db"])
    wc = min(ch, key=lambda r: r["corr"] if not math.isnan(r["corr"]) else 2.0)
    wr = max(ch, key=lambda r: r["relrms"])
    res.update(psd_med_absdb_max=wp["psd_median_absdiff_db"], psd_worst_ch=wp["clab"],
               corr_min=wc["corr"], corr_worst_ch=wc["clab"], relrms_max=wr["relrms"], relrms_worst_ch=wr["clab"],
               n_channels_fail=sum(not r["pass"] for r in ch))
    if psd_fail:
        R.append(f"PSD median |diff| > {PSD_MEDIAN_ABS_DB_MAX} dB on {psd_fail} channels (max {wp['psd_median_absdiff_db']:.4f} at {wp['clab']})")
    if corr_fail:
        R.append(f"corr < {CORR_MIN} on {corr_fail} channels (min {wc['corr']:.6f} at {wc['clab']})")
    if rms_fail:
        R.append(f"rel RMS > {RELRMS_MAX} on {rms_fail} channels (max {wr['relrms']:.5f} at {wr['clab']})")


# ------------------------------------------------------------------------------------- main
REC_FIELDS = ["canonical_id", "source_member", "status", "reasons", "sha256_archive", "sha_match", "loadable",
              "meta_equal", "markers_equal", "n_markers", "length_ok", "dtype", "scale_ok",
              "psd_med_absdb_max", "psd_worst_ch", "corr_min", "corr_worst_ch", "relrms_max",
              "relrms_worst_ch", "n_channels_fail", "seconds"]
CH_FIELDS = ["canonical_id", "channel", "clab", "psd_median_absdiff_db", "psd_max_absdiff_db",
             "psd_bins_used", "psd_bins_excluded", "psd_used_fmax_hz", "quant_floor_psd", "corr",
             "relrms", "rms_ref_bp", "pass"]


def write_csv(path, fields, rows):
    tmp = TMP / (path.name + ".partial")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("; ".join(r[k]) if isinstance(r.get(k), list) else r.get(k, "")) for k in fields})
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    lf = LOGS / f"verify_{ts}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for hd in (logging.FileHandler(lf, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        hd.setFormatter(fmt)
        log.addHandler(hd)
    log.info("verify start; args=%s; log=%s", vars(a), lf)
    if TMP.exists():
        shutil.rmtree(TMP)
    (TMP / "members").mkdir(parents=True)
    hp, lp = bandpass_design()
    bpd = describe_bandpass(hp, lp)
    log.info("time-check band-pass: %s", bpd)

    # 1. index + disk + grid
    global_issues = []
    with open(INDEX, newline="", encoding="utf-8") as f:
        index = {r["canonical_id"]: r for r in csv.DictReader(f)}
    grid = grid_ids()
    missing = sorted(set(grid) - set(index))
    extra = sorted(set(index) - set(grid))
    if missing or extra:
        global_issues.append(f"index grid mismatch: missing {missing[:10]} extra {extra[:10]}")
    not_ok = sorted(c for c, r in index.items() if r["status"] != "OK")
    no_dir = sorted(c for c in index if not (CACHE / index[c]["cache_dir"] / "info.json").exists())
    disk_dirs = {p.parent.name for p in CACHE.glob("sub*/*/info.json")}
    stray = sorted(disk_dirs - set(grid))
    if stray:
        global_issues.append(f"cache directories outside the grid: {stray}")
    log.info("index: %d rows, %d not OK, %d without cache dir, grid missing %d, extra %d",
             len(index), len(not_ok), len(no_dir), len(missing), len(extra))

    results = {}
    member_hash = {}
    pending = {}
    seen = 0
    t0 = time.time()
    total = ARCHIVE.stat().st_size

    def collect(done):
        for fut in done:
            cid = pending.pop(fut)
            try:
                r = fut.result()
            except Exception as e:
                r = {"canonical_id": cid, "status": "FAIL", "reasons": [f"worker crashed: {e}"], "channels": []}
            r["source_member"] = index.get(cid, {}).get("source_member", "")
            results[cid] = r
            log.info("%s %s psd_med_max=%s corr_min=%s relrms_max=%s (%ss)%s", r["status"], cid,
                     r.get("psd_med_absdb_max"), r.get("corr_min"), r.get("relrms_max"), r.get("seconds"),
                     (" | " + "; ".join(r["reasons"])) if r["reasons"] else "")

    ex = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with open(ARCHIVE, "rb", buffering=0) as raw, \
                tarfile.open(fileobj=raw, mode="r|gz", bufsize=8 * 1024 * 1024) as tf:
            for ti in tf:
                if not ti.isfile():
                    continue
                seen += 1
                if a.limit and seen > a.limit:
                    break
                cid = member_to_cid(ti.name)
                tmpf = TMP / "members" / Path(ti.name).name
                hs = hashlib.sha256()
                src = tf.extractfile(ti)
                want = cid is not None and cid in index and index[cid]["status"] == "OK" and cid not in no_dir
                with open(tmpf, "wb") if want else open(os.devnull, "wb") as f:
                    for b in iter(lambda: src.read(CHUNK), b""):
                        hs.update(b)
                        f.write(b)
                member_hash[ti.name] = hs.hexdigest()
                if cid is None:
                    global_issues.append(f"unparsed archive member {ti.name}")
                    continue
                if not want:
                    why = "not in index" if cid not in index else (
                        f"index status {index[cid]['status']}" if index[cid]["status"] != "OK" else "no cache dir")
                    results[cid] = {"canonical_id": cid, "source_member": ti.name, "status": "FAIL",
                                    "reasons": [why], "channels": [], "sha256_archive": member_hash[ti.name]}
                    log.info("FAIL %s: %s", cid, why)
                    continue
                job = {"cid": cid, "member": ti.name, "sha256": member_hash[ti.name],
                       "index_sha256": index[cid]["sha256"], "index_row": index[cid],
                       "cache_dir": str(CACHE / index[cid]["cache_dir"]), "tmp_path": str(tmpf),
                       "bp_hp": hp, "bp_lp": lp}
                pending[ex.submit(verify_one, job)] = cid
                while len(pending) >= a.workers:
                    collect(wait(pending, return_when=FIRST_COMPLETED)[0])
                pos = raw.tell()
                el = time.time() - t0
                log.info("[%d/450] streamed %s | %.1f/%.1f GB | elapsed %.1f min | ETA %.1f min", seen, cid,
                         pos / 1e9, total / 1e9, el / 60, el / pos * (total - pos) / 60)
        while pending:
            collect(wait(pending, return_when=FIRST_COMPLETED)[0])
    finally:
        ex.shutdown(wait=True, cancel_futures=True)

    # 5. reference_raw
    ref_rows = []
    by_base = {Path(n).name: n for n in member_hash}
    for p in sorted(REFRAW.glob("*")):
        if p.name not in by_base:
            ok = None if a.limit else False
            ref_rows.append((p.name, p.stat().st_size, "not streamed in this run" if a.limit else "no matching member", ok))
            continue
        hx = sha256_file(p)
        ok = hx == member_hash[by_base[p.name]]
        ref_rows.append((p.name, p.stat().st_size, hx, ok))
    ref_fail = [r for r in ref_rows if r[3] is False]

    # outputs
    recs = [results[c] for c in sorted(results)]
    if not a.limit:
        for c in grid:
            if c not in results:
                recs.append({"canonical_id": c, "status": "FAIL", "reasons": ["not found in archive stream"],
                             "channels": []})
    write_csv(OUT_CSV, REC_FIELDS, recs)
    write_csv(OUT_CH, CH_FIELDS, [ch for r in recs for ch in r.get("channels", [])])
    n_pass = sum(r["status"] == "PASS" for r in recs)
    failed = sorted(r["canonical_id"] for r in recs if r["status"] != "PASS")
    if a.limit:
        final = (f"VERIFY PARTIAL (--limit {a.limit}): {n_pass}/{len(recs)} checked recordings passed; "
                 f"NOT a full verification")
    else:
        ok_all = n_pass == 450 and not failed and not global_issues and not ref_fail and len(ref_rows) > 0
        final = "VERIFY PASSED 450/450" if ok_all else f"VERIFY FAILED {len(failed)}/450"

    allch = [ch for r in recs for ch in r.get("channels", [])]
    def q(vals, f):
        v = [x for x in vals if x == x and not math.isinf(x)]
        return f(v) if v else float("nan")
    lines = [
        "# EEG 250 Hz cache verification", "",
        f"- Run: {dt.datetime.now().isoformat(timespec='seconds')} ({'--limit ' + str(a.limit) if a.limit else 'full'}), "
        f"elapsed {(time.time() - t0) / 60:.1f} min; log `{lf.name}`",
        f"- Index rows {len(index)}; not OK {len(not_ok)}; missing cache dirs {len(no_dir)}; grid missing {len(missing)}, extra {len(extra)}",
        f"- Recordings checked: {len(recs)}; PASS {n_pass}; FAIL {len(failed)}",
        "", "## Fixed thresholds",
        f"- Welch PSD (Hann, {PSD_SEG_S:g} s segments, 50 % overlap), {PSD_BAND[0]}-{PSD_BAND[1]} Hz: per-channel median |dB diff| <= {PSD_MEDIAN_ABS_DB_MAX}, "
        f"over bins where the original PSD is >= {PSD_FLOOR_MARGIN_DB:g} dB above the cache quantization floor "
        f"scale^2/(12*125) (user decision 2026-12-13: the original is low-passed at ~45 Hz, so higher bins hold only "
        f"quantization noise); < {PSD_MIN_BINS} usable bins = fail",
        f"- PSD bins excluded per channel: median {q([c['psd_bins_excluded'] for c in allch], np.median):.0f}, "
        f"max {q([c['psd_bins_excluded'] for c in allch], max):.0f} of {int((PSD_BAND[1] - PSD_BAND[0]) * PSD_SEG_S) + 1}; "
        f"highest frequency used: median {q([c['psd_used_fmax_hz'] for c in allch if c['psd_used_fmax_hz'] != ''], np.median):.2f} Hz",
        f"- Time domain vs FFT band-limit reference (ideal low-pass < 125 Hz after removing the end-to-end line, then x[10k]); "
        f"same zero-phase {BP_LOW}-{BP_HIGH} Hz band-pass on both; first/last {EDGE_S:g} s excluded: r >= {CORR_MIN}, rel RMS <= {RELRMS_MAX}",
        f"- Band-pass: {bpd['hp']}; {bpd['lp']} (LP ripple {bpd['lp_passband_ripple_db']:.4f} dB, stop {bpd['lp_stop_atten_db']:.1f} dB; "
        f"total gain 2-90 Hz >= {bpd['total_gain_db_2_to_90Hz_min']:.3f} dB)",
        "- Zero-variance rule: zero-RMS reference channel passes only if the cache channel is also zero; zero PSD bins fail.",
        "", "## Results over all checked channels",
        f"- channels: {len(allch)}; failing: {sum(not c['pass'] for c in allch)}",
        f"- PSD median |diff|: max {q([c['psd_median_absdiff_db'] for c in allch], max):.4f} dB, "
        f"median {q([c['psd_median_absdiff_db'] for c in allch], np.median):.4f} dB",
        f"- correlation: min {q([c['corr'] for c in allch], min):.7f}",
        f"- relative RMS error: max {q([c['relrms'] for c in allch], max):.5f}, median {q([c['relrms'] for c in allch], np.median):.5f}",
        "", "## reference_raw",
    ] + [f"- {n} ({s:,} bytes): {'OK' if ok else ('NOT CHECKED' if ok is None else 'MISMATCH')} {hx}" for n, s, hx, ok in ref_rows] + [
        "", "## Global issues", *(f"- {g}" for g in global_issues or ["none"]),
        "", "## Failing recordings", *(f"- {r['canonical_id']}: {'; '.join(r['reasons'])}" for r in recs if r["status"] != "PASS"),
        "", f"**{final}**",
    ]
    tmp = TMP / "summary.partial"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_MD)
    log.info("wrote %s, %s, %s", OUT_CSV, OUT_CH, OUT_MD)
    for g in global_issues:
        log.error("global: %s", g)
    if failed:
        log.error("failing: %s", failed)
    print(final + (" " + ", ".join(failed) if failed and not a.limit else ""), flush=True)
    return 0 if final.startswith("VERIFY PASSED") or (a.limit and not failed and not ref_fail) else 1


if __name__ == "__main__":
    sys.exit(main())
