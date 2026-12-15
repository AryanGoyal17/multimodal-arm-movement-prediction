"""Convert the EEG archive (GigaDB 100788, BBCI convert format, 2500 Hz) into a verified 250 Hz cache.

Single streaming pass over the archive (tarfile mode "r|gz"); the archive is only read.
Per member: extract to ROOT/data/tmp/convert (hashing the bytes with SHA-256 while copying), load,
decimate 2500 -> 250 Hz, write a staged recording directory under data/tmp, then move it into the
cache with one rename. Resumable: recordings that already have a complete cache directory are not
converted again, but their member bytes are hashed again and compared.

Usage (from ROOT):
  .venv\\Scripts\\python.exe -I -u tools\\convert_eeg.py [--limit N] [--workers 3] [--min-free-gb 5]

Exit codes: 0 all processed recordings OK (and, without --limit, the full 450 grid OK);
            1 at least one FAILED (or PENDING after a full pass); 2 setup error;
            3 stopped because free space on D: < --min-free-gb; 130 interrupted.

Cache layout (one directory per recording), ROOT/data/cache/eeg_250hz/sub{NN}/{canonical_id}/:
  signal.npy   int16 (n_samples_250, 60), time-major; physical = value * resolution_cache[ch]
               (float32 physical values if int16 overflows even at the cache resolution, flagged)
  meta.npz     every non-signal variable of the .mat, lossless (see encode_matlab), plus the MAT
               header and a description of the signal variables. Leaves are plain arrays; the
               structure is the JSON string in key "__schema__". Loadable with allow_pickle=False.
  markers.npz  flat marker table (mrk and mrk.misc) with original positions/codes + derived 250 Hz
               positions; markers.csv is the same table as CSV.
  info.json    provenance, scales, alignment, quantization statistics, file hashes.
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
INVENTORY = ROOT / "inventory" / "eeg_archive_members.csv"
CACHE = ROOT / "data" / "cache" / "eeg_250hz"
INDEX = CACHE / "index.csv"
INDEX_COPY = ROOT / "inventory" / "eeg_cache_index.csv"
REFRAW = ROOT / "data" / "reference_raw"
TMP = ROOT / "data" / "tmp" / "convert"
FILTER_NPZ = ROOT / "reports" / "decimation_filter.npz"
FILTER_MD = ROOT / "reports" / "decimation_filter.md"
LOGS = ROOT / "logs"

FS_ORIG = 2500
DECIM = 10
FS_CACHE = FS_ORIG // DECIM
N_CH = 60
# User decision 2026-12-12: the BBCI converter maps each channel's max |sample| to 32767, so the
# decimated signal overflows int16 at the original resolution. Cache resolution = 2 x original
# (exact in floating point), so quantization error <= resolution_cache/2 = resolution_orig.
RES_FACTOR = 2.0
INT16_MIN, INT16_MAX = -32768, 32767
CHUNK = 16 * 1024 * 1024

# Anti-alias filter spec (fixed before conversion)
NUMTAPS = 441
F_PASS, F_STOP = 100.0, 125.0
MAX_RIPPLE_DB, MIN_ATTEN_DB = 0.1, 80.0
REMEZ_WEIGHT = (1.0, 60.0)
PADTYPE = "line"

# reference_raw (user decision 2026-12-12: multigrasp realMove only -> 3.46 GB)
REFERENCE_MEMBERS = (
    "EEG_ConvertedData/EEG_session2_sub2_twist_reaMove.mat",          # naming typo
    "EEG_ConvertedData/EEG_session1_sub14_multigrasp_realMove.mat",   # known marker anomaly
    "EEG_ConvertedData/EEG_session1_sub16_multigrasp_realMove.mat",   # known marker anomaly
    "EEG_ConvertedData/EEG_session1_sub1_reaching_realMove.mat",      # no known anomaly
    "EEG_ConvertedData/EEG_session1_sub1_reaching_MI.mat",            # no known anomaly
)
REFERENCE_LIMIT_BYTES = 4 * 10 ** 9

INDEX_FIELDS = [
    "canonical_id", "session", "subject", "task", "condition", "source_member", "member_size",
    "sha256", "fs_orig", "fs_cache", "n_samples_orig", "n_samples_cache", "duration_s", "dtype",
    "resolution_factor", "max_quant_err_frac", "max_quant_err_phys", "max_abs_q", "n_channels",
    "n_markers", "n_misc_markers", "n_markers_out_of_range", "signal_sha256", "status", "reason",
    "flags", "converted_at", "last_rehash_at", "cache_dir",
]

log = logging.getLogger("convert_eeg")


class ConvertError(Exception):
    """Malformed or unexpected file content -> recording FAILED with this reason."""


# ----------------------------------------------------------------------------------------- utils
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def canonical_id(session, subject, task, condition):
    return f"sub{int(subject):02d}_ses{int(session)}_{task}_{condition}"


def cache_dir_for(cid):
    return CACHE / cid[:5] / cid


def atomic_write_text(path, text):
    tmp = TMP / (path.name + ".partial")
    tmp.write_text(text, encoding="utf-8", newline="")
    os.replace(tmp, path)


def scalar(arr, what):
    a = np.asarray(arr)
    if a.size != 1:
        raise ConvertError(f"{what}: expected a scalar, got shape {a.shape}")
    return a.reshape(()).item()


def cellstr(cell, what):
    """MATLAB cell array of char rows (chars_as_strings=False) -> list of str."""
    if not (isinstance(cell, np.ndarray) and cell.dtype == object):
        raise ConvertError(f"{what}: expected a cell array")
    out = []
    for el in cell.ravel(order="F"):
        el = np.asarray(el)
        if el.dtype.kind != "U" or (el.ndim == 2 and el.shape[0] > 1):
            raise ConvertError(f"{what}: cell element is not a char row ({el.dtype}, {el.shape})")
        out.append("".join(el.ravel().tolist()))
    return out


# -------------------------------------------------------------------------------------- filter
def design_filter():
    import scipy.signal as ss
    h = ss.remez(NUMTAPS, [0, F_PASS, F_STOP, FS_ORIG / 2], [1, 0], weight=list(REMEZ_WEIGHT),
                 fs=FS_ORIG, maxiter=200)
    return h / h.sum()  # DC gain exactly 1


def measure_filter(h):
    import scipy.signal as ss
    f, H = ss.freqz(h, worN=2 ** 20, fs=FS_ORIG)
    mag = np.abs(H)
    db = 20 * np.log10(np.maximum(mag, 1e-300))
    pb, sb = db[f <= F_PASS], db[f >= F_STOP]
    m = {
        "numtaps": int(len(h)),
        "group_delay_samples_2500": (len(h) - 1) / 2,
        "passband_ripple_pkpk_db": float(pb.max() - pb.min()),
        "passband_max_abs_dev_db": float(np.max(np.abs(pb))),
        "stopband_min_atten_db": float(-sb.max()),
        "f_minus3db_hz": float(f[np.argmax(db < -3)]),
        "f_minus6db_hz": float(f[np.argmax(db < -6)]),
        "dc_gain": float(h.sum()),
        "symmetric": bool(np.allclose(h, h[::-1], rtol=0, atol=1e-15)),
    }
    return m, f, db


def alignment_test(h):
    """Check that resample_poly(x, 1, 10, window=h) gives y[k] aligned with x[10k] (0-based)."""
    import scipy.signal as ss
    n = 250000
    res = {}
    imp = np.zeros(n)
    m = 1234
    imp[DECIM * m] = 1.0
    y = ss.resample_poly(imp, 1, DECIM, window=h, padtype=PADTYPE)
    res["impulse_at_orig_10m_peaks_at_cache_m"] = bool(int(np.argmax(y)) == m)
    res["output_length_is_ceil_n_over_10"] = bool(len(y) == math.ceil(n / DECIM))
    t = np.arange(n) / FS_ORIG
    worst = 0.0
    for f0 in (7.3, 45.0, 90.0):
        x = np.cos(2 * np.pi * f0 * t + 0.3)
        y = ss.resample_poly(x, 1, DECIM, window=h, padtype=PADTYPE)
        k = np.arange(len(y))[1000:-1000]
        worst = max(worst, float(np.max(np.abs(y[k] - x[DECIM * k]))))
    res["tone_max_abs_err_vs_x10k_unit_amplitude"] = worst
    # A 1-sample (2500 Hz) misalignment at 90 Hz would give ~0.23 error; ripple alone < 0.003.
    res["passed"] = bool(res["impulse_at_orig_10m_peaks_at_cache_m"]
                         and res["output_length_is_ceil_n_over_10"] and worst < 0.005)
    return res


def get_filter():
    """Use the saved filter if present (stable across resumed runs); else design and save it."""
    if FILTER_NPZ.exists():
        with np.load(FILTER_NPZ, allow_pickle=False) as z:
            h = z["h"].copy()
        fresh = design_filter()
        log.info("loaded saved filter %s; identical to a fresh design: %s",
                 FILTER_NPZ, bool(np.array_equal(h, fresh)))
    else:
        h = design_filter()
    m, f, db = measure_filter(h)
    al = alignment_test(h)
    ok = (m["passband_ripple_pkpk_db"] <= MAX_RIPPLE_DB and m["stopband_min_atten_db"] >= MIN_ATTEN_DB
          and m["symmetric"] and len(h) % 2 == 1 and al["passed"])
    if not ok:
        raise SystemExit(f"filter does not meet spec: {m} {al}")
    hsha = hashlib.sha256(np.ascontiguousarray(h, dtype="<f8").tobytes()).hexdigest()
    if not FILTER_NPZ.exists():
        sel = np.linspace(0, len(f) - 1, 20001).astype(int)
        tmp = TMP / "decimation_filter.npz.partial.npz"
        np.savez(tmp, h=h, freq_hz=f[sel], mag_db=db[sel], fs=np.float64(FS_ORIG),
                 decimation=np.int64(DECIM), f_pass=np.float64(F_PASS), f_stop=np.float64(F_STOP),
                 spec_max_ripple_db=np.float64(MAX_RIPPLE_DB),
                 spec_min_atten_db=np.float64(MIN_ATTEN_DB),
                 measured_json=np.array(json.dumps({**m, **{"alignment": al}})))
        os.replace(tmp, FILTER_NPZ)
        write_filter_md(m, al, hsha)
    return h, hsha, m, al


def write_filter_md(m, al, hsha):
    txt = f"""# Decimation filter (2500 Hz -> 250 Hz)

Design: linear-phase FIR, Parks-McClellan equiripple (`scipy.signal.remez`), {m['numtaps']} taps (odd, symmetric,
type I), bands [0, {F_PASS:g}] Hz pass / [{F_STOP:g}, 1250] Hz stop, weights {REMEZ_WEIGHT}, normalised to DC gain 1.
Applied as `scipy.signal.resample_poly(x, 1, 10, axis=0, window=h, padtype='{PADTYPE}')` on physical-unit
float64 data, one channel at a time. Coefficients and response: `decimation_filter.npz`
(h, freq_hz, mag_db). sha256 of h (little-endian float64): `{hsha}`.

| quantity | spec | measured (2^20-point freqz) |
|---|---|---|
| passband ripple 0-{F_PASS:g} Hz, peak-to-peak | <= {MAX_RIPPLE_DB} dB | {m['passband_ripple_pkpk_db']:.4f} dB (max abs dev {m['passband_max_abs_dev_db']:.4f} dB) |
| stopband attenuation >= {F_STOP:g} Hz | >= {MIN_ATTEN_DB:g} dB | {m['stopband_min_atten_db']:.2f} dB |
| -3 dB / -6 dB frequency | - | {m['f_minus3db_hz']:.2f} / {m['f_minus6db_hz']:.2f} Hz |
| group delay | - | {m['group_delay_samples_2500']:.0f} samples at 2500 Hz (compensated by resample_poly) |

## Alignment
All indices are **0-based**: cache sample k corresponds to original sample 10k (MATLAB 1-based: cache
k+1 <-> original 10k+1). The cache has ceil(T/10) samples. resample_poly compensates the filter's group
delay exactly (odd symmetric h). Checked numerically: an impulse at original sample 10m peaks at cache
sample m ({al['impulse_at_orig_10m_peaks_at_cache_m']}); output length ceil(n/10) ({al['output_length_is_ceil_n_over_10']});
unit tones at 7.3/45/90 Hz satisfy max|y[k] - x[10k]| = {al['tone_max_abs_err_vs_x10k_unit_amplitude']:.2e}.
A one-sample misalignment at 90 Hz would give an error of about 0.23.

Edges: padtype='{PADTYPE}' extends the signal linearly; the first/last {(m['numtaps'] - 1) // 2} original
samples (~{(m['numtaps'] - 1) / 2 / FS_ORIG * 1000:.0f} ms) are affected by the extension.

## Quantization
Cache value = rint(y / resolution_cache) as int16, resolution_cache = {RES_FACTOR:g} x nfo.resolution (per channel).
Max error <= resolution_cache/2 = nfo.resolution. If any value of a recording falls outside [-32768, 32767],
that recording is stored as float32 physical values instead (flagged FLOAT32 in the index). Values are never clipped.
"""
    atomic_write_text(FILTER_MD, txt)


# ------------------------------------------------------------------------- lossless metadata
def encode_matlab(v, leaves):
    """scipy-loaded MATLAB value -> JSON schema node; numeric/char/bool arrays go into `leaves`.

    struct arrays (struct_as_record=True): {"k":"struct","shape":..,"fields":[..],"el":[[node per field] per element]}
    cell arrays (object ndarray):          {"k":"cell","shape":..,"el":[node per element]}
    plain arrays:                          {"k":"array","key":"Lnnnnn"} (dtype/shape kept by .npy)
    Elements are listed in C order over np.ndindex(shape).
    """
    if type(v) is not np.ndarray:
        raise ConvertError(f"unsupported MATLAB value type {type(v).__name__} (e.g. object/function/sparse)")
    if v.dtype.names is not None:
        names = list(v.dtype.names)
        for f in names:
            if v.dtype[f] != object:
                raise ConvertError(f"unexpected non-object struct field dtype {v.dtype[f]}")
        el = [[encode_matlab(v[idx][f], leaves) for f in names] for idx in np.ndindex(v.shape)]
        return {"k": "struct", "shape": list(v.shape), "fields": names, "el": el}
    if v.dtype == object:
        return {"k": "cell", "shape": list(v.shape),
                "el": [encode_matlab(v[idx], leaves) for idx in np.ndindex(v.shape)]}
    if v.dtype.kind not in "biufcUS":
        raise ConvertError(f"unsupported leaf dtype {v.dtype}")
    key = f"L{len(leaves):05d}"
    leaves[key] = v
    return {"k": "array", "key": key}


# ---------------------------------------------------------------------------------- markers
MARKER_COLS = ["source", "index_in_source", "pos_orig", "toe", "class_index", "class_name",
               "y_colsum", "pos_250_exact", "pos_250", "in_range"]


def marker_rows(s, source, n_cache, fs_expected):
    names = s.dtype.names
    for req in ("pos", "toe", "fs"):
        if req not in names:
            raise ConvertError(f"{source}: missing field '{req}'")
    el = s[0, 0] if s.shape == (1, 1) else None
    if el is None:
        raise ConvertError(f"{source}: expected a 1x1 struct, got {s.shape}")
    pos, toe = np.asarray(el["pos"]), np.asarray(el["toe"])
    for nm, a in (("pos", pos), ("toe", toe)):
        if a.ndim != 2 or (min(a.shape) > 1):
            raise ConvertError(f"{source}.{nm}: expected a vector, got {a.shape}")
    pos, toe = pos.ravel(), toe.ravel()
    if pos.shape != toe.shape:
        raise ConvertError(f"{source}: pos {pos.shape} and toe {toe.shape} differ in length")
    fs = scalar(el["fs"], f"{source}.fs")
    if fs != fs_expected:
        raise ConvertError(f"{source}.fs = {fs} != nfo.fs {fs_expected}; positions not in 2500 Hz samples")
    if not np.all(np.isfinite(pos)):
        raise ConvertError(f"{source}.pos contains non-finite values")
    n = pos.size
    cls_idx = np.full(n, -1, dtype=np.int16)
    cls_name = np.full(n, "", dtype="<U32")
    ysum = np.full(n, np.nan)
    notes = []
    if "y" in names and "className" in names:
        y = np.asarray(el["y"])
        cn = cellstr(el["className"], f"{source}.className")
        if y.ndim == 2 and y.shape[1] == n and y.shape[0] == len(cn):
            ysum = y.sum(axis=0).astype(np.float64)
            for j in range(n):
                nz = np.flatnonzero(y[:, j])
                if nz.size == 1 and y[nz[0], j] == 1:
                    cls_idx[j] = nz[0]
                    cls_name[j] = cn[nz[0]]
        else:
            notes.append(f"{source}.y shape {y.shape} does not match className {len(cn)} x {n}; class columns left empty")
    else:
        notes.append(f"{source} has no y/className; class columns left empty")
    exact = (pos.astype(np.float64) - 1.0) / DECIM            # 1-based MATLAB pos -> 0-based / 10
    p250 = np.floor(exact + 0.5).astype(np.int64)             # round half up
    inr = (p250 >= 0) & (p250 < n_cache)
    tab = {
        "source": np.full(n, source, dtype="<U8"), "index_in_source": np.arange(n, dtype=np.int64),
        "pos_orig": pos.astype(np.float64), "toe": toe.astype(np.float64),
        "class_index": cls_idx, "class_name": cls_name, "y_colsum": ysum,
        "pos_250_exact": exact, "pos_250": p250, "in_range": inr,
    }
    if not np.all(pos == np.round(pos)):
        notes.append(f"{source}.pos has non-integer values")
    return tab, notes


# ----------------------------------------------------------------------------------- worker
_H = None
_HSHA = None


def _init_worker(h, hsha):
    global _H, _HSHA
    _H, _HSHA = h, hsha


def convert_one(job):
    """Runs in a worker process. Never raises: returns a dict with status OK or FAILED."""
    t0 = time.time()
    stage = Path(job["stage_dir"])
    out = {"status": "FAILED", "reason": "", "flags": ""}
    try:
        out.update(_convert(job, stage))
        out["status"] = "OK"
    except ConvertError as e:
        out["reason"] = f"ConvertError: {e}"
    except Exception as e:  # unexpected -> still FAILED with the reason, run continues
        out["reason"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            Path(job["tmp_path"]).unlink(missing_ok=True)
        except OSError as e:
            out["flags"] = (out.get("flags") or "") + f";TMP_DELETE_FAILED:{e}"
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _convert(job, stage):
    import scipy.io as sio
    import scipy.signal as ss

    path = job["tmp_path"]
    whos = sio.whosmat(path)
    names = [w[0] for w in whos]
    if len(set(names)) != len(names):
        raise ConvertError("duplicate variable names in file")
    sig = {w[0]: w for w in whos if re.fullmatch(r"ch\d+", w[0])}
    expected_sig = [f"ch{i}" for i in range(1, N_CH + 1)]
    if sorted(sig, key=lambda s: int(s[2:])) != expected_sig:
        raise ConvertError(f"signal variables are not exactly ch1..ch{N_CH}: {sorted(sig)}")
    lens = {w[1] for w in sig.values()}
    classes = {w[2] for w in sig.values()}
    if classes != {"int16"} or len(lens) != 1:
        raise ConvertError(f"signal variables: classes {classes}, shapes {lens}")
    shape = lens.pop()
    if len(shape) != 2 or shape[1] != 1:
        raise ConvertError(f"signal variable shape {shape}, expected (T, 1)")
    T = int(shape[0])
    other = [n for n in names if n not in sig]
    for req in ("nfo", "mrk"):
        if req not in other:
            raise ConvertError(f"missing variable '{req}'")

    meta = sio.loadmat(path, variable_names=other, mat_dtype=True, chars_as_strings=False,
                       squeeze_me=False, struct_as_record=True)
    missing = [n for n in other if n not in meta]
    if missing:
        raise ConvertError(f"variables listed by whosmat but not loaded: {missing}")

    nfo = meta["nfo"]
    if nfo.dtype.names is None or nfo.shape != (1, 1):
        raise ConvertError("nfo is not a 1x1 struct")
    for req in ("fs", "T", "resolution", "clab"):
        if req not in nfo.dtype.names:
            raise ConvertError(f"nfo has no field '{req}'")
    fs = scalar(nfo[0, 0]["fs"], "nfo.fs")
    if fs != FS_ORIG:
        raise ConvertError(f"nfo.fs = {fs}, expected {FS_ORIG}")
    nT = scalar(nfo[0, 0]["T"], "nfo.T")
    if nT != T:
        raise ConvertError(f"nfo.T = {nT} != channel length {T}")
    res = np.asarray(nfo[0, 0]["resolution"], dtype=np.float64)
    if res.size != N_CH:
        raise ConvertError(f"nfo.resolution has {res.size} values, expected {N_CH}")
    res = res.ravel()
    if not np.all(np.isfinite(res)) or np.any(res <= 0):
        raise ConvertError("nfo.resolution has non-finite or non-positive values")
    clab = cellstr(nfo[0, 0]["clab"], "nfo.clab")
    if len(clab) != N_CH:
        raise ConvertError(f"nfo.clab has {len(clab)} labels, expected {N_CH}")
    flags = []
    extra = [n for n in other if n not in ("nfo", "mrk", "mnt", "dat")]
    if extra:
        flags.append("EXTRA_VARIABLES:" + "|".join(extra))
    if "mnt" in meta and "clab" in (meta["mnt"].dtype.names or ()):
        if cellstr(meta["mnt"][0, 0]["clab"], "mnt.clab") != clab:
            flags.append("MNT_CLAB_DIFFERS_FROM_NFO")
    if "dat" in meta and "resolution" in (meta["dat"].dtype.names or ()):
        if not np.array_equal(np.asarray(meta["dat"][0, 0]["resolution"], dtype=np.float64).ravel(), res):
            flags.append("DAT_RESOLUTION_DIFFERS_FROM_NFO")

    n_cache = math.ceil(T / DECIM)

    # markers
    mrk = meta["mrk"]
    if mrk.dtype.names is None:
        raise ConvertError("mrk is not a struct")
    tabs, mnotes = [], []
    t, nt = marker_rows(mrk, "mrk", n_cache, FS_ORIG)
    tabs.append(t)
    mnotes += nt
    n_misc = 0
    if "misc" in mrk.dtype.names:
        misc = mrk[0, 0]["misc"]
        if isinstance(misc, np.ndarray) and misc.dtype.names is not None and misc.size == 1:
            t2, nt2 = marker_rows(misc, "mrk.misc", n_cache, FS_ORIG)
            tabs.append(t2)
            mnotes += nt2
            n_misc = t2["pos_orig"].size
        else:
            mnotes.append("mrk.misc present but not a 1x1 struct; not tabulated (kept in meta.npz)")
    else:
        mnotes.append("mrk has no misc field")
    mtab = {c: np.concatenate([t[c] for t in tabs]) for c in MARKER_COLS}
    n_oor = int(np.sum(~mtab["in_range"]))
    if n_oor:
        flags.append(f"MARKERS_OUT_OF_RANGE:{n_oor}")
    if mnotes:
        flags.append("MARKER_NOTES:" + " | ".join(mnotes))

    # lossless metadata
    leaves = {}
    schema = {
        "format": "eeg_250hz_meta_v1",
        "loader": "scipy.io.loadmat(mat_dtype=True, chars_as_strings=False, squeeze_me=False, struct_as_record=True)",
        "element_order": "C order over numpy.ndindex(shape)",
        "header": {"__version__": str(meta.get("__version__")),
                   "__globals__": [str(g) for g in meta.get("__globals__", [])]},
        "whosmat": [[w[0], list(w[1]), w[2]] for w in whos],
        "signal_variables": {"names": expected_sig, "orig_shape": [T, 1], "orig_class": "int16",
                             "stored_as": "signal.npy (decimated, see info.json)"},
        "variables": {},
    }
    leaves["__header__"] = np.frombuffer(meta["__header__"], dtype=np.uint8).copy()
    for n in other:
        schema["variables"][n] = encode_matlab(meta[n], leaves)
    leaves["__schema__"] = np.array(json.dumps(schema))

    # signal
    rc = res * RES_FACTOR
    h = _H
    sig_i16 = np.empty((n_cache, N_CH), dtype=np.int16)
    maxq = np.zeros(N_CH)
    errf = np.zeros(N_CH)
    errp = np.zeros(N_CH)
    overflow = []
    for c in range(N_CH):
        name = f"ch{c + 1}"
        x = sio.loadmat(path, variable_names=[name], mat_dtype=True)[name]
        if x.dtype != np.int16 or x.shape != (T, 1):
            raise ConvertError(f"{name}: loaded {x.dtype} {x.shape}")
        y = ss.resample_poly(x.ravel().astype(np.float64) * res[c], 1, DECIM, window=h, padtype=PADTYPE)
        if y.shape != (n_cache,):
            raise ConvertError(f"{name}: decimated length {y.shape} != {n_cache}")
        v = y / rc[c]
        q = np.rint(v)
        maxq[c] = np.max(np.abs(q))
        if q.max() > INT16_MAX or q.min() < INT16_MIN:
            overflow.append(c)
            continue
        sig_i16[:, c] = q.astype(np.int16)
        errf[c] = np.max(np.abs(q - v))
        errp[c] = np.max(np.abs(q * rc[c] - y))
    if overflow:
        # store the whole recording as float32 physical values (never clip)
        flags.append("FLOAT32:int16_overflow_at_cache_resolution_ch=" + "|".join(str(c + 1) for c in overflow))
        sig = np.empty((n_cache, N_CH), dtype=np.float32)
        for c in range(N_CH):
            name = f"ch{c + 1}"
            x = sio.loadmat(path, variable_names=[name], mat_dtype=True)[name]
            y = ss.resample_poly(x.ravel().astype(np.float64) * res[c], 1, DECIM, window=h, padtype=PADTYPE)
            sig[:, c] = y.astype(np.float32)
            errp[c] = np.max(np.abs(sig[:, c].astype(np.float64) - y))
            errf[c] = np.nan
        scale = np.ones(N_CH)
        dtype = "float32"
    else:
        sig = sig_i16
        scale = rc
        dtype = "int16"
        if np.any(errf > 0.5):  # cannot happen with rint; checked anyway
            raise ConvertError(f"quantization error above resolution/2: {errf.max()}")

    # write stage dir, then rename into the cache
    stage.mkdir(parents=True)
    np.save(stage / "signal.npy", sig, allow_pickle=False)
    np.savez(stage / "meta.npz", **leaves)
    np.savez(stage / "markers.npz", **mtab)
    with open(stage / "markers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MARKER_COLS)
        for i in range(mtab["pos_orig"].size):
            w.writerow([mtab[c][i].item() if hasattr(mtab[c][i], "item") else mtab[c][i] for c in MARKER_COLS])
    files = {p: sha256_file(stage / p) for p in ("signal.npy", "meta.npz", "markers.npz", "markers.csv")}
    now = dt.datetime.now().isoformat(timespec="seconds")
    row = {
        "fs_orig": FS_ORIG, "fs_cache": FS_CACHE, "n_samples_orig": T, "n_samples_cache": n_cache,
        "duration_s": T / FS_ORIG, "dtype": dtype, "resolution_factor": RES_FACTOR,
        "max_quant_err_frac": float(np.nanmax(errf)) if dtype == "int16" else "",
        "max_quant_err_phys": float(errp.max()), "max_abs_q": float(maxq.max()), "n_channels": N_CH,
        "n_markers": int(tabs[0]["pos_orig"].size), "n_misc_markers": n_misc,
        "n_markers_out_of_range": n_oor, "signal_sha256": files["signal.npy"],
        "flags": ";".join(flags), "converted_at": now, "reason": "",
    }
    info = {
        "canonical_id": job["cid"], "source_member": job["member"], "member_size": job["member_size"],
        "member_sha256": job["sha256"], "archive": str(ARCHIVE),
        "converter": "tools/convert_eeg.py", "converter_sha256": job["script_sha256"],
        "converted_at": now, "status": "OK", "row": row,
        "signal": {
            "file": "signal.npy", "shape": [n_cache, N_CH], "dtype": dtype, "layout": "time x channel",
            "channel_order": "ch1..ch60 = nfo.clab order", "clab": clab,
            "physical_units_note": "physical = stored * scale_per_channel; unit of nfo.resolution "
                                   "(uV by BBCI convention, not stated in the file)",
            "scale_per_channel": scale.tolist(), "resolution_orig": res.tolist(),
            "resolution_cache": rc.tolist(), "resolution_factor": RES_FACTOR,
            "max_abs_q_per_channel": maxq.tolist(),
            "max_quant_err_frac_per_channel": [None if np.isnan(e) else float(e) for e in errf],
            "max_quant_err_phys_per_channel": errp.tolist(),
            "fs_orig": FS_ORIG, "fs_cache": FS_CACHE, "decimation": DECIM,
            "alignment": "0-based: cache sample k <-> original sample 10k (MATLAB 1-based: k+1 <-> 10k+1); "
                         "n_cache = ceil(T/10)",
            "filter": {"file": "reports/decimation_filter.npz", "h_sha256": _HSHA,
                       "call": f"scipy.signal.resample_poly(x, 1, 10, window=h, padtype='{PADTYPE}')"},
        },
        "markers": {
            "file": "markers.npz / markers.csv (same table)", "columns": MARKER_COLS,
            "pos_orig": "mrk.pos / mrk.misc.pos as stored (1-based samples at 2500 Hz, MATLAB class double)",
            "pos_250_exact": "(pos_orig - 1) / 10  (0-based cache index, fractional)",
            "pos_250": "floor(pos_250_exact + 0.5): round half up (ties when (pos_orig-1) mod 10 == 5)",
            "in_range": "0 <= pos_250 < n_samples_cache (not clipped)",
            "class": "class_index/class_name only when the y column has exactly one 1; else -1/''",
            "lossless_original": "meta.npz variables.mrk",
            "notes": mnotes,
        },
        "files_sha256": files,
        "flags": flags,
    }
    with open(stage / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    final = Path(job["final_dir"])
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise ConvertError(f"final directory already exists, not overwritten: {final}")
    os.replace(stage, final)
    return row


# ------------------------------------------------------------------------------------ main
def load_inventory():
    with open(INVENTORY, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["type"] == "file"]
    inv = {}
    for r in rows:
        if not r["parse_status"].startswith("OK"):
            raise SystemExit(f"inventory has unparsed member {r['name']}")
        cid = canonical_id(r["session"], r["subject"], r["task"], r["condition"])
        inv[r["name"]] = {"cid": cid, "size": int(r["size"]), "session": int(r["session"]),
                          "subject": int(r["subject"]), "task": r["task"], "condition": r["condition"]}
    cids = [v["cid"] for v in inv.values()]
    if len(inv) != 450 or len(set(cids)) != 450:
        raise SystemExit(f"inventory does not hold exactly 450 unique recordings ({len(inv)}, {len(set(cids))})")
    return inv


def initial_rows(inv):
    rows = {}
    for name, v in inv.items():
        r = {k: "" for k in INDEX_FIELDS}
        r.update(canonical_id=v["cid"], session=v["session"], subject=v["subject"], task=v["task"],
                 condition=v["condition"], source_member=name, member_size=v["size"],
                 status="PENDING", cache_dir=str(cache_dir_for(v["cid"]).relative_to(CACHE)))
        d = cache_dir_for(v["cid"])
        if d.exists():
            try:
                info = json.loads((d / "info.json").read_text(encoding="utf-8"))
                missing = [p for p in info["files_sha256"] if not (d / p).exists()]
                if info.get("status") != "OK" or missing or info["source_member"] != name:
                    raise ValueError(f"status={info.get('status')} missing={missing}")
                r.update({k: info["row"].get(k, "") for k in info["row"]})
                r.update(sha256=info["member_sha256"], status="OK")
            except Exception as e:
                r.update(status="FAILED", reason=f"existing cache directory is invalid ({e}); "
                                                 f"not overwritten - inspect manually")
        rows[v["cid"]] = r
    return rows


def write_index(rows):
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = TMP / "index.csv.partial"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        for cid in sorted(rows):
            w.writerow({k: rows[cid].get(k, "") for k in INDEX_FIELDS})
    shutil.copyfile(tmp, TMP / "index_copy.partial")
    os.replace(tmp, INDEX)
    os.replace(TMP / "index_copy.partial", INDEX_COPY)


def setup_logging():
    LOGS.mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    lf = LOGS / f"convert_{ts}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for hd in (logging.FileHandler(lf, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        hd.setFormatter(fmt)
        log.addHandler(hd)
    return lf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N file members of the stream")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    a = ap.parse_args()
    lf = setup_logging()
    log.info("convert_eeg start; args=%s; log=%s", vars(a), lf)
    if not ARCHIVE.exists():
        log.error("archive not found: %s", ARCHIVE)
        return 2
    archive_size = ARCHIVE.stat().st_size
    script_sha = sha256_file(Path(__file__))

    # tmp: only files created by this script live in data/tmp/convert
    if TMP.exists():
        shutil.rmtree(TMP)
    (TMP / "members").mkdir(parents=True)
    (TMP / "stage").mkdir()
    CACHE.mkdir(parents=True, exist_ok=True)
    REFRAW.mkdir(parents=True, exist_ok=True)

    inv = load_inventory()
    ref_total = sum(inv[n]["size"] for n in REFERENCE_MEMBERS)
    log.info("reference_raw: %d members, %.3f GB total (limit %.1f GB)", len(REFERENCE_MEMBERS),
             ref_total / 1e9, REFERENCE_LIMIT_BYTES / 1e9)
    if ref_total > REFERENCE_LIMIT_BYTES:
        log.error("reference_raw total exceeds limit; aborting")
        return 2
    refs_needed, ref_problems = set(), []
    for n in REFERENCE_MEMBERS:
        p = REFRAW / Path(n).name
        if not p.exists():
            refs_needed.add(n)
        elif p.stat().st_size != inv[n]["size"]:
            ref_problems.append(f"{p} has size {p.stat().st_size} != member size {inv[n]['size']} (not overwritten)")
    for msg in ref_problems:
        log.error(msg)

    h, hsha, fm, al = get_filter()
    log.info("filter: %d taps, ripple %.4f dB, atten %.2f dB, alignment test passed=%s, sha256 %s",
             fm["numtaps"], fm["passband_ripple_pkpk_db"], fm["stopband_min_atten_db"], al["passed"], hsha)

    rows = initial_rows(inv)
    n_ok0 = sum(r["status"] == "OK" for r in rows.values())
    log.info("existing cache: %d OK, %d invalid, %d pending",
             n_ok0, sum(r["status"] == "FAILED" for r in rows.values()),
             sum(r["status"] == "PENDING" for r in rows.values()))
    write_index(rows)

    min_free = a.min_free_gb * 1e9
    pending = {}
    stop_reason = ""
    seen = 0
    unexpected = []
    t0 = time.time()

    def collect(done):
        for fut in done:
            cid = pending.pop(fut)
            try:
                res = fut.result()
            except Exception as e:  # worker process died
                res = {"status": "FAILED", "reason": f"worker crashed: {type(e).__name__}: {e}", "flags": ""}
            r = rows[cid]
            secs = res.pop("seconds", "")
            r.update({k: v for k, v in res.items() if k in INDEX_FIELDS})
            log.info("DONE %s status=%s %s%s (%ss)", cid, r["status"],
                     f"dtype={r['dtype']} max_q={r['max_abs_q']} err_frac={r['max_quant_err_frac']} "
                     f"markers={r['n_markers']}+{r['n_misc_markers']} oor={r['n_markers_out_of_range']}"
                     if r["status"] == "OK" else "", f" reason={r['reason']}" if r["reason"] else "", secs)
            if r["flags"]:
                log.info("     flags %s: %s", cid, r["flags"])
        write_index(rows)

    ex = ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker, initargs=(h, hsha))
    try:
        with open(ARCHIVE, "rb", buffering=0) as raw, \
                tarfile.open(fileobj=raw, mode="r|gz", bufsize=8 * 1024 * 1024) as tf:
            for ti in tf:
                if not ti.isfile():
                    continue
                seen += 1
                if a.limit and seen > a.limit:
                    log.info("--limit %d reached; stop reading the archive", a.limit)
                    break
                free = shutil.disk_usage(ROOT).free
                if free < min_free:
                    stop_reason = f"free space {free / 1e9:.2f} GB < {a.min_free_gb} GB"
                    log.error("STOP: %s (before member %s)", stop_reason, ti.name)
                    break
                v = inv.get(ti.name)
                if v is None:
                    unexpected.append(ti.name)
                    log.error("member not in inventory: %s (skipped)", ti.name)
                    continue
                cid, r = v["cid"], rows[v["cid"]]
                if ti.size != v["size"]:
                    r.update(status="FAILED", reason=f"member size {ti.size} != inventory {v['size']}")
                    log.error("%s: %s", cid, r["reason"])
                    continue
                need_convert = r["status"] == "PENDING"
                need_ref = ti.name in refs_needed
                if r["status"] == "FAILED" and r["reason"].startswith("existing cache directory"):
                    need_convert = False  # invalid existing dir: never overwritten automatically
                elif r["status"] == "FAILED":
                    need_convert = True
                src = tf.extractfile(ti)
                hs = hashlib.sha256()
                tmpf = TMP / "members" / Path(ti.name).name
                if need_convert or need_ref:
                    with open(tmpf, "wb") as f:
                        for b in iter(lambda: src.read(CHUNK), b""):
                            hs.update(b)
                            f.write(b)
                else:
                    for b in iter(lambda: src.read(CHUNK), b""):
                        hs.update(b)
                digest = hs.hexdigest()
                if need_ref:
                    part = TMP / (Path(ti.name).name + ".ref.partial")
                    shutil.copyfile(tmpf, part)
                    if sha256_file(part) != digest:
                        log.error("reference copy hash mismatch for %s; not installed", ti.name)
                        ref_problems.append(f"copy hash mismatch {ti.name}")
                        part.unlink()
                    else:
                        os.replace(part, REFRAW / Path(ti.name).name)
                        log.info("reference_raw copied: %s (sha256 %s)", Path(ti.name).name, digest)
                if r["status"] == "OK":
                    now = dt.datetime.now().isoformat(timespec="seconds")
                    if digest == r["sha256"]:
                        r["last_rehash_at"] = now
                        log.info("SKIP %s already OK; member sha256 re-checked: match", cid)
                    else:
                        r.update(status="FAILED", reason=f"member sha256 {digest} differs from hash recorded "
                                                         f"at conversion {r['sha256']}")
                        log.error("%s: %s", cid, r["reason"])
                    if need_ref:
                        tmpf.unlink()
                    write_index(rows)
                elif need_convert:
                    r.update(sha256=digest, status="RUNNING", reason="")
                    job = {"cid": cid, "member": ti.name, "member_size": ti.size, "sha256": digest,
                           "tmp_path": str(tmpf), "stage_dir": str(TMP / "stage" / cid),
                           "final_dir": str(cache_dir_for(cid)), "script_sha256": script_sha}
                    pending[ex.submit(convert_one, job)] = cid
                    while len(pending) >= a.workers:
                        collect(wait(pending, return_when=FIRST_COMPLETED)[0])
                else:
                    if need_ref:
                        tmpf.unlink()
                    log.info("%s left as %s: %s", cid, r["status"], r["reason"])
                pos = raw.tell()
                el = time.time() - t0
                eta = el / pos * (archive_size - pos) if pos else float("nan")
                log.info("[%d/450] %s %s | stream %.1f/%.1f GB | elapsed %.1f min | ETA %.1f min | free %.1f GB",
                         seen, cid, "convert" if need_convert else "hash-only", pos / 1e9, archive_size / 1e9,
                         el / 60, eta / 60, free / 1e9)
            else:
                log.info("end of archive stream reached")
        if pending:
            log.info("waiting for %d running conversions", len(pending))
            while pending:
                collect(wait(pending, return_when=FIRST_COMPLETED)[0])
    except KeyboardInterrupt:
        log.error("interrupted; cancelling pending work (completed recordings are kept)")
        ex.shutdown(wait=False, cancel_futures=True)
        for cid in pending.values():
            rows[cid].update(status="PENDING", reason="interrupted")
        write_index(rows)
        return 130
    finally:
        ex.shutdown(wait=True, cancel_futures=True)

    for r in rows.values():
        if r["status"] == "RUNNING":
            r.update(status="FAILED", reason="no result returned")
    write_index(rows)
    st = {s: sum(r["status"] == s for r in rows.values()) for s in ("OK", "FAILED", "PENDING")}
    log.info("index: %s (written to %s and %s)", st, INDEX, INDEX_COPY)
    for r in sorted(rows.values(), key=lambda r: r["canonical_id"]):
        if r["status"] == "FAILED":
            log.error("FAILED %s: %s", r["canonical_id"], r["reason"])
    flagged = [r["canonical_id"] for r in rows.values() if r["status"] == "OK" and r["flags"]]
    log.info("OK recordings with flags: %d", len(flagged))
    log.info("free space on D: %.2f GB; elapsed %.1f min", shutil.disk_usage(ROOT).free / 1e9,
             (time.time() - t0) / 60)
    if stop_reason:
        log.error("stopped early: %s", stop_reason)
        return 3
    if st["FAILED"] or unexpected or ref_problems:
        return 1
    if not a.limit and st["PENDING"]:
        log.error("%d recordings still PENDING after a full pass", st["PENDING"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
