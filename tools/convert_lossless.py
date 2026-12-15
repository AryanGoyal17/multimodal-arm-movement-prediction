"""Phase E1: lossless cache of the EMG or EOG archive (GigaDB 100788, BBCI convert format, 2500 Hz).

No resampling, no re-quantization: the signal is stored in its original dtype (int16) and values, the
other variables losslessly. Single streaming pass over the archive (read-only): raw file -> own gzip reader
(CheckedGunzip: zlib, CRC32/ISIZE recorded per member instead of raised) -> tarfile mode "r|"; MD5 of the archive
file computed on the fly; at the end the gzip stream is read to EOF (CRC32/ISIZE check) and the MD5 compared with GigaDB's published value. Per member: extract to
ROOT/data/tmp/convert_{mod} (SHA-256 while copying; must equal the E0 inventory hash), convert in a worker
process into a staging directory, then move it into the cache with one rename (atomic). Resumable:
recordings with a complete cache directory are not converted again; their member bytes are hashed again
and compared. Malformed members are marked FAILED with the reason; the run continues. Before each member
the free space on D: must be >= --min-free-gb (default 10), else the run stops cleanly (exit 3).

Usage (from ROOT):
  .venv\\Scripts\\python.exe -I -u tools\\convert_lossless.py --modality emg [--limit N] [--workers 3]
        [--min-free-gb 10]

Exit codes: 0 all OK (and, without --limit, 450/450 OK, archive MD5 and gzip CRC OK); 1 some FAILED/PENDING,
            or archive MD5/CRC problem; 2 setup error; 3 stopped for free space; 130 interrupted.

Cache layout, ROOT/data/cache/{mod}_2500hz/sub{NN}/{canonical_id}/ (canonical ids as in the EEG cache):
  signal.npy   original int16 samples, shape (T, n_ch), time x channel, column k = MAT variable ch{k+1}
               (= nfo.clab{k+1}); values and dtype exactly as in the file; memory-mappable.
               physical = value * nfo.resolution[k] (unit not stated in the file; uV by BBCI convention).
  meta.npz     every non-signal variable (mrk, mnt, nfo, dat, ...), lossless: leaves are plain arrays as
               loaded by scipy.io.loadmat(mat_dtype=True, chars_as_strings=False, squeeze_me=False,
               struct_as_record=True) (MATLAB classes); the structure is the JSON string in "__schema__";
               "__header__" holds the 116-byte MAT header text. Loadable with allow_pickle=False.
  markers.npz  flat marker table of mrk and mrk.misc with the original positions/codes (1-based samples at
               2500 Hz) and class columns; markers.csv is the same table.
  info.json    provenance (member, sizes, hashes), channel labels, resolution, file hashes.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import sys
import tarfile
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODS = {
    "emg": {"archive": ROOT / "data" / "archive" / "EMG_ConvertedData.tar.gz", "n_ch": 7,
            "md5": "09a210a06a6771d58ec0d775c07a8321"},
    "eog": {"archive": ROOT / "data" / "archive" / "EOG_ConvertedData.tar.gz", "n_ch": 4,
            "md5": "5bfeec2eac0ecb66c342318a11d62f11"},
}
MD5_SOURCE = "GigaDB 100788.md5 (copy: inventory/gigadb_100788.md5)"
# Documented exception (user decision 2026-12-14; evidence: reports/eog_damage_assessment.md). GigaDB serves an
# EOG archive whose MD5 differs from the published one (two independent downloads, identical bytes) and whose gzip
# CRC fails; exactly two variables are damaged. The archive is accepted ONLY with exactly this MD5 and CRC pair,
# and ONLY these two variables may fail; anything else that fails is a real FAILED. For a damaged variable only
# the first valid_samples samples are stored; the rest is marked missing in
# channel_valid.npy and holds the sentinel -32768 (never a data value: |stored| <= 32767 by the BBCI scaling).
# Nothing is filled, interpolated or reconstructed.
# valid_samples = samples whose two bytes are both produced by deflate symbols that end before the first damaged
# byte of the compressed variable (assessment, section "Valid prefix"): ses1 ch1 -- first damaged byte = deflate
# byte 14028696, which is the start of a 4 KiB page of the .gz file (offset 15005749248 = 3663513 * 4096) inside a
# stored block; ses2 ch3 -- first damaged byte = deflate byte 193, start of a run of 1044480 zero bytes (255 whole
# 4 KiB pages of the .mat file, from file offset 28856320 = 7045 * 4096) that was already present when the archive
# was compressed. zlib decodes further (9277441 / 1790769 samples) but that extra output comes from damaged bytes.
SENTINEL = -32768
EXCEPTIONS = {
    "eog": {
        "id": "EOG-GIGADB-SERVED-2026-12-14",
        "served_md5": "e9f39854a968dbb96723c731fc4ff3ee",
        "gzip_crc_stored": "0x8155fba5", "gzip_crc_computed": "0x138b71c0",
        "damaged": {
            "EOG_ConvertedData/EOG_session1_sub3_reaching_MI.mat": {"element": 3, "variable": "ch1", "valid_samples": 9276807},
            "EOG_ConvertedData/EOG_session2_sub3_reaching_MI.mat": {"element": 5, "variable": "ch3", "valid_samples": 34},
        },
        "doc": "reports/eog_damage_assessment.md",
    },
}
FS = 2500
CHUNK = 16 * 1024 * 1024
FORMAT = "lossless_2500hz_v1"
LOAD_KW = dict(mat_dtype=True, chars_as_strings=False, squeeze_me=False, struct_as_record=True)

INDEX_FIELDS = [
    "canonical_id", "session", "subject", "task", "condition", "source_member", "member_size", "sha256",
    "fs", "n_samples", "duration_s", "n_channels", "dtype", "n_markers", "n_misc_markers",
    "signal_sha256", "status", "reason", "flags", "damaged_channels", "converted_at", "last_rehash_at", "cache_dir",
]
MARKER_COLS = ["source", "index_in_source", "pos_orig", "toe", "class_index", "class_name", "y_colsum"]

log = logging.getLogger("convert_lossless")


class ConvertError(Exception):
    """Malformed or unexpected content -> recording FAILED with this reason."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def canonical_id(session, subject, task, condition):
    return f"sub{int(subject):02d}_ses{int(session)}_{task}_{condition}"


def scalar(arr, what):
    a = np.asarray(arr)
    if a.size != 1:
        raise ConvertError(f"{what}: expected a scalar, got shape {a.shape}")
    return a.reshape(()).item()


def cellstr(cell, what):
    if not (isinstance(cell, np.ndarray) and cell.dtype == object):
        raise ConvertError(f"{what}: expected a cell array")
    out = []
    for el in cell.ravel(order="F"):
        el = np.asarray(el)
        if el.dtype.kind != "U" or (el.ndim == 2 and el.shape[0] > 1):
            raise ConvertError(f"{what}: cell element is not a char row ({el.dtype}, {el.shape})")
        out.append("".join(el.ravel().tolist()))
    return out


def encode_matlab(v, leaves):
    """scipy-loaded MATLAB value -> JSON schema node; arrays go into `leaves` (same scheme as convert_eeg).

    struct: {"k":"struct","shape":..,"fields":[..],"el":[[node per field] per element]}
    cell:   {"k":"cell","shape":..,"el":[node per element]}
    array:  {"k":"array","key":"Lnnnnn"}   (dtype/shape kept by .npy); element order: C order over ndindex.
    """
    if type(v) is not np.ndarray:
        raise ConvertError(f"unsupported MATLAB value type {type(v).__name__}")
    if v.dtype.names is not None:
        names = list(v.dtype.names)
        for f in names:
            if v.dtype[f] != object:
                raise ConvertError(f"unexpected non-object struct field dtype {v.dtype[f]}")
        el = [[encode_matlab(v[idx][f], leaves) for f in names] for idx in np.ndindex(v.shape)]
        return {"k": "struct", "shape": list(v.shape), "fields": names, "el": el}
    if v.dtype == object:
        return {"k": "cell", "shape": list(v.shape), "el": [encode_matlab(v[idx], leaves) for idx in np.ndindex(v.shape)]}
    if v.dtype.kind not in "biufcUS":
        raise ConvertError(f"unsupported leaf dtype {v.dtype}")
    key = f"L{len(leaves):05d}"
    leaves[key] = v
    return {"k": "array", "key": key}


def marker_rows(s, source):
    if s.dtype.names is None or s.shape != (1, 1):
        raise ConvertError(f"{source}: expected a 1x1 struct")
    el = s[0, 0]
    for req in ("pos", "toe", "fs"):
        if req not in s.dtype.names:
            raise ConvertError(f"{source}: missing field '{req}'")
    pos, toe = np.asarray(el["pos"]), np.asarray(el["toe"])
    for nm, a in (("pos", pos), ("toe", toe)):
        if a.ndim != 2 or min(a.shape) > 1:
            raise ConvertError(f"{source}.{nm}: expected a vector, got {a.shape}")
    pos, toe = pos.ravel(), toe.ravel()
    if pos.shape != toe.shape:
        raise ConvertError(f"{source}: pos {pos.shape} and toe {toe.shape} differ")
    if scalar(el["fs"], f"{source}.fs") != FS:
        raise ConvertError(f"{source}.fs != {FS}")
    n = pos.size
    cls_idx = np.full(n, -1, dtype=np.int16)
    cls_name = np.full(n, "", dtype="<U32")
    ysum = np.full(n, np.nan)
    notes = []
    if "y" in s.dtype.names and "className" in s.dtype.names:
        y = np.asarray(el["y"])
        cn = cellstr(el["className"], f"{source}.className")
        if y.ndim == 2 and y.shape == (len(cn), n):
            ysum = y.sum(axis=0).astype(np.float64)
            for j in range(n):
                nz = np.flatnonzero(y[:, j])
                if nz.size == 1 and y[nz[0], j] == 1:
                    cls_idx[j], cls_name[j] = nz[0], cn[nz[0]]
        else:
            notes.append(f"{source}.y shape {y.shape} != className {len(cn)} x {n}")
    tab = {"source": np.full(n, source, dtype="<U8"), "index_in_source": np.arange(n, dtype=np.int64),
           "pos_orig": pos.astype(np.float64), "toe": toe.astype(np.float64), "class_index": cls_idx,
           "class_name": cls_name, "y_colsum": ysum}
    return tab, notes


# ------------------------------------------------------------------------- damaged variables (exception)
def mat_top_elements(raw):
    """Top-level elements of a little-endian Level-5 MAT file: list of (offset, type, nbytes)."""
    if len(raw) < 128 or raw[:6] != b"MATLAB" or raw[126:128] != b"IM":
        raise ConvertError("not a little-endian Level-5 MAT file")
    out, off = [], 128
    while off < len(raw):
        t, nb = struct.unpack("<II", raw[off:off + 8])
        if t >> 16 or off + 8 + nb > len(raw):
            raise ConvertError(f"bad top-level element tag at {off}")
        out.append((off, t, nb))
        off += 8 + nb
    return out


def partial_signal(raw, spec, T):
    """Samples of a damaged int16 (T,1) variable: the first spec['valid_samples'] samples of the zlib output.
    Requires that the element really is damaged (zlib error) and that zlib produced at least that many samples."""
    els = mat_top_elements(raw)
    if spec["element"] >= len(els):
        raise ConvertError(f"damaged element {spec['element']} does not exist")
    off, t, nb = els[spec["element"]]
    if t != 15:
        raise ConvertError(f"element {spec['element']} is not miCOMPRESSED")
    data = raw[off + 8:off + 8 + nb]
    d, out, err, step = zlib.decompressobj(), bytearray(), None, 1 << 16
    for i in range(0, len(data), step):
        try:
            out += d.decompress(data[i:i + step])
        except zlib.error:
            d, out = zlib.decompressobj(), bytearray()
            out += d.decompress(data[:i])
            for j in range(i, min(i + step, len(data))):
                try:
                    out += d.decompress(data[j:j + 1])
                except zlib.error as e:
                    err = f"{e} at compressed byte {j}"
                    break
            if err is None:
                raise ConvertError("zlib error not reproducible byte by byte")
            break
    if err is None:
        raise ConvertError(f"{spec['variable']} decompresses without error: the documented damage is not present")
    # miMATRIX header: tag, array flags, dims, name, data tag
    if struct.unpack("<I", out[:4])[0] != 14:
        raise ConvertError("damaged element: inner tag is not miMATRIX")
    p, sub = 8, []
    for _ in range(3):
        st, snb = struct.unpack("<II", out[p:p + 8])
        if st >> 16:
            sub.append(bytes(out[p + 4:p + 4 + (st >> 16)]))
            p += 8
        else:
            sub.append(bytes(out[p + 8:p + 8 + snb]))
            p += 8 + snb + ((-snb) % 8)
    cls = struct.unpack("<I", sub[0][:4])[0] & 0xFF
    dims = list(struct.unpack(f"<{len(sub[1]) // 4}i", sub[1]))
    name = sub[2].decode("ascii", "replace")
    dtyp, dnb = struct.unpack("<II", out[p:p + 8])
    ds = p + 8
    if name != spec["variable"] or cls != 10 or dims != [T, 1] or dtyp != 3 or dnb != 2 * T:
        raise ConvertError(f"damaged element header: name {name} class {cls} dims {dims} data {dtyp}/{dnb}")
    avail = (len(out) - ds) // 2
    v = spec["valid_samples"]
    if avail < v:
        raise ConvertError(f"zlib produced only {avail} samples before the error, fewer than valid_samples {v}")
    return np.frombuffer(bytes(out[ds:ds + 2 * v]), dtype="<i2").astype(np.int16), err, avail


# ----------------------------------------------------------------------------------- worker
def convert_one(job):
    t0 = time.time()
    stage = Path(job["stage_dir"])
    out = {"status": "FAILED", "reason": "", "flags": ""}
    try:
        out.update(_convert(job, stage))
        out["status"] = "OK"
    except ConvertError as e:
        out["reason"] = f"ConvertError: {e}"
    except Exception as e:  # unexpected -> FAILED with the reason, run continues
        out["reason"] = f"{type(e).__name__}: {e}"
    finally:
        Path(job["tmp_path"]).unlink(missing_ok=True)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _convert(job, stage):
    import scipy.io as sio
    n_ch = job["n_ch"]
    path = job["tmp_path"]
    whos = sio.whosmat(path)
    names = [w[0] for w in whos]
    if len(set(names)) != len(names):
        raise ConvertError("duplicate variable names")
    sigw = {w[0]: w for w in whos if re.fullmatch(r"ch\d+", w[0])}
    expected = [f"ch{i}" for i in range(1, n_ch + 1)]
    if sorted(sigw, key=lambda s: int(s[2:])) != expected:
        raise ConvertError(f"signal variables are not exactly ch1..ch{n_ch}: {sorted(sigw)}")
    if {w[2] for w in sigw.values()} != {"int16"} or len({w[1] for w in sigw.values()}) != 1:
        raise ConvertError(f"signal variables: classes {[w[2] for w in sigw.values()]}, shapes {[w[1] for w in sigw.values()]}")
    shape = sigw["ch1"][1]
    if len(shape) != 2 or shape[1] != 1:
        raise ConvertError(f"signal variable shape {shape}, expected (T, 1)")
    T = int(shape[0])
    other = [n for n in names if n not in sigw]
    for req in ("nfo", "mrk"):
        if req not in other:
            raise ConvertError(f"missing variable '{req}'")

    meta = sio.loadmat(path, variable_names=other, **LOAD_KW)
    if [n for n in other if n not in meta]:
        raise ConvertError("variables listed by whosmat but not loaded")
    nfo = meta["nfo"]
    if nfo.dtype.names is None or nfo.shape != (1, 1):
        raise ConvertError("nfo is not a 1x1 struct")
    for req in ("fs", "T", "resolution", "clab"):
        if req not in nfo.dtype.names:
            raise ConvertError(f"nfo has no field '{req}'")
    if scalar(nfo[0, 0]["fs"], "nfo.fs") != FS:
        raise ConvertError(f"nfo.fs != {FS}")
    if scalar(nfo[0, 0]["T"], "nfo.T") != T:
        raise ConvertError(f"nfo.T != channel length {T}")
    res = np.asarray(nfo[0, 0]["resolution"], dtype=np.float64).ravel()
    if res.size != n_ch or not np.all(np.isfinite(res)) or np.any(res <= 0):
        raise ConvertError(f"nfo.resolution invalid ({res.size} values)")
    clab = cellstr(nfo[0, 0]["clab"], "nfo.clab")
    if len(clab) != n_ch:
        raise ConvertError(f"nfo.clab has {len(clab)} labels, expected {n_ch}")
    flags = []
    extra = [n for n in other if n not in ("nfo", "mrk", "mnt", "dat")]
    if extra:
        flags.append("EXTRA_VARIABLES:" + "|".join(extra))

    # markers
    tabs, mnotes = [], []
    t1, n1 = marker_rows(meta["mrk"], "mrk")
    tabs.append(t1)
    mnotes += n1
    n_misc = 0
    if "misc" in (meta["mrk"].dtype.names or ()):
        t2, n2 = marker_rows(meta["mrk"][0, 0]["misc"], "mrk.misc")
        tabs.append(t2)
        mnotes += n2
        n_misc = t2["pos_orig"].size
    else:
        mnotes.append("mrk has no misc field")
    mtab = {c: np.concatenate([t[c] for t in tabs]) for c in MARKER_COLS}
    oor = int(np.sum((mtab["pos_orig"] < 1) | (mtab["pos_orig"] > T)))
    if oor:
        flags.append(f"MARKERS_OUT_OF_RANGE:{oor}")
    if mnotes:
        flags.append("MARKER_NOTES:" + " | ".join(mnotes))

    # lossless metadata
    leaves = {}
    schema = {
        "format": FORMAT, "loader": "scipy.io.loadmat(" + ", ".join(f"{k}={v}" for k, v in LOAD_KW.items()) + ")",
        "element_order": "C order over numpy.ndindex(shape)",
        "header": {"__version__": str(meta.get("__version__")), "__globals__": [str(g) for g in meta.get("__globals__", [])]},
        "whosmat": [[w[0], list(w[1]), w[2]] for w in whos],
        "signal_variables": {"names": expected, "orig_shape": [T, 1], "orig_class": "int16",
                             "stored_as": "signal.npy column k = ch{k+1}, original int16 values"},
        "variables": {},
    }
    leaves["__header__"] = np.frombuffer(meta["__header__"], dtype=np.uint8).copy()
    for n in other:
        schema["variables"][n] = encode_matlab(meta[n], leaves)
    leaves["__schema__"] = np.array(json.dumps(schema))
    del meta

    # signal: original int16 values, no conversion
    sig = np.empty((T, n_ch), dtype=np.int16)
    dmg = job.get("damaged")
    valid = None
    damaged_info = []
    for c in range(n_ch):
        if dmg and dmg["variable"] == f"ch{c + 1}":
            pre, zerr, avail = partial_signal(Path(path).read_bytes(), dmg, T)
            v = dmg["valid_samples"]
            sig[:v, c] = pre
            sig[v:, c] = SENTINEL
            valid = np.ones((T, n_ch), dtype=bool)
            valid[v:, c] = False
            damaged_info.append({"variable": f"ch{c + 1}", "column": c, "clab": clab[c], "valid_start": 0,
                                 "valid_stop": v, "n_samples": T, "missing_samples": T - v,
                                 "zlib_error": zerr, "zlib_samples_before_error": avail,
                                 "masked_value": SENTINEL, "exception": job["exception_id"],
                                 "evidence": job["exception_doc"]})
            continue
        x = sio.loadmat(path, variable_names=[f"ch{c + 1}"], **LOAD_KW)[f"ch{c + 1}"]
        if x.dtype != np.int16 or x.shape != (T, 1):
            raise ConvertError(f"ch{c + 1}: loaded {x.dtype} {x.shape}")
        sig[:, c] = x[:, 0]
    if dmg and valid is None:
        raise ConvertError(f"documented damaged variable {dmg['variable']} not among the signal variables")
    vmask = valid if valid is not None else np.ones((T, n_ch), dtype=bool)
    if np.any(sig[vmask] == SENTINEL):
        if valid is not None:
            raise ConvertError(f"the sentinel {SENTINEL} occurs in valid data; it would be ambiguous")
        flags.append(f"INT16_MIN_IN_DATA:{int(np.sum(sig == SENTINEL))}")
    if damaged_info:
        flags.append("ACCEPTED_DAMAGE:" + "|".join(f"{x['variable']}({x['clab']}) valid 0-{x['valid_stop']} of {T}"
                                                   for x in damaged_info))

    stage.mkdir(parents=True)
    np.save(stage / "signal.npy", sig, allow_pickle=False)
    if valid is not None:
        np.save(stage / "channel_valid.npy", valid, allow_pickle=False)
    np.savez(stage / "meta.npz", **leaves)
    np.savez(stage / "markers.npz", **mtab)
    with open(stage / "markers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MARKER_COLS)
        for i in range(mtab["pos_orig"].size):
            w.writerow([mtab[c][i].item() for c in MARKER_COLS])
    # immediate read-back of the signal (the full check is done independently in E2)
    rb = np.load(stage / "signal.npy", mmap_mode="r", allow_pickle=False)
    if rb.dtype != sig.dtype or rb.shape != sig.shape or not np.array_equal(rb, sig):
        raise ConvertError("signal.npy read-back differs")
    del rb
    files = {p: sha256_file(stage / p) for p in ("signal.npy", "meta.npz", "markers.npz", "markers.csv")
             + (("channel_valid.npy",) if valid is not None else ())}
    now = dt.datetime.now().isoformat(timespec="seconds")
    row = {"fs": FS, "n_samples": T, "duration_s": T / FS, "n_channels": n_ch, "dtype": "int16",
           "n_markers": int(t1["pos_orig"].size), "n_misc_markers": n_misc, "signal_sha256": files["signal.npy"],
           "flags": ";".join(flags), "converted_at": now, "reason": "",
           "damaged_channels": ";".join(f"{job['mod']}:{x['clab']}:{x['valid_start']}:{x['valid_stop']}"
                                        for x in damaged_info)}
    info = {
        "canonical_id": job["cid"], "modality": job["mod"], "format": FORMAT,
        "source_member": job["member"], "member_size": job["member_size"], "member_sha256": job["sha256"],
        "archive": job["archive"], "converter": "tools/convert_lossless.py", "converter_sha256": job["script_sha256"],
        "converted_at": now, "status": "OK", "row": row,
        "signal": {"file": "signal.npy", "shape": [T, n_ch], "dtype": "int16", "layout": "time x channel",
                   "channel_order": f"column k = ch{{k+1}} = nfo.clab{{k+1}}", "clab": clab,
                   "resolution": res.tolist(),
                   "physical_units_note": "physical = stored * resolution[k]; unit of nfo.resolution (uV by BBCI convention, not stated in the file)",
                   "fs": FS, "sample_index": "row r (0-based) = MATLAB sample r+1; marker pos_orig is 1-based"},
        "markers": {"file": "markers.npz / markers.csv", "columns": MARKER_COLS,
                    "pos_orig": "mrk.pos / mrk.misc.pos as stored (1-based samples at 2500 Hz, MATLAB double)",
                    "class": "class_index/class_name only when the y column has exactly one 1; else -1/''",
                    "lossless_original": "meta.npz variables.mrk", "notes": mnotes},
        "files_sha256": files, "flags": flags,
        "damaged_channels": damaged_info,
        "channel_valid": ("channel_valid.npy: bool (T, n_ch), False = missing (damaged in the archive; stored value "
                          f"{SENTINEL} carries no data)") if valid is not None else "all samples valid (no mask file)",
    }
    with open(stage / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    final = Path(job["final_dir"])
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise ConvertError(f"final directory already exists, not overwritten: {final}")
    os.replace(stage, final)
    return row


# ------------------------------------------------------------------------------------- main
class CheckedGunzip:
    """read() over a gzip stream; records CRC32/ISIZE per member and structural errors instead of raising."""

    def __init__(self, raw):
        self.raw, self.members, self.errors = raw, [], []
        self._buf, self._done = bytearray(), False
        self._gen = self._run()

    def _run(self):
        pend = b""

        def fill(k):
            nonlocal pend
            while len(pend) < k:
                b = self.raw.read(CHUNK)
                if not b:
                    return False
                pend += b
            return True

        while True:
            if not fill(10) or pend[:3] != b"\x1f\x8b\x08":
                rest = pend
                while rest:
                    if rest.count(0) != len(rest):
                        self.errors.append("non-zero data after the last gzip member")
                    rest = self.raw.read(CHUNK)
                return
            flg = pend[3]
            pend = pend[10:]
            if flg & 4:
                fill(2)
                xlen = struct.unpack("<H", pend[:2])[0]
                fill(2 + xlen)
                pend = pend[2 + xlen:]
            for bit in (8, 16):
                if flg & bit:
                    while b"\x00" not in pend:
                        if not fill(len(pend) + 1):
                            self.errors.append("EOF inside the gzip header")
                            return
                    pend = pend[pend.index(b"\x00") + 1:]
            if flg & 2:
                fill(2)
                pend = pend[2:]
            d = zlib.decompressobj(-zlib.MAX_WBITS)
            crc, isz = 0, 0
            while not d.eof:
                if not pend:
                    pend = self.raw.read(CHUNK)
                    if not pend:
                        self.errors.append("truncated deflate stream")
                        return
                try:
                    out = d.decompress(pend, CHUNK)
                except zlib.error as e:
                    self.errors.append(f"deflate error: {e}")
                    return
                pend = d.unused_data if d.eof else d.unconsumed_tail
                if out:
                    crc = zlib.crc32(out, crc)
                    isz += len(out)
                    yield out
            if not fill(8):
                self.errors.append("EOF inside the gzip trailer")
                return
            tcrc, tisz = struct.unpack("<II", pend[:8])
            pend = pend[8:]
            self.members.append({"crc_stored": f"0x{tcrc:08x}", "crc_computed": f"0x{crc:08x}",
                                 "crc_ok": tcrc == crc, "isize_ok": tisz == isz % 2 ** 32})

    def read(self, size=-1):
        while (size < 0 or len(self._buf) < size) and not self._done:
            try:
                self._buf += next(self._gen)
            except StopIteration:
                self._done = True
        size = len(self._buf) if size < 0 else size
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out


class HashingReader:
    def __init__(self, f):
        self.f, self.md5, self.n = f, hashlib.md5(), 0

    def read(self, size=-1):
        b = self.f.read(size)
        self.md5.update(b)
        self.n += len(b)
        return b


def load_inventory(mod):
    with open(ROOT / "inventory" / f"{mod}_archive_members.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["type"] == "file"]
    inv = {}
    for r in rows:
        if not r["parse_status"].startswith("OK"):
            raise SystemExit(f"inventory has unparsed member {r['name']}")
        inv[r["name"]] = {"cid": r["canonical_id"], "size": int(r["size"]), "sha256": r["sha256"],
                          "mat_check": r["mat_check"], "session": int(r["session"]), "subject": int(r["subject"]),
                          "task": r["task"], "condition": r["condition"]}
    cids = [v["cid"] for v in inv.values()]
    if len(inv) != 450 or len(set(cids)) != 450:
        raise SystemExit(f"inventory does not hold exactly 450 unique recordings ({len(inv)}, {len(set(cids))})")
    return inv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", required=True, choices=sorted(MODS))
    ap.add_argument("--limit", type=int, default=0, help="process only the first N file members of the stream")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    a = ap.parse_args()
    mod = a.modality
    cfg = MODS[mod]
    archive = cfg["archive"]
    cache = ROOT / "data" / "cache" / f"{mod}_2500hz"
    index = cache / "index.csv"
    index_copy = ROOT / "inventory" / f"{mod}_cache_index.csv"
    tmp = ROOT / "data" / "tmp" / f"convert_{mod}"

    (ROOT / "logs").mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    lf = ROOT / "logs" / f"convert_{mod}_{ts}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for hd in (logging.FileHandler(lf, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        hd.setFormatter(fmt)
        log.addHandler(hd)
    log.info("convert_lossless start; args=%s; log=%s", vars(a), lf)
    if not archive.exists():
        log.error("archive not found: %s", archive)
        return 2
    archive_size = archive.stat().st_size
    script_sha = sha256_file(Path(__file__))
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "members").mkdir(parents=True)
    (tmp / "stage").mkdir()
    cache.mkdir(parents=True, exist_ok=True)

    inv = load_inventory(mod)
    exc = EXCEPTIONS.get(mod)
    exc_damaged = exc["damaged"] if exc else {}
    if any(v["valid_samples"] is None for v in exc_damaged.values()):
        log.error("documented exception %s has no valid_samples yet (run tools/assess_eog_damage.py first)", exc["id"])
        return 2
    bad_inv = [n for n, v in inv.items() if v["mat_check"] != "OK"]
    if bad_inv:
        log.warning("inventory MAT check failures: %s (only %s are covered by the documented exception; others will be FAILED)",
                    bad_inv, sorted(exc_damaged))

    def cache_dir_for(cid):
        return cache / cid[:5] / cid

    rows = {}
    for name, v in inv.items():
        r = {k: "" for k in INDEX_FIELDS}
        r.update(canonical_id=v["cid"], session=v["session"], subject=v["subject"], task=v["task"],
                 condition=v["condition"], source_member=name, member_size=v["size"], status="PENDING",
                 cache_dir=str(cache_dir_for(v["cid"]).relative_to(cache)))
        d = cache_dir_for(v["cid"])
        if d.exists():
            try:
                info = json.loads((d / "info.json").read_text(encoding="utf-8"))
                missing = [p for p in info["files_sha256"] if not (d / p).exists()]
                if info.get("status") != "OK" or missing or info["source_member"] != name or info.get("format") != FORMAT:
                    raise ValueError(f"status={info.get('status')} missing={missing}")
                r.update({k: info["row"].get(k, "") for k in info["row"]})
                r.update(sha256=info["member_sha256"], status="OK")
            except Exception as e:
                r.update(status="FAILED", reason=f"existing cache directory is invalid ({e}); not overwritten - inspect manually")
        rows[v["cid"]] = r

    def write_index():
        part = tmp / "index.csv.partial"
        with open(part, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            w.writeheader()
            for cid in sorted(rows):
                w.writerow({k: rows[cid].get(k, "") for k in INDEX_FIELDS})
        shutil.copyfile(part, tmp / "index_copy.partial")
        os.replace(part, index)
        os.replace(tmp / "index_copy.partial", index_copy)

    log.info("existing cache: %d OK, %d invalid, %d pending", *(sum(r["status"] == s for r in rows.values())
                                                               for s in ("OK", "FAILED", "PENDING")))
    write_index()

    min_free = a.min_free_gb * 1e9
    pending, unexpected = {}, []
    stop_reason, gz_status, seen = "", "not checked (stream not read to the end)", 0
    gz_crc = None
    t0 = time.time()
    done_count = [0]

    def collect(done):
        for fut in done:
            cid = pending.pop(fut)
            try:
                res = fut.result()
            except Exception as e:
                res = {"status": "FAILED", "reason": f"worker crashed: {type(e).__name__}: {e}", "flags": ""}
            r = rows[cid]
            secs = res.pop("seconds", "")
            r.update({k: v for k, v in res.items() if k in INDEX_FIELDS})
            done_count[0] += 1
            log.info("DONE %s status=%s %s%s (%ss)", cid, r["status"],
                     f"T={r['n_samples']} markers={r['n_markers']}+{r['n_misc_markers']}" if r["status"] == "OK" else "",
                     f" reason={r['reason']}" if r["reason"] else "", secs)
            if r["flags"]:
                log.info("     flags %s: %s", cid, r["flags"])
        write_index()

    ex = ProcessPoolExecutor(max_workers=a.workers)
    md5 = None
    try:
        with open(archive, "rb", buffering=0) as f:
            raw = HashingReader(f)
            gz = CheckedGunzip(raw)
            tf = tarfile.open(fileobj=gz, mode="r|", bufsize=8 * 1024 * 1024)
            reached_end = False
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
                need_convert = r["status"] == "PENDING" or (r["status"] == "FAILED" and not r["reason"].startswith("existing cache directory"))
                src = tf.extractfile(ti)
                hs = hashlib.sha256()
                tmpf = tmp / "members" / Path(ti.name).name
                if need_convert:
                    with open(tmpf, "wb") as o:
                        for b in iter(lambda: src.read(CHUNK), b""):
                            hs.update(b)
                            o.write(b)
                else:
                    for b in iter(lambda: src.read(CHUNK), b""):
                        hs.update(b)
                digest = hs.hexdigest()
                now = dt.datetime.now().isoformat(timespec="seconds")
                if digest != v["sha256"]:
                    tmpf.unlink(missing_ok=True)
                    r.update(status="FAILED", sha256=digest,
                             reason=f"member sha256 {digest} != E0 inventory {v['sha256']}")
                    log.error("%s: %s", cid, r["reason"])
                    write_index()
                elif r["status"] == "OK":
                    if digest == r["sha256"]:
                        r["last_rehash_at"] = now
                        log.info("SKIP %s already OK; member sha256 re-checked: match", cid)
                    else:
                        r.update(status="FAILED", reason=f"member sha256 {digest} != hash at conversion {r['sha256']}")
                        log.error("%s: %s", cid, r["reason"])
                    write_index()
                elif need_convert:
                    r.update(sha256=digest, status="RUNNING", reason="")
                    job = {"cid": cid, "mod": mod, "n_ch": cfg["n_ch"], "member": ti.name, "member_size": ti.size,
                           "sha256": digest, "archive": str(archive), "tmp_path": str(tmpf),
                           "stage_dir": str(tmp / "stage" / cid), "final_dir": str(cache_dir_for(cid)),
                           "script_sha256": script_sha, "damaged": exc_damaged.get(ti.name),
                           "exception_id": exc["id"] if exc else "", "exception_doc": exc["doc"] if exc else ""}
                    pending[ex.submit(convert_one, job)] = cid
                    while len(pending) >= a.workers:
                        collect(wait(pending, return_when=FIRST_COMPLETED)[0])
                else:
                    log.info("%s left as %s: %s", cid, r["status"], r["reason"])
                el = time.time() - t0
                pos = raw.n
                eta = el / pos * (archive_size - pos) if pos else float("nan")
                log.info("[%d/450] %s %s | stream %.2f/%.2f GB | elapsed %.1f min | ETA %.1f min | free %.1f GB",
                         seen, cid, "convert" if need_convert else "hash-only", pos / 1e9, archive_size / 1e9,
                         el / 60, eta / 60, free / 1e9)
            else:
                reached_end = True
            if reached_end and not stop_reason:
                for _ in iter(lambda: gz.read(CHUNK), b""):
                    pass
                rest = f.read()
                raw.md5.update(rest)
                raw.n += len(rest)
                md5 = raw.md5.hexdigest() if raw.n == archive_size else None
                gm = gz.members
                if gz.errors or len(gm) != 1 or not gm[0]["isize_ok"]:
                    gz_status = f"FAILED: structural {gz.errors}, members {gm}"
                elif gm[0]["crc_ok"]:
                    gz_status = "OK (gzip CRC32/ISIZE verified at EOF)"
                else:
                    gz_status = f"CRC MISMATCH: stored {gm[0]['crc_stored']} computed {gm[0]['crc_computed']} (ISIZE OK)"
                gz_crc = (gm[0]["crc_stored"], gm[0]["crc_computed"]) if len(gm) == 1 else None
                log.info("end of archive stream; gzip: %s; archive MD5 %s (expected %s from %s)",
                         gz_status, md5, cfg["md5"], MD5_SOURCE)
        if pending:
            log.info("waiting for %d running conversions", len(pending))
            while pending:
                collect(wait(pending, return_when=FIRST_COMPLETED)[0])
    except KeyboardInterrupt:
        log.error("interrupted; cancelling pending work (completed recordings are kept)")
        ex.shutdown(wait=False, cancel_futures=True)
        for cid in pending.values():
            rows[cid].update(status="PENDING", reason="interrupted")
        write_index()
        return 130
    finally:
        ex.shutdown(wait=True, cancel_futures=True)

    for r in rows.values():
        if r["status"] == "RUNNING":
            r.update(status="FAILED", reason="no result returned")
    write_index()
    shutil.rmtree(tmp / "members", ignore_errors=True)
    shutil.rmtree(tmp / "stage", ignore_errors=True)
    st = {s: sum(r["status"] == s for r in rows.values()) for s in ("OK", "FAILED", "PENDING")}
    log.info("index: %s (written to %s and %s)", st, index, index_copy)
    for r in sorted(rows.values(), key=lambda r: r["canonical_id"]):
        if r["status"] == "FAILED":
            log.error("FAILED %s: %s", r["canonical_id"], r["reason"])
    log.info("OK recordings with flags: %d", sum(1 for r in rows.values() if r["status"] == "OK" and r["flags"]))
    du = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())
    log.info("cache size %.2f GB; free space on D: %.2f GB; elapsed %.1f min", du / 1e9,
             shutil.disk_usage(ROOT).free / 1e9, (time.time() - t0) / 60)
    if stop_reason:
        log.error("stopped early: %s", stop_reason)
        return 3
    archive_ok = True
    if not a.limit:
        archive_ok = gz_status.startswith("OK") and md5 == cfg["md5"]
        log.info("archive check: gzip %s; MD5 %s", gz_status, "MATCH" if md5 == cfg["md5"] else f"MISMATCH ({md5})")
        if not archive_ok and exc:
            dmg_ok = all(rows[inv[n]["cid"]]["status"] == "OK" and rows[inv[n]["cid"]]["damaged_channels"]
                         for n in exc_damaged)
            others_clean = all(not r["damaged_channels"] for r in rows.values() if r["source_member"] not in exc_damaged)
            bad_inv_ok = set(bad_inv) == set(exc_damaged)
            exc_ok = (md5 == exc["served_md5"] and gz_crc == (exc["gzip_crc_stored"], exc["gzip_crc_computed"])
                      and gz_status.startswith("CRC MISMATCH") and dmg_ok and others_clean and bad_inv_ok)
            log.info("documented exception %s: served MD5 %s, gzip CRC %s, damaged recordings converted with mask %s, "
                     "no other damage %s, inventory failures exactly the documented members %s -> %s",
                     exc["id"], md5 == exc["served_md5"], gz_crc == (exc["gzip_crc_stored"], exc["gzip_crc_computed"]),
                     dmg_ok, others_clean, bad_inv_ok, "ARCHIVE ACCEPTED UNDER THE DOCUMENTED EXCEPTION" if exc_ok else "NOT ACCEPTED")
            archive_ok = exc_ok
    if st["FAILED"] or unexpected or not archive_ok:
        return 1
    if not a.limit and st["PENDING"]:
        log.error("%d recordings still PENDING after a full pass", st["PENDING"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
