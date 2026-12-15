"""Phase E2: independent verification of the lossless EMG/EOG cache (does not import the converter).

Re-streams the archive (raw file -> own gzip reader GzipNoRaise -> tarfile "r|", MD5 of the archive file, gzip
stream read to EOF so its CRC32/ISIZE is checked and recorded) and checks every recording:
 1. full 450 grid present in the index, all status OK; every cache file loadable with allow_pickle=False;
    file hashes equal info.json; member SHA-256 equal to the index, info.json and the E0 inventory.
 2. signal.npy: dtype int16, shape (T, n_ch), column k exactly equal (np.array_equal) to MAT variable ch{k+1}
    (int16, (T, 1)); the MAT file holds exactly ch1..ch{n_ch} as signal variables.
 3. meta.npz: every non-signal variable decoded (own decoder) and compared with the original, element by
    element: same container kind, struct field names/order, shapes, dtype (dtype.str) and identical bytes;
    header text, whosmat and the variable list equal; no unused leaves. markers.npz pos/toe equal mrk.
    Original side: scipy.io.loadmat(mat_dtype=True, chars_as_strings=False, squeeze_me=False,
    struct_as_record=True), the same convention as the cache.
 4. cross-modal: n_samples equal to the EEG original's T (EEG index n_samples_orig; EEG cache length must be
    ceil(T/10)); the whole mrk struct identical to the EEG recording's original mrk (EEG meta.npz); all
    trials.csv cue_sample_orig present in mrk.pos; informational: same comparison with the other modality's
    cache if it exists.
Outputs: reports/verify_{mod}_cache.csv, reports/verify_{mod}_cache_summary.md, logs/verify_{mod}_<ts>.log.
Documented exception (EOG only; user decision 2026-12-14; evidence reports/eog_damage_assessment.md): the archive
is accepted with exactly the served MD5 and gzip CRC pair below, and only the two listed variables may be damaged.
For those, only the stored valid prefix is checked (bit for bit against this script's own partial zlib decode),
plus: masked part = sentinel only, channel_valid.npy exact, index/info entries exact. Everything else bit for bit.
Final line: "{MOD} VERIFY PASSED 450/450" or "{MOD} VERIFY FAILED n/450 <ids>".

Usage: .venv\\Scripts\\python.exe -I -u tools\\verify_lossless.py --modality emg [--limit N] [--workers 3]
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
import struct
import sys
import tarfile
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {"emg": ROOT / "data" / "archive" / "EMG_ConvertedData.tar.gz",
            "eog": ROOT / "data" / "archive" / "EOG_ConvertedData.tar.gz"}
NCH = {"emg": 7, "eog": 4}
CHUNK = 16 * 1024 * 1024
EEG_CACHE = ROOT / "data" / "cache" / "eeg_250hz"
EXPECTED_FILES = {"signal.npy", "meta.npz", "markers.npz", "markers.csv", "info.json"}
LOAD_KW = dict(mat_dtype=True, chars_as_strings=False, squeeze_me=False, struct_as_record=True)
CHECKS = ["c1_files", "c1_hashes", "c2_signal", "c3_meta", "c3_markers", "c4_eeg_T", "c4_eeg_mrk", "c4_trial_cues"]
SENTINEL = -32768
EXCEPTIONS = {  # own copy of the documented exception (must agree with the converter's; checked via the cache)
    "eog": {"id": "EOG-GIGADB-SERVED-2026-12-14", "served_md5": "e9f39854a968dbb96723c731fc4ff3ee",
            "gzip_crc": ("0x8155fba5", "0x138b71c0"),
            "damaged": {"EOG_ConvertedData/EOG_session1_sub3_reaching_MI.mat": {"element": 3, "variable": "ch1", "valid_samples": 9276807},
                        "EOG_ConvertedData/EOG_session2_sub3_reaching_MI.mat": {"element": 5, "variable": "ch3", "valid_samples": 34}}},
}
log = logging.getLogger("verify_lossless")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def get_md5(mod):
    for line in (ROOT / "inventory" / "gigadb_100788.md5").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == f"./{mod.upper()}_ConvertedData.tar.gz":
            return parts[0]
    raise SystemExit("published MD5 not found")


class GzipNoRaise:
    """gzip reader for the verifier: CRC32/ISIZE recorded per member, structural errors recorded, never raises."""

    def __init__(self, raw):
        self.raw, self.members, self.errors, self.buf, self.done = raw, [], [], bytearray(), False
        self.gen = self._members()

    def _members(self):
        data = b""
        while True:
            while len(data) < 10:
                b = self.raw.read(CHUNK)
                if not b:
                    break
                data += b
            if data[:3] != b"\x1f\x8b\x08":
                tail = data
                while tail:
                    if any(tail):
                        self.errors.append("trailing non-zero data")
                    tail = self.raw.read(CHUNK)
                return
            flg, data = data[3], data[10:]
            if flg & 0x1E:
                self.errors.append(f"unsupported gzip header flags {flg:#x}")
                return
            dec, crc, n = zlib.decompressobj(-15), 0, 0
            while not dec.eof:
                if not data:
                    data = self.raw.read(CHUNK)
                    if not data:
                        self.errors.append("truncated")
                        return
                try:
                    o = dec.decompress(data, CHUNK)
                except zlib.error as e:
                    self.errors.append(f"deflate: {e}")
                    return
                data = dec.unused_data if dec.eof else dec.unconsumed_tail
                if o:
                    crc, n = zlib.crc32(o, crc), n + len(o)
                    yield o
            while len(data) < 8:
                b = self.raw.read(CHUNK)
                if not b:
                    self.errors.append("truncated trailer")
                    return
                data += b
            sc, si = struct.unpack("<II", data[:8])
            data = data[8:]
            self.members.append({"crc": (f"0x{sc:08x}", f"0x{crc:08x}"), "isize_ok": si == n % 2 ** 32})

    def read(self, k=-1):
        while (k < 0 or len(self.buf) < k) and not self.done:
            try:
                self.buf += next(self.gen)
            except StopIteration:
                self.done = True
        k = len(self.buf) if k < 0 else k
        o = bytes(self.buf[:k])
        del self.buf[:k]
        return o


def damaged_prefix(path, element, T, name):
    """Own partial decode: longest error-free input prefix found by bisection; returns (samples, n_available)."""
    raw = Path(path).read_bytes()
    off, k = 128, 0
    while k < element:
        off += 8 + struct.unpack("<I", raw[off + 4:off + 8])[0]
        k += 1
    typ, nb = struct.unpack("<II", raw[off:off + 8])
    if typ != 15:
        raise ValueError("damaged element is not compressed")
    comp = raw[off + 8:off + 8 + nb]

    def attempt(m):
        dd = zlib.decompressobj()
        try:
            return dd.decompress(comp[:m])
        except zlib.error:
            return None
    full = attempt(len(comp))
    if full is not None:
        raise ValueError("element decompresses without error: documented damage absent")
    lo, hi = 0, len(comp)  # attempt(lo) succeeds, attempt(hi) fails
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if attempt(mid) is None:
            hi = mid
        else:
            lo = mid
    out = attempt(lo)
    hdr = np.frombuffer(out[:64], dtype="<u4")
    if hdr[0] != 14 or hdr[2] != 6 or (hdr[4] & 0xFF) != 10 or hdr[6] != 5 or tuple(hdr[8:10]) != (T, 1):
        raise ValueError(f"unexpected header words {hdr[:10].tolist()}")
    nm = hdr[10]
    if nm >> 16:  # small data element name
        nlen, pname = nm >> 16, 11 * 4
        vname, pdata = out[pname:pname + nlen].decode(), 12 * 4
    else:
        nlen = int(hdr[11])
        vname = out[48:48 + nlen].decode()
        pdata = 48 + nlen + (-nlen) % 8
    dt_, dn = struct.unpack("<II", out[pdata:pdata + 8])
    if vname != name or dt_ != 3 or dn != 2 * T:
        raise ValueError(f"header name {vname} data {dt_}/{dn}")
    ds = pdata + 8
    n_av = (len(out) - ds) // 2
    return np.frombuffer(out[ds:ds + 2 * n_av], dtype="<i2"), n_av


def rebuild(node, z, used):
    k = node["k"]
    if k == "array":
        used.add(node["key"])
        return z[node["key"]]
    if k == "cell":
        out = np.empty(tuple(node["shape"]), dtype=object)
        idxs = list(np.ndindex(out.shape))
        if len(idxs) != len(node["el"]):
            raise ValueError("cell element count mismatch")
        for idx, e in zip(idxs, node["el"]):
            out[idx] = rebuild(e, z, used)
        return out
    if k == "struct":
        out = np.empty(tuple(node["shape"]), dtype=[(f, object) for f in node["fields"]])
        idxs = list(np.ndindex(out.shape))
        if len(idxs) != len(node["el"]):
            raise ValueError("struct element count mismatch")
        for idx, el in zip(idxs, node["el"]):
            for f, e in zip(node["fields"], el):
                out[idx][f] = rebuild(e, z, used)
        return out
    raise ValueError(f"unknown node kind {k}")


def same(a, b, path, out):
    """Strict equality: kind, field names/order, shape, dtype.str, bytes. Appends differences to out."""
    if len(out) > 20:
        return
    if type(a) is not np.ndarray or type(b) is not np.ndarray:
        out.append(f"{path}: types {type(a).__name__}/{type(b).__name__}")
        return
    if a.shape != b.shape:
        out.append(f"{path}: shape {a.shape} vs {b.shape}")
        return
    if (a.dtype.names is not None) or (b.dtype.names is not None):
        if a.dtype.names != b.dtype.names:
            out.append(f"{path}: fields {a.dtype.names} vs {b.dtype.names}")
            return
        for idx in np.ndindex(a.shape):
            for f in a.dtype.names:
                same(a[idx][f], b[idx][f], f"{path}{list(idx)}.{f}", out)
        return
    if a.dtype == object or b.dtype == object:
        if a.dtype != b.dtype:
            out.append(f"{path}: cell vs {b.dtype}")
            return
        for idx in np.ndindex(a.shape):
            same(a[idx], b[idx], f"{path}{{{list(idx)}}}", out)
        return
    if a.dtype.str != b.dtype.str:
        out.append(f"{path}: dtype {a.dtype.str} vs {b.dtype.str}")
    elif a.tobytes() != b.tobytes():
        out.append(f"{path}: values differ")


def load_eeg(cid):
    d = EEG_CACHE / cid[:5] / cid
    with np.load(d / "meta.npz", allow_pickle=False) as z:
        sch = json.loads(str(z["__schema__"]))
        mrk = rebuild(sch["variables"]["mrk"], z, set())
    n_cache = np.load(d / "signal.npy", mmap_mode="r", allow_pickle=False).shape[0]
    return mrk, n_cache


def load_other(mod, cid):
    d = ROOT / "data" / "cache" / f"{mod}_2500hz" / cid[:5] / cid
    if not (d / "meta.npz").exists():
        return None
    with np.load(d / "meta.npz", allow_pickle=False) as z:
        sch = json.loads(str(z["__schema__"]))
        return rebuild(sch["variables"]["mrk"], z, set())


# --------------------------------------------------------------------------------- worker
def verify_one(job):
    t0 = time.time()
    res = {c: False for c in CHECKS}
    res.update(details="", cross_detail="", n_samples="", eeg_T="", seconds=0)
    det, cross = [], []
    try:
        _verify(job, res, det, cross)
    except Exception as e:
        det.append(f"exception {type(e).__name__}: {e}")
    finally:
        Path(job["tmp_path"]).unlink(missing_ok=True)
    res["details"] = " | ".join(det)[:3000]
    res["cross_detail"] = " | ".join(cross)[:3000]
    res["seconds"] = round(time.time() - t0, 1)
    return res


def _verify(job, res, det, cross):
    import scipy.io as sio
    d = Path(job["cache_dir"])
    n_ch = job["n_ch"]
    # ---- 1: files, loadability, hashes
    files = {p.name for p in d.iterdir()}
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    dmg = job.get("damaged")
    want_files = EXPECTED_FILES | ({"channel_valid.npy"} if dmg else set())
    ok1 = files == want_files and info.get("status") == "OK" and job["index_status"] == "OK"
    if not ok1:
        det.append(f"files {sorted(files)} info.status {info.get('status')} index.status {job['index_status']}")
    sig = np.load(d / "signal.npy", allow_pickle=False)
    mz = np.load(d / "meta.npz", allow_pickle=False)
    kz = np.load(d / "markers.npz", allow_pickle=False)
    meta = {k: mz[k] for k in mz.files}
    mk = {k: kz[k] for k in kz.files}
    mz.close()
    kz.close()
    with open(d / "markers.csv", newline="", encoding="utf-8") as f:
        n_csv = sum(1 for _ in csv.DictReader(f))
    res["c1_files"] = ok1
    hashes_ok = True
    for p, h in info["files_sha256"].items():
        if sha256_file(d / p) != h:
            hashes_ok = False
            det.append(f"{p} sha256 differs from info.json")
    for what, h in (("index", job["index_sha256"]), ("info.json", info.get("member_sha256")),
                    ("E0 inventory", job["inv_sha256"])):
        if job["member_sha256"] != h:
            hashes_ok = False
            det.append(f"member sha256 {job['member_sha256']} != {what} {h}")
    if info["files_sha256"].get("signal.npy") != job["index_signal_sha256"]:
        hashes_ok = False
        det.append("signal.npy sha256 != index signal_sha256")
    res["c1_hashes"] = hashes_ok

    # ---- original
    path = job["tmp_path"]
    whos = sio.whosmat(path)
    names = [w[0] for w in whos]
    if dmg:  # everything except the documented damaged variable through scipy; that one through damaged_prefix
        orig = sio.loadmat(path, variable_names=[n for n in names if n != dmg["variable"]], **LOAD_KW)
    else:
        orig = sio.loadmat(path, **LOAD_KW)
    sigvars = [n for n in names if re.fullmatch(r"ch\d+", n)]
    other = [n for n in names if n not in sigvars]

    # ---- 2: signal
    ok2 = sorted(sigvars, key=lambda s: int(s[2:])) == [f"ch{i}" for i in range(1, n_ch + 1)]
    if not ok2:
        det.append(f"signal variables {sigvars}")
    T = int(orig["ch1"].shape[0]) if "ch1" in orig else int(orig["ch2"].shape[0]) if "ch2" in orig else -1
    res["n_samples"] = T
    if sig.dtype != np.int16 or sig.shape != (T, n_ch):
        ok2 = False
        det.append(f"signal.npy {sig.dtype} {sig.shape} vs int16 {(T, n_ch)}")
    else:
        for k in range(n_ch):
            if dmg and dmg["variable"] == f"ch{k + 1}":
                v = dmg["valid_samples"]
                # channel labels from the original nfo (not from the cache); must equal info.json's
                clab_orig = ["".join(np.asarray(c).ravel().tolist()) for c in orig["nfo"][0, 0]["clab"].ravel()]
                if clab_orig != list(job["clab"]):
                    ok2 = False
                    det.append(f"info.json clab {job['clab']} != original nfo.clab {clab_orig}")
                job = dict(job, clab=clab_orig)
                pre, n_av = damaged_prefix(path, dmg["element"], T, dmg["variable"])
                okd = n_av >= v and np.array_equal(sig[:v, k], pre[:v]) and bool(np.all(sig[v:, k] == SENTINEL))
                mask = np.load(d / "channel_valid.npy", allow_pickle=False)
                want = np.ones((T, n_ch), dtype=bool)
                want[v:, k] = False
                okm = mask.dtype == np.bool_ and mask.shape == (T, n_ch) and np.array_equal(mask, want)
                di = info.get("damaged_channels") or []
                oki = (len(di) == 1 and di[0]["variable"] == dmg["variable"] and di[0]["valid_start"] == 0
                       and di[0]["valid_stop"] == v and di[0]["clab"] == job["clab"][k])
                want_idx = f"{job['mod']}:{job['clab'][k]}:0:{v}"
                okx = job["index_damaged"] == want_idx and info["row"].get("damaged_channels") == want_idx
                ok_others_valid = not np.any(np.delete(sig, k, axis=1) == SENTINEL) and not np.any(sig[:v, k] == SENTINEL)
                res["damaged_check"] = (f"{dmg['variable']}: own decode {n_av} samples before the zlib error, stored valid "
                                        f"{v}: prefix equal {bool(np.array_equal(sig[:v, k], pre[:v]))}, masked part sentinel "
                                        f"only {bool(np.all(sig[v:, k] == SENTINEL))}, mask exact {okm}, info {oki}, index {okx}")
                if not (okd and okm and oki and okx and ok_others_valid):
                    ok2 = False
                    det.append("damaged channel check failed: " + res["damaged_check"])
                continue
            x = orig.get(f"ch{k + 1}")
            if x is None or x.dtype != np.int16 or x.shape != (T, 1) or not np.array_equal(sig[:, k], x[:, 0]):
                ok2 = False
                det.append(f"column {k} != ch{k + 1}")
        if not dmg and (info.get("damaged_channels") or job["index_damaged"] or (d / "channel_valid.npy").exists()):
            ok2 = False
            det.append("damage entries present on a recording without documented damage")
    if str(T) != str(job["index_n_samples"]) or job["index_dtype"] != "int16" or str(n_ch) != str(job["index_n_channels"]):
        ok2 = False
        det.append(f"index n_samples/dtype/n_channels {job['index_n_samples']}/{job['index_dtype']}/{job['index_n_channels']}")
    res["c2_signal"] = ok2
    del sig

    # ---- 3: meta
    ok3 = True
    sch = json.loads(str(meta["__schema__"]))
    if bytes(meta["__header__"].tobytes()) != orig["__header__"]:
        ok3 = False
        det.append("__header__ differs")
    if sch["whosmat"] != [[w[0], list(w[1]), w[2]] for w in whos]:
        ok3 = False
        det.append("whosmat differs")
    if sch["header"]["__version__"] != str(orig["__version__"]) or sch["header"]["__globals__"] != [str(g) for g in orig["__globals__"]]:
        ok3 = False
        det.append("__version__/__globals__ differ")
    if sorted(sch["variables"]) != sorted(other):
        ok3 = False
        det.append(f"variables {sorted(sch['variables'])} vs {sorted(other)}")
    used = set()
    diffs = []
    for n in other:
        if n in sch["variables"]:
            same(rebuild(sch["variables"][n], meta, used), orig[n], n, diffs)
    unused = set(meta) - used - {"__schema__", "__header__"}
    if unused:
        ok3 = False
        det.append(f"unused leaves {sorted(unused)[:5]}")
    if diffs:
        ok3 = False
        det.append("meta: " + "; ".join(diffs))
    res["c3_meta"] = ok3
    # markers table
    ok3m = True
    el = orig["mrk"][0, 0]
    sel = mk["source"] == "mrk"
    if not (np.array_equal(mk["pos_orig"][sel], np.asarray(el["pos"]).ravel())
            and np.array_equal(mk["toe"][sel], np.asarray(el["toe"]).ravel())):
        ok3m = False
        det.append("markers.npz mrk pos/toe differ")
    if "misc" in orig["mrk"].dtype.names:
        mi = el["misc"][0, 0]
        sm = mk["source"] == "mrk.misc"
        if not (np.array_equal(mk["pos_orig"][sm], np.asarray(mi["pos"]).ravel())
                and np.array_equal(mk["toe"][sm], np.asarray(mi["toe"]).ravel())):
            ok3m = False
            det.append("markers.npz misc pos/toe differ")
    if n_csv != mk["pos_orig"].size or str(int(sel.sum())) != str(job["index_n_markers"]):
        ok3m = False
        det.append(f"markers.csv rows {n_csv} / index n_markers {job['index_n_markers']}")
    res["c3_markers"] = ok3m

    # ---- 4: cross-modal
    eT = int(job["eeg_T"])
    res["eeg_T"] = eT
    emrk, n_cache = load_eeg(job["cid"])
    res["c4_eeg_T"] = (T == eT) and (n_cache == math.ceil(eT / 10))
    if not res["c4_eeg_T"]:
        cross.append(f"n_samples {T} vs EEG T {eT} (EEG cache len {n_cache}, 10x = {10 * n_cache})")
    md = []
    same(orig["mrk"], emrk, "mrk", md)
    res["c4_eeg_mrk"] = not md
    if md:
        cross.append("mrk vs EEG: " + "; ".join(md))
    pos = set(np.asarray(el["pos"]).ravel().tolist())
    missing = [c for c in job["cues"] if float(c) not in pos]
    res["c4_trial_cues"] = len(job["cues"]) > 0 and not missing
    if not res["c4_trial_cues"]:
        cross.append(f"{len(missing)}/{len(job['cues'])} trials.csv cues not in mrk.pos")
    om = load_other(job["other_mod"], job["cid"])
    if om is None:
        res["other_mod_mrk"] = "n/a"
    else:
        od = []
        same(orig["mrk"], om, "mrk", od)
        res["other_mod_mrk"] = "identical" if not od else "DIFFERS: " + "; ".join(od)[:500]


# ----------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", required=True, choices=sorted(ARCHIVES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    mod = a.modality
    MOD = mod.upper()
    other_mod = "eog" if mod == "emg" else "emg"
    archive = ARCHIVES[mod]
    cache = ROOT / "data" / "cache" / f"{mod}_2500hz"
    tmp = ROOT / "data" / "tmp" / f"verify_{mod}"
    out_csv = ROOT / "reports" / f"verify_{mod}_cache.csv"
    out_md = ROOT / "reports" / f"verify_{mod}_cache_summary.md"

    (ROOT / "logs").mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    lf = ROOT / "logs" / f"verify_{mod}_{ts}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for hd in (logging.FileHandler(lf, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        hd.setFormatter(fmt)
        log.addHandler(hd)
    log.info("verify_lossless start; args=%s; log=%s", vars(a), lf)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    with open(cache / "index.csv", newline="", encoding="utf-8") as f:
        index = {r["canonical_id"]: r for r in csv.DictReader(f)}
    by_member = {r["source_member"]: r for r in index.values()}
    with open(ROOT / "inventory" / f"{mod}_archive_members.csv", newline="", encoding="utf-8") as f:
        inv = {r["name"]: r for r in csv.DictReader(f) if r["type"] == "file"}
    with open(EEG_CACHE / "index.csv", newline="", encoding="utf-8") as f:
        eeg = {r["canonical_id"]: r for r in csv.DictReader(f)}
    cues = {}
    with open(EEG_CACHE / "trials.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cues.setdefault(r["recording_id"], []).append(int(r["cue_sample_orig"]))
    expected = {f"sub{n:02d}_ses{s}_{t}_{c}" for s in (1, 2, 3) for n in range(1, 26)
                for t in ("reaching", "multigrasp", "twist") for c in ("realMove", "MI")}
    grid_problems = []
    if a.limit:
        log.info("--limit: grid/index completeness and archive MD5 are not checked")
    elif set(index) != expected:
        grid_problems.append(f"index ids != grid: missing {sorted(expected - set(index))[:10]}, extra {sorted(set(index) - expected)[:10]}")
    not_ok = sorted(c for c, r in index.items() if r["status"] != "OK")
    if not_ok and not a.limit:
        grid_problems.append(f"index rows not OK: {not_ok}")

    results = {}
    pending = {}
    seen = 0
    t0 = time.time()
    size = archive.stat().st_size
    gz_status, md5, gz_crc = "not checked (stream not read to the end)", None, None
    exc = EXCEPTIONS.get(mod)
    exc_dmg = exc["damaged"] if exc else {}
    if any(v["valid_samples"] is None for v in exc_dmg.values()):
        log.error("documented exception has no valid_samples yet")
        return 2
    published = get_md5(mod)

    def collect(done):
        for fut in done:
            cid = pending.pop(fut)
            try:
                r = fut.result()
            except Exception as e:
                r = {c: False for c in CHECKS}
                r.update(details=f"worker crashed: {e}", cross_detail="", seconds=0)
            results[cid].update(r)
            okk = all(r[c] for c in CHECKS)
            log.info("%s %s %s%s (%ss)", "PASS" if okk else "FAIL", cid,
                     "" if okk else " ".join(c for c in CHECKS if not r[c]),
                     (" | " + r["details"] + " " + r["cross_detail"]) if not okk else "", r["seconds"])

    ex = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with open(archive, "rb", buffering=0) as f:
            class HR:
                def __init__(s):
                    s.m, s.n = hashlib.md5(), 0

                def read(s, k=-1):
                    b = f.read(k)
                    s.m.update(b)
                    s.n += len(b)
                    return b
            raw = HR()
            gz = GzipNoRaise(raw)
            tf = tarfile.open(fileobj=gz, mode="r|", bufsize=8 * 1024 * 1024)
            end = False
            for ti in tf:
                if not ti.isfile():
                    continue
                seen += 1
                if a.limit and seen > a.limit:
                    break
                row = by_member.get(ti.name)
                h = hashlib.sha256()
                tmpf = tmp / Path(ti.name).name
                src = tf.extractfile(ti)
                with open(tmpf, "wb") as o:
                    for b in iter(lambda: src.read(CHUNK), b""):
                        h.update(b)
                        o.write(b)
                if row is None:
                    log.error("member %s not in the cache index", ti.name)
                    grid_problems.append(f"member not in index: {ti.name}")
                    tmpf.unlink()
                    continue
                cid = row["canonical_id"]
                results[cid] = {"canonical_id": cid, "source_member": ti.name, "member_sha256": h.hexdigest()}
                if cid not in eeg:
                    results[cid].update({c: False for c in CHECKS}, details="no EEG index row", cross_detail="")
                    tmpf.unlink()
                    continue
                job = {"cid": cid, "n_ch": NCH[mod], "tmp_path": str(tmpf), "cache_dir": str(cache / row["cache_dir"]),
                       "member_sha256": h.hexdigest(), "index_sha256": row["sha256"],
                       "inv_sha256": inv.get(ti.name, {}).get("sha256"), "index_status": row["status"],
                       "index_signal_sha256": row["signal_sha256"], "index_n_samples": row["n_samples"],
                       "index_dtype": row["dtype"], "index_n_channels": row["n_channels"],
                       "index_n_markers": row["n_markers"], "eeg_T": eeg[cid]["n_samples_orig"],
                       "cues": cues.get(cid, []), "other_mod": other_mod, "mod": mod,
                       "damaged": exc_dmg.get(ti.name), "index_damaged": row.get("damaged_channels", ""),
                       "clab": json.loads((cache / row["cache_dir"] / "info.json").read_text(encoding="utf-8"))["signal"]["clab"]}
                pending[ex.submit(verify_one, job)] = cid
                while len(pending) >= a.workers:
                    collect(wait(pending, return_when=FIRST_COMPLETED)[0])
                el = time.time() - t0
                log.info("[%d/450] %s | stream %.2f/%.2f GB | elapsed %.1f min | ETA %.1f min", seen, cid,
                         raw.n / 1e9, size / 1e9, el / 60, el / raw.n * (size - raw.n) / 60)
            else:
                end = True
            if end:
                for _ in iter(lambda: gz.read(CHUNK), b""):
                    pass
                raw.m.update(f.read())
                md5 = raw.m.hexdigest()
                gm = gz.members
                if gz.errors or len(gm) != 1 or not gm[0]["isize_ok"]:
                    gz_status = f"FAILED: structural {gz.errors} members {gm}"
                elif gm[0]["crc"][0] == gm[0]["crc"][1]:
                    gz_status = "OK (gzip CRC32/ISIZE verified at EOF)"
                else:
                    gz_status = f"CRC MISMATCH: stored {gm[0]['crc'][0]} computed {gm[0]['crc'][1]} (ISIZE OK)"
                    gz_crc = gm[0]["crc"]
        while pending:
            collect(wait(pending, return_when=FIRST_COMPLETED)[0])
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(tmp, ignore_errors=True)

    scope = sorted(results) if a.limit else sorted(expected)
    fields = ["canonical_id", "source_member", "status"] + CHECKS + ["damaged_check", "other_mod_mrk", "n_samples", "eeg_T",
                                                                      "member_sha256", "details", "cross_detail", "seconds"]
    failed, cross_bad = [], []
    rows = []
    for cid in scope:
        r = results.get(cid, {"canonical_id": cid, "details": "not seen in the archive stream"})
        lossless_ok = all(r.get(c) for c in CHECKS[:5])
        cross_ok = all(r.get(c) for c in CHECKS[5:])
        st = "PASS" if lossless_ok and cross_ok else "FAIL"
        if st == "FAIL":
            failed.append(cid)
        if not cross_ok:
            cross_bad.append((cid, r.get("cross_detail", "")))
        rows.append({k: r.get(k, "") for k in fields} | {"status": st})
    part = out_csv.with_name(out_csv.name + ".partial")
    with open(part, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(part, out_csv)

    n = len(scope)
    archive_ok = a.limit or (gz_status.startswith("OK") and md5 == published)
    exc_line = "not applicable"
    if not archive_ok and exc:
        dmg_ids = [by_member[m]["canonical_id"] for m in exc_dmg if m in by_member]
        dmg_pass = len(dmg_ids) == len(exc_dmg) and all(c not in failed and results.get(c, {}).get("damaged_check") for c in dmg_ids)
        no_other = all(not r.get("damaged_channels") for m, r in by_member.items() if m not in exc_dmg)
        archive_ok = (md5 == exc["served_md5"] and gz_crc == exc["gzip_crc"] and gz_status.startswith("CRC MISMATCH")
                      and dmg_pass and no_other)
        exc_line = (f"{exc['id']}: served MD5 {md5 == exc['served_md5']}, gzip CRC pair {gz_crc == exc['gzip_crc']}, "
                    f"documented damaged recordings pass the partial check {dmg_pass}, no other damage entries {no_other} -> "
                    f"{'ARCHIVE ACCEPTED UNDER THE DOCUMENTED EXCEPTION' if archive_ok else 'NOT ACCEPTED'}")
    passed = not failed and not grid_problems and archive_ok
    other_cmp = {}
    for r in rows:
        other_cmp.setdefault(r["other_mod_mrk"].split(":")[0] if r["other_mod_mrk"] else "", []).append(r["canonical_id"])
    lines = [
        f"# {MOD} lossless cache verification",
        "",
        f"- Run: {dt.datetime.now().isoformat(timespec='seconds')} ({'--limit ' + str(a.limit) if a.limit else 'full'}); "
        f"elapsed {(time.time() - t0) / 60:.1f} min; tools/verify_lossless.py (independent of the converter)",
        f"- Archive: gzip {gz_status}; MD5 {md5} vs published {published}: "
        f"{'MATCH' if md5 == published else ('not checked (--limit)' if a.limit else 'MISMATCH')}",
        f"- Grid/index: {'not checked (--limit)' if a.limit else ('450 ids, all OK' if not grid_problems else '; '.join(grid_problems))}",
        f"- Documented exception: {exc_line}",
    ] + [f"  - {cid}: {results.get(cid, {}).get('damaged_check', '')}" for cid in sorted(
        by_member[m]["canonical_id"] for m in exc_dmg if m in by_member)] + [
        "- Checks per recording: " + ", ".join(CHECKS),
    ]
    for c in CHECKS:
        bad = [r["canonical_id"] for r in rows if not r[c] or r[c] == "False"]
        lines.append(f"  - {c}: {n - len(bad)}/{n} pass" + (f"; fail: {bad}" if bad else ""))
    lines += [f"- Same mrk in the other modality's cache ({other_mod.upper()}): "
              + "; ".join(f"{k or 'n/a'}: {len(v)}" for k, v in other_cmp.items())]
    lines += ["", "## Cross-modal disagreements (EEG vs " + MOD + ")", ""]
    lines += [f"- {cid}: {d}" for cid, d in cross_bad] or ["- none"]
    diff_other = [(r["canonical_id"], r["other_mod_mrk"]) for r in rows if r["other_mod_mrk"].startswith("DIFFERS")]
    lines += ["", f"## {MOD} vs {other_mod.upper()} mrk disagreements", ""]
    lines += [f"- {c}: {d}" for c, d in diff_other] or ["- none (or other cache not present)"]
    final = (f"{MOD} VERIFY PASSED {n}/{n}" if passed else
             f"{MOD} VERIFY FAILED {len(failed)}/{n} {failed}" + (f" (archive/grid problems: {gz_status}; md5 {md5}; {grid_problems})"
                                                               if (grid_problems or not archive_ok) else ""))
    lines += ["", final]
    part = out_md.with_name(out_md.name + ".partial")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(part, out_md)
    for ln in lines:
        log.info(ln)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
