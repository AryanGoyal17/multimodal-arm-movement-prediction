"""Phase E0.3-E0.5: inspect extracted EMG/EOG members (data/tmp/inspect_{emg,eog}), compare them with
the EEG cache / EEG reference originals for the same recording id, and measure the EMG spectrum.

Read-only with respect to the cache, the trial table and the archives.
Usage: .venv\\Scripts\\python.exe -I -u tools\\inspect_emg_eog_members.py > logs\\inspect_emg_eog.log
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.signal as ss

ROOT = Path(__file__).resolve().parents[1]
EEG_CACHE = ROOT / "data" / "cache" / "eeg_250hz"
REFRAW = ROOT / "data" / "reference_raw"
TRIALS = EEG_CACHE / "trials.csv"
LOAD_KW = dict(mat_dtype=True, chars_as_strings=False, squeeze_me=False, struct_as_record=True)
TYPO_CANDIDATES = {"EMG_session2_sub2_twist_reaMove.mat": "sub02_ses2_twist_realMove",
                   "EOG_session2_sub2_twist_reaMove.mat": "sub02_ses2_twist_realMove"}
NAME_RE = re.compile(r"^(EMG|EOG)_session(\d+)_sub(\d+)_(reaching|multigrasp|twist)_(realMove|MI)\.mat$")


def mat_version(path):
    with open(path, "rb") as f:
        head = f.read(128)
    if head[:8] == b"\x89HDF\r\n\x1a\n" or b"MATLAB 7.3" in head[:116]:
        return "v7.3 (HDF5)", head[:116].decode("latin1").strip()
    if head[:6] == b"MATLAB":
        ver = int.from_bytes(head[124:126], "little")
        return f"v5/v7 (Level 5, version 0x{ver:04x})", head[:116].decode("latin1").strip()
    return "unknown", repr(head[:32])


def desc(name, v, depth):
    ind = "  " * depth
    if isinstance(v, np.ndarray) and v.dtype.names:
        lines = [f"{ind}{name}: struct shape={v.shape} fields={v.dtype.names}"]
        if v.size >= 1:
            el = v.flat[0]
            for f in v.dtype.names:
                lines.append(desc(f, el[f], depth + 1))
        return "\n".join(lines)
    if isinstance(v, np.ndarray):
        s = f"{ind}{name}: shape={v.shape} dtype={v.dtype}"
        if v.dtype == object:
            s += " (cell)"
            try:
                vals = ["".join(np.asarray(x).ravel().tolist()) if np.asarray(x).dtype.kind == "U"
                        else np.asarray(x).squeeze().tolist() for x in v.ravel(order="F")]
                s += f" values={vals!r}"[:600]
            except Exception as e:  # noqa
                s += f" (render error {e})"
        elif v.dtype.kind in "US":
            s += f" value={''.join(v.ravel().tolist())!r}"[:300]
        elif v.size <= 12:
            s += f" value={v.squeeze().tolist()!r}"
        elif v.dtype.kind in "biuf" and v.size > 0:
            s += f" min={v.min()!r} max={v.max()!r} first={v.ravel()[:6].tolist()!r}"
        return s
    return f"{ind}{name}: {type(v).__name__} {v!r}"[:300]


def decode(node, z):
    """Inverse of convert_eeg.encode_matlab."""
    k = node["k"]
    if k == "array":
        return z[node["key"]]
    if k == "cell":
        out = np.empty(tuple(node["shape"]), dtype=object)
        for idx, e in zip(np.ndindex(out.shape), node["el"]):
            out[idx] = decode(e, z)
        return out
    if k == "struct":
        out = np.empty(tuple(node["shape"]), dtype=[(f, object) for f in node["fields"]])
        for idx, el in zip(np.ndindex(out.shape), node["el"]):
            for f, e in zip(node["fields"], el):
                out[idx][f] = decode(e, z)
        return out
    raise ValueError(k)


def deep_diff(a, b, path="", out=None, limit=40):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if type(a) is not np.ndarray or type(b) is not np.ndarray:
        out.append(f"{path}: types {type(a).__name__} vs {type(b).__name__}")
        return out
    if a.dtype.names or b.dtype.names:
        if a.dtype.names != b.dtype.names or a.shape != b.shape:
            out.append(f"{path}: struct fields/shape {a.dtype.names} {a.shape} vs {b.dtype.names} {b.shape}")
            if a.dtype.names and b.dtype.names and a.shape == b.shape:
                for f in sorted(set(a.dtype.names) & set(b.dtype.names)):
                    for idx in np.ndindex(a.shape):
                        deep_diff(a[idx][f], b[idx][f], f"{path}.{f}", out, limit)
            return out
        for idx in np.ndindex(a.shape):
            for f in a.dtype.names:
                deep_diff(a[idx][f], b[idx][f], f"{path}.{f}", out, limit)
        return out
    if a.dtype == object or b.dtype == object:
        if a.dtype != b.dtype or a.shape != b.shape:
            out.append(f"{path}: cell {a.dtype} {a.shape} vs {b.dtype} {b.shape}")
            return out
        for idx in np.ndindex(a.shape):
            deep_diff(a[idx], b[idx], f"{path}{{{idx}}}", out, limit)
        return out
    if a.dtype != b.dtype or a.shape != b.shape:
        out.append(f"{path}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}")
    elif not np.array_equal(a, b):
        if a.dtype.kind in "US":
            out.append(f"{path}: text {''.join(a.ravel().tolist())!r} vs {''.join(b.ravel().tolist())!r}")
        else:
            n = int(np.sum(a != b))
            out.append(f"{path}: {n} of {a.size} values differ")
    return out


def load_eeg_cache(cid):
    d = EEG_CACHE / cid[:5] / cid
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    with np.load(d / "meta.npz", allow_pickle=False) as z:
        schema = json.loads(str(z["__schema__"]))
        vars_ = {n: decode(node, z) for n, node in schema["variables"].items()}
    with np.load(d / "markers.npz", allow_pickle=False) as z:
        mk = {k: z[k].copy() for k in z.files}
    sig_len = np.load(d / "signal.npy", mmap_mode="r", allow_pickle=False).shape[0]
    return info, schema, vars_, mk, sig_len


def cue_samples(cid):
    with open(TRIALS, newline="", encoding="utf-8") as f:
        return sorted(int(r["cue_sample_orig"]) for r in csv.DictReader(f) if r["recording_id"] == cid)


def psd_report(sig_list, fs, res, clab):
    """Welch PSD per channel (physical units), median over channels, noise floor and content edge."""
    f = None
    P = []
    for x, r in zip(sig_list, res):
        y = x.astype(np.float64) * r
        y = y - y.mean()
        f, p = ss.welch(y, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), detrend="constant")
        P.append(p)
    P = np.array(P)
    med = np.median(P, axis=0)
    qfloor = np.median([(r ** 2) / 12 / (fs / 2) for r in res])  # uniform quantization noise density
    top = (f >= 1150) & (f <= 1240)
    emp_floor = float(np.median(med[top]))
    # smooth in 10 Hz bands, find the highest band >= 6 dB / 10 dB above the empirical floor
    edges = np.arange(0, fs / 2 + 1e-9, 10)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        bands.append((lo, hi, float(np.median(med[m]))))
    def last_above(db):
        thr = emp_floor * 10 ** (db / 10)
        cand = [hi for lo, hi, v in bands if v >= thr]
        return max(cand) if cand else None
    lines = [f"  quantization floor (median res^2/12/(fs/2)): {qfloor:.3e}; empirical floor (median PSD "
             f"1150-1240 Hz): {emp_floor:.3e} ({10 * np.log10(emp_floor / qfloor):+.1f} dB vs quantization)",
             f"  highest 10-Hz band with median PSD >= 3/6/10/20 dB above empirical floor: "
             f"{last_above(3)}/{last_above(6)}/{last_above(10)}/{last_above(20)} Hz"]
    show = [0, 10, 20, 30, 50, 60, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800,
            900, 1000, 1100, 1200]
    lines.append("  median-over-channels PSD in 10-Hz bands (dB re empirical floor): " + ", ".join(
        f"{lo:g}:{10 * np.log10(v / emp_floor):+.1f}" for lo, hi, v in bands if lo in show))
    # line noise peaks
    for f0 in (50, 60, 120, 180, 240, 300):
        i = int(np.argmin(np.abs(f - f0)))
        nb = np.median(med[(np.abs(f - f0) > 2) & (np.abs(f - f0) < 8)])
        lines.append(f"  peak at {f0} Hz: {10 * np.log10(med[i] / nb):+.1f} dB vs +/-2-8 Hz neighbours")
    per_ch = []
    for c in range(P.shape[0]):
        fl = np.median(P[c][top])
        b = [(lo, hi, float(np.median(P[c][(f >= lo) & (f < hi)]))) for lo, hi in zip(edges[:-1], edges[1:])]
        cand = [hi for lo, hi, v in b if v >= fl * 10]
        per_ch.append(f"{clab[c]}:{max(cand) if cand else None}")
    lines.append("  per channel, highest band >= 10 dB above own floor: " + ", ".join(per_ch))
    return lines, f, med


def inspect_file(path, mod):
    print("=" * 110)
    m = NAME_RE.match(path.name)
    cid = f"sub{int(m.group(3)):02d}_ses{int(m.group(2))}_{m.group(4)}_{m.group(5)}" if m else None
    typo = False
    if not m and path.name in TYPO_CANDIDATES:
        cid, typo = TYPO_CANDIDATES[path.name], True
        print(f"TYPO CANDIDATE {path.name}: evidence check against EEG {cid} (and the other condition)")
    print(f"MEMBER {path.name}  size={path.stat().st_size:,}  canonical_id={cid}")
    ver, hdr = mat_version(path)
    print(f"MAT version: {ver}\nheader: {hdr}")
    if not ver.startswith("v5"):
        print("NOT a Level-5 MAT file: STOP")
        return None
    whos = sio.whosmat(str(path))
    print(f"whosmat ({len(whos)} variables): {whos}")
    raw = sio.loadmat(str(path), mat_dtype=False, chars_as_strings=False, squeeze_me=False, struct_as_record=True)
    mat = sio.loadmat(str(path), **LOAD_KW)
    print(f"__header__: {mat['__header__']!r}  __version__: {mat['__version__']}  __globals__: {mat['__globals__']}")
    print("--- variables (storage dtype, mat_dtype=False) ---")
    for k in [w[0] for w in whos]:
        print(desc(k, raw[k], 1))
    print("--- MATLAB classes (mat_dtype=True), non-signal variables ---")
    for k in [w[0] for w in whos if not re.fullmatch(r"ch\d+", w[0])]:
        print(desc(k, mat[k], 1))
    sigvars = sorted([w[0] for w in whos if re.fullmatch(r"ch\d+", w[0])], key=lambda s: int(s[2:]))
    nfo = mat["nfo"][0, 0] if "nfo" in mat else None
    fs = float(np.asarray(nfo["fs"]).item()) if nfo is not None else None
    T = int(np.asarray(nfo["T"]).item()) if nfo is not None else None
    res = np.asarray(nfo["resolution"], dtype=np.float64).ravel() if nfo is not None else None
    clab = ["".join(np.asarray(x).ravel().tolist()) for x in nfo["clab"].ravel(order="F")] if nfo is not None else []
    print(f"SUMMARY: fs={fs} T={T} signal vars={sigvars} classes={sorted({w[2] for w in whos if w[0] in sigvars})} "
          f"shapes={sorted({w[1] for w in whos if w[0] in sigvars})} clab={clab} resolution={res.tolist() if res is not None else None}")
    sig = [mat[s].ravel() for s in sigvars]
    for s, x in zip(sigvars, sig):
        vals, cnt = np.unique(x, return_counts=True)
        print(f"  {s}: dtype={x.dtype} len={x.size} min={x.min()} max={x.max()} n(|x|=32767)={int(np.sum(np.abs(x) == 32767))} "
              f"n(-32768)={int(np.sum(x == -32768))} distinct={vals.size}")
    exp_ch = {"emg": 7, "eog": 4}[mod]
    stop = []
    if len(sigvars) != exp_ch:
        stop.append(f"{len(sigvars)} signal channels, expected {exp_ch}")
    if fs != 2500:
        stop.append(f"fs={fs}, expected 2500")
    if T is not None and any(x.size != T for x in sig):
        stop.append("channel length != nfo.T")
    print("EXPECTATION CHECK:", "OK" if not stop else "STOP: " + "; ".join(stop))

    # ---- cross-modal
    if cid:
        print(f"--- cross-modal vs EEG for {cid} ---")
        info, schema, ev, emk, sig_len = load_eeg_cache(cid)
        Te = int(info["row"]["n_samples_orig"])
        print(f"  n_samples: {mod.upper()} nfo.T={T}, channel len={sig[0].size}; EEG original T={Te} "
              f"(EEG cache len {sig_len} = ceil(T/10)={-(-Te // 10)}; 10 x cache len = {10 * sig_len}) -> "
              f"{'EQUAL' if T == Te else 'DIFFERENT by ' + str(T - Te)}")
        d = deep_diff(mat["mrk"], ev["mrk"], "mrk")
        print(f"  mrk (whole struct incl. misc, y, className) vs EEG meta.npz mrk: "
              f"{'IDENTICAL' if not d else 'DIFFERS: ' + '; '.join(d)}")
        el = mat["mrk"][0, 0]
        pos, toe = np.asarray(el["pos"]).ravel(), np.asarray(el["toe"]).ravel()
        ms = emk["source"] == "mrk"
        print(f"  mrk.pos/toe vs EEG markers.npz: n {pos.size} vs {int(ms.sum())}; pos equal={np.array_equal(pos, emk['pos_orig'][ms])}; "
              f"toe equal={np.array_equal(toe, emk['toe'][ms])}")
        if "misc" in el.dtype.names:
            mi = el["misc"][0, 0]
            mm = emk["source"] == "mrk.misc"
            print(f"  mrk.misc pos/toe vs EEG: pos equal={np.array_equal(np.asarray(mi['pos']).ravel(), emk['pos_orig'][mm])}; "
                  f"toe equal={np.array_equal(np.asarray(mi['toe']).ravel(), emk['toe'][mm])}")
        cues = cue_samples(cid)
        cue_pos = sorted(int(p) for p in pos if int(p) in set(cues))
        print(f"  trials.csv cue_sample_orig: {len(cues)} trials; all present in {mod.upper()} mrk.pos: "
              f"{cue_pos == cues}")
        for vn in ("nfo", "mnt", "dat"):
            if vn in mat and vn in ev:
                a, b = mat[vn], ev[vn]
                common = sorted(set(a.dtype.names or ()) & set(b.dtype.names or ()))
                same, diff = [], []
                for fld in common:
                    (same if not deep_diff(a[0, 0][fld], b[0, 0][fld]) else diff).append(fld)
                print(f"  {vn}: fields only {mod.upper()} {sorted(set(a.dtype.names) - set(b.dtype.names))}, "
                      f"only EEG {sorted(set(b.dtype.names) - set(a.dtype.names))}; equal {same}; differ {diff}")
                for fld in diff:
                    if fld not in ("clab", "resolution", "x", "y", "pos_3d"):
                        print(f"     {vn}.{fld}: {mod.upper()}={desc('', a[0, 0][fld], 0).strip()} | "
                              f"EEG={desc('', b[0, 0][fld], 0).strip()}")
        if typo:
            other = cid.replace("_realMove", "_MI")
            oinfo, _, oev, _, _ = load_eeg_cache(other)
            d3 = deep_diff(mat["mrk"], oev["mrk"], "mrk", limit=5)
            print(f"  TYPO EVIDENCE: vs EEG {cid}: T equal={T == Te}, mrk identical={not d}; "
                  f"vs EEG {other}: T equal={T == int(oinfo['row']['n_samples_orig'])}, mrk identical={not d3} "
                  f"({'; '.join(d3)[:300]})")
        ref = REFRAW / ("EEG_" + path.name[4:])
        if ref.exists():
            rm = sio.loadmat(str(ref), variable_names=["mrk", "nfo"], **LOAD_KW)
            d2 = deep_diff(mat["mrk"], rm["mrk"], "mrk")
            print(f"  vs original EEG member {ref.name}: mrk {'IDENTICAL' if not d2 else 'DIFFERS: ' + '; '.join(d2)}; "
                  f"nfo.T {int(np.asarray(rm['nfo'][0, 0]['T']).item())}")
    return {"cid": cid, "sig": sig, "fs": fs, "res": res, "clab": clab, "mod": mod}


def main():
    got = []
    for mod in ("emg", "eog"):
        d = ROOT / "data" / "tmp" / f"inspect_{mod}"
        for p in sorted(d.glob("*.mat")):
            r = inspect_file(p, mod)
            if r:
                got.append(r)
    print("=" * 110)
    print("EMG POWER SPECTRUM (Welch, 2 s Hann windows, 50% overlap, physical units, mean removed)")
    for r in got:
        if r["mod"] != "emg":
            continue
        print(f"{r['cid']}:")
        lines, f, med = psd_report(r["sig"], r["fs"], r["res"], r["clab"])
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
