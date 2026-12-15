"""Phase 0 inspection: stream the archive, extract ONLY the first N members to ROOT/data/tmp/inspect,
stop reading, and describe each .mat file (format, variables, fs, scale, channels, markers).

Usage: python -I -u tools/inspect_eeg_members.py [--n 2] [--keep]
"""
import argparse
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(r"D:\EXO-project\data\archive\EEG_ConvertedData.tar.gz")
TMP = ROOT / "data" / "tmp" / "inspect"


def mat_version(path):
    with open(path, "rb") as f:
        head = f.read(128)
    if head[:8] == b"\x89HDF\r\n\x1a\n" or b"MATLAB 7.3" in head[:116]:
        return "v7.3 (HDF5)", head[:116].decode("latin1").strip()
    if head[:6] == b"MATLAB":
        ver = int.from_bytes(head[124:126], "little")
        return f"v5/v7 (Level 5, version field 0x{ver:04x})", head[:116].decode("latin1").strip()
    return "unknown", repr(head[:32])


def describe_v5(path):
    import scipy.io as sio
    out = []
    info = sio.whosmat(path)
    out.append("whosmat: " + repr(info))
    m = sio.loadmat(path, squeeze_me=False, struct_as_record=True, mat_dtype=False)
    for k, v in m.items():
        if k.startswith("__"):
            out.append(f"  header {k}: {v!r}"[:300])
            continue
        out.append(desc_var(k, v, 1))
    return "\n".join(out), m


def desc_var(name, v, depth):
    ind = "  " * depth
    if isinstance(v, np.ndarray) and v.dtype.names:
        lines = [f"{ind}{name}: struct array shape={v.shape} fields={v.dtype.names}"]
        if v.size >= 1:
            el = v.flat[0]
            for f in v.dtype.names:
                lines.append(desc_var(f, el[f], depth + 1))
        return "\n".join(lines)
    if isinstance(v, np.ndarray):
        s = f"{ind}{name}: ndarray shape={v.shape} dtype={v.dtype}"
        if v.dtype == object:
            s += " (cell)"
            if v.size:
                s += f"\n{ind}  first cell: " + desc_var("[0]", v.flat[0], 0).strip()
                if v.size <= 80:
                    try:
                        s += f"\n{ind}  all cells: " + repr([np.asarray(x).squeeze().tolist() for x in v.flat])[:2500]
                    except Exception as e:  # noqa
                        s += f"\n{ind}  (cell render error {e})"
        elif v.dtype.kind in "US":
            s += f" value={v.squeeze().tolist()!r}"[:400]
        elif v.size <= 12:
            s += f" value={v.squeeze().tolist()!r}"
        elif v.dtype.kind in "biuf" and v.size > 0:
            s += f" min={v.min()!r} max={v.max()!r} first={v.ravel()[:6].tolist()!r}"
        return s
    return f"{ind}{name}: {type(v).__name__} {v!r}"[:300]


def describe_h5(path):
    import h5py
    out = []
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                a = dict(obj.attrs)
                out.append(f"  {name}: dataset shape={obj.shape} dtype={obj.dtype} "
                           f"chunks={obj.chunks} compression={obj.compression} attrs={a}")
            else:
                out.append(f"  {name}/: group attrs={dict(obj.attrs)}")
        f.visititems(visit)
    return "\n".join(out), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--keep", action="store_true", help="keep extracted files in data/tmp/inspect")
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    got = []
    with open(ARCHIVE, "rb") as raw:
        with tarfile.open(fileobj=raw, mode="r|gz", bufsize=8 * 1024 * 1024) as tf:
            for ti in tf:
                if not ti.isfile():
                    print(f"skip non-file member {ti.name}")
                    continue
                dst = TMP / Path(ti.name).name
                src = tf.extractfile(ti)
                with open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 16 * 1024 * 1024)
                print(f"extracted {ti.name} ({ti.size:,} bytes) -> {dst}")
                got.append((ti.name, ti.size, dst))
                if len(got) >= a.n:
                    break  # stop reading the archive
    for name, size, dst in got:
        print("=" * 100)
        print(f"MEMBER {name}  size={size:,}")
        ver, hdr = mat_version(dst)
        print(f"MAT version: {ver}\nheader text: {hdr}")
        if ver.startswith("v7.3"):
            txt, _ = describe_h5(dst)
        else:
            txt, _ = describe_v5(dst)
        print(txt)
    if not a.keep:
        for _, _, dst in got:
            dst.unlink()
        print("temp files deleted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
