"""Build (or complete) the shareable EMG/EOG sample. Read-only on the source data.

  .venv\\Scripts\\python.exe -I -u tools\\share_sample\\build_sample.py --data-version data-v1 --out-root C:\\EXO-Project-Data

Steps: selection (selection.py) -> size and free-space check -> copy recording folders -> meta/ tables ->
README.md (from README_sample.md next to this script) -> MANIFEST.sha256 -> check_sample.py.

Output root: may be empty or an earlier build. Recording folders already present must be byte-identical to the
source (else the run stops); missing ones are copied; anything unexpected stops the run (nothing is deleted).
meta/, README.md and MANIFEST.sha256 are derived files and are rewritten on every run.
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from selection import MOD_DIR, ROOT, select, version_paths  # noqa: E402

DERIVED = {"meta", "README.md", "MANIFEST.sha256"}
TABLES = ["recordings", "trials", "segments", "unlabeled_intervals"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def filter_lines(src: Path, keep_ids: set) -> bytes:
    """Header + the original bytes of every row whose recording_id is selected (file order kept)."""
    lines = src.read_bytes().splitlines(keepends=True)
    header = next(csv.reader([lines[0].decode("utf-8")]))
    ci = header.index("recording_id")
    out = [lines[0]]
    for ln in lines[1:]:
        row = next(csv.reader([ln.decode("utf-8")]))
        if len(row) != len(header):
            raise SystemExit(f"{src}: a row spans several lines or has {len(row)} fields")
        if row[ci] in keep_ids:
            out.append(ln)
    return b"".join(out)


def write_atomic(path: Path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", default="data-v1")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--spare-gb", type=float, default=2.0, help="free space to keep on the output drive")
    a = ap.parse_args()
    out = Path(a.out_root)
    paths = version_paths(a.data_version)
    df = select(a.data_version)

    # ---- size and space
    tot, to_copy = {}, 0
    for r in df.itertuples():
        b = sum(p.stat().st_size for p in Path(r.src_dir).iterdir())
        tot[r.modality] = tot.get(r.modality, 0) + b
        if not (out / r.rel_dir).exists():
            to_copy += b
    print(f"bytes per modality: {tot}, total {sum(tot.values())}; still to copy {to_copy}")
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    need = to_copy + int(a.spare_gb * 1024**3)
    print(f"free on output drive {free}, needed incl. {a.spare_gb} GiB spare {need}")
    if free < need:
        raise SystemExit("not enough free space")

    # ---- output root must hold only what this tool makes
    allowed_top = set(MOD_DIR.values()) | DERIVED
    extra = [p.name for p in out.iterdir() if p.name not in allowed_top]
    want_dirs = {r.rel_dir for r in df.itertuples()}
    for top in MOD_DIR.values():
        if not (out / top).exists():
            continue
        extra += [f"{top}/{p.name}" for p in (out / top).iterdir() if p.name not in ("ME", "MI") or not p.is_dir()]
        for p in (out / top).glob("*/*"):
            if p.relative_to(out).as_posix() not in want_dirs:
                extra.append(p.relative_to(out).as_posix())
    if extra:
        raise SystemExit(f"unexpected entries in {out}: {extra} (nothing deleted; remove them yourself)")

    # ---- copy
    n_copied = n_kept = 0
    for r in df.itertuples():
        src, dst = Path(r.src_dir), out / r.rel_dir
        names = sorted(p.name for p in src.iterdir())
        if dst.exists():
            if sorted(p.name for p in dst.iterdir()) != names or any(sha256(src / n) != sha256(dst / n) for n in names):
                raise SystemExit(f"{dst} exists and differs from {src}")
            n_kept += 1
            continue
        part = dst.with_name(dst.name + ".partial")
        if part.exists():
            shutil.rmtree(part)
        part.mkdir(parents=True)
        for n in names:
            shutil.copy2(src / n, part / n)
        os.replace(part, dst)
        n_copied += 1
    print(f"recording folders: {n_copied} copied, {n_kept} already present and identical")

    # ---- meta
    meta = out / "meta"
    meta.mkdir(exist_ok=True)
    ids = set(df["recording_id"])
    for t in TABLES:
        write_atomic(meta / f"{t}.csv", filter_lines(paths["tables"][t], ids))
    write_atomic(meta / "class_map.csv", paths["tables"]["class_map"].read_bytes())
    files = df[["recording_id", "modality", "condition", "task", "subject", "session", "rel_dir"]].rename(
        columns={"rel_dir": "relative_path"})
    files["modality"] = files["modality"].map(MOD_DIR)
    write_atomic(meta / "files.csv", files.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    unexpected = {p.name for p in meta.iterdir()} - {f"{t}.csv" for t in TABLES} - {"class_map.csv", "files.csv"}
    if unexpected:
        raise SystemExit(f"unexpected files in meta/: {unexpected}")

    # ---- README and manifest
    write_atomic(out / "README.md", (HERE / "README_sample.md").read_bytes())
    allf = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    man = "".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in allf)
    write_atomic(out / "MANIFEST.sha256", man.encode("ascii"))
    print(f"MANIFEST.sha256: {len(allf)} files")

    # ---- checks
    rc = subprocess.call([sys.executable, "-I", "-u", str(HERE / "check_sample.py"),
                          "--data-version", a.data_version, "--out-root", str(out)])
    sys.exit(rc)


if __name__ == "__main__":
    main()
