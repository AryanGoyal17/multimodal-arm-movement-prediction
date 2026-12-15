"""Streaming member inventory of the EEG archive (read-only; tarfile mode "r|gz").

Writes ROOT/inventory/eeg_archive_members.csv with one row per tar member:
  name, size, type, offset_data, session, subject, task, condition, parse_status, note
and ROOT/reports/eeg_archive_grid_check.md with the 450-recording grid check.

Usage:
  python -I -u tools/make_eeg_inventory.py            # stream the archive (full pass, listing only)
  python -I -u tools/make_eeg_inventory.py --reparse  # re-parse names from the existing CSV, no streaming
"""
import argparse
import csv
import datetime as dt
import re
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(r"D:\EXO-project\data\archive\EEG_ConvertedData.tar.gz")
OUT_CSV = ROOT / "inventory" / "eeg_archive_members.csv"
OUT_MD = ROOT / "reports" / "eeg_archive_grid_check.md"

SUBJECTS = range(1, 26)
SESSIONS = (1, 2, 3)
TASKS = ("reaching", "multigrasp", "twist")
CONDITIONS = ("realMove", "MI")

NAME_RE = re.compile(
    r"^EEG_ConvertedData/EEG_session(\d+)_sub(\d+)_(reaching|multigrasp|twist)_(realMove|MI)\.mat$"
)
# Known naming typo, mapped explicitly (never renamed in the archive).
KNOWN_TYPOS = {
    "EEG_ConvertedData/EEG_session2_sub2_twist_reaMove.mat": (2, 2, "twist", "realMove"),
}
FIELDS = ["name", "size", "type", "offset_data", "session", "subject", "task", "condition",
          "parse_status", "note"]


def parse_name(name):
    """Return (session, subject, task, condition, status, note)."""
    if name in KNOWN_TYPOS:
        s, n, t, c = KNOWN_TYPOS[name]
        return s, n, t, c, "OK_TYPO_MAPPED", "known typo 'reaMove' mapped to realMove"
    m = NAME_RE.match(name)
    if m:
        return int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), "OK", ""
    return None, None, None, None, "UNPARSED", "name does not match expected pattern"


def stream_listing():
    rows = []
    t0 = time.time()
    total = ARCHIVE.stat().st_size
    with open(ARCHIVE, "rb", buffering=0) as raw:
        with tarfile.open(fileobj=raw, mode="r|gz", bufsize=8 * 1024 * 1024) as tf:
            for i, ti in enumerate(tf):
                if ti.isfile():
                    typ = "file"
                elif ti.isdir():
                    typ = "dir"
                else:
                    typ = f"other({ti.type!r})"
                rows.append({"name": ti.name, "size": ti.size, "type": typ,
                             "offset_data": ti.offset_data})
                pos = raw.tell()
                el = time.time() - t0
                eta = el / pos * (total - pos) if pos else float("nan")
                print(f"[{i + 1}] {ti.name} size={ti.size} compressed_pos={pos / 1e9:.2f}/"
                      f"{total / 1e9:.2f} GB elapsed={el / 60:.1f} min eta={eta / 60:.1f} min",
                      flush=True)
    print(f"stream finished in {(time.time() - t0) / 60:.1f} min, {len(rows)} members", flush=True)
    return rows


def write_csv(rows):
    tmp = OUT_CSV.with_suffix(".csv.partial")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(OUT_CSV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reparse", action="store_true",
                    help="re-parse names from the existing CSV instead of streaming")
    a = ap.parse_args()

    if a.reparse:
        with open(OUT_CSV, newline="", encoding="utf-8") as f:
            rows = [{k: r[k] for k in ("name", "size", "type", "offset_data")}
                    for r in csv.DictReader(f)]
    else:
        rows = stream_listing()

    for r in rows:
        if r["type"] == "file":
            s, n, t, c, st, note = parse_name(r["name"])
        else:
            s, n, t, c, st, note = None, None, None, None, "NOT_A_FILE", "non-file member"
        r.update(session=s, subject=n, task=t, condition=c, parse_status=st, note=note)

    keys = Counter((r["session"], r["subject"], r["task"], r["condition"])
                   for r in rows if r["parse_status"].startswith("OK"))
    expected = {(s, n, t, c) for s in SESSIONS for n in SUBJECTS for t in TASKS for c in CONDITIONS}
    found = {(int(k[0]), int(k[1]), k[2], k[3]) for k in keys}
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    dups = sorted((k, v) for k, v in keys.items() if v > 1)
    unparsed = [r for r in rows if r["parse_status"] == "UNPARSED"]
    nonfile = [r for r in rows if r["parse_status"] == "NOT_A_FILE"]

    # dup rows: mark
    dupkeys = {k for k, v in keys.items() if v > 1}
    for r in rows:
        if r["parse_status"].startswith("OK") and \
                (r["session"], r["subject"], r["task"], r["condition"]) in dupkeys:
            r["note"] = (r["note"] + "; " if r["note"] else "") + "DUPLICATE recording key"
    write_csv(rows)

    files = [r for r in rows if r["type"] == "file"]
    tot = sum(int(r["size"]) for r in files)
    ok = not missing and not extra and not dups and not unparsed
    lines = [
        "# EEG archive member inventory and grid check",
        "",
        f"- Generated: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"- Archive: `{ARCHIVE}` ({ARCHIVE.stat().st_size:,} bytes)",
        f"- Members: {len(rows)} total, {len(files)} regular files, {len(nonfile)} non-file",
        f"- Uncompressed size of regular files: {tot:,} bytes ({tot / 1e9:.2f} GB)",
        f"- Parsed recordings: {sum(keys.values())} (unique keys {len(keys)}); expected grid 450",
        f"- Typo-mapped: {[r['name'] for r in rows if r['parse_status'] == 'OK_TYPO_MAPPED']}",
        f"- Missing recordings: {len(missing)} {missing if missing else ''}",
        f"- Recordings outside the grid: {len(extra)} {extra if extra else ''}",
        f"- Duplicate recordings: {len(dups)} {dups if dups else ''}",
        f"- Unparsed file members: {len(unparsed)} {[r['name'] for r in unparsed] if unparsed else ''}",
        f"- Non-file members: {[r['name'] + ' (' + r['type'] + ')' for r in nonfile]}",
        "",
        f"**GRID {'COMPLETE: 450/450, no duplicates' if ok else 'PROBLEMS FOUND (see above)'}**",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
