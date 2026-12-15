"""Phase E0.1: integrity pass + member inventory of the EMG or EOG archive (read-only).

One full streaming pass: raw file -> own gzip reader (header parse + raw inflate) -> tarfile mode "r|".
The gzip reader computes CRC32 and ISIZE of every gzip member and compares them with the stored trailer;
a mismatch is recorded and reported (not raised), so the pass always completes and every tar member is
still hashed. After the tar end-of-archive the gzip stream is read to EOF (the trailer check needs it)
and the raw file must be at EOF. SHA-256 and MD5 of the archive file are computed on the fly.

Per tar member: SHA-256 of the bytes and a deep MAT check: parse the Level-5 element tags and fully
inflate every miCOMPRESSED element with zlib (this verifies each element's Adler-32 and that the zlib
stream ends exactly at the element boundary); each inflated element must be a miMATRIX whose length
matches its tag; the last element must end exactly at the end of the member. This localises damage to
a member.

Outputs:
  ROOT/inventory/{emg,eog}_archive_members.csv
      name, size, type, session, subject, task, condition, canonical_id, parse_status, note, sha256,
      mat_check, mat_elements, mat_variables
  ROOT/reports/{emg,eog}_archive_grid_check.md
  ROOT/logs/inventory_{mod}_<ts>.log

Usage (from ROOT):
  .venv\\Scripts\\python.exe -I -u tools\\inventory_emg_eog.py --modality emg [--extract-first 2]
        [--extract-ids id1,id2] [--extract-names member1,member2]
  .venv\\Scripts\\python.exe -I -u tools\\inventory_emg_eog.py --modality emg --reparse   (CSV only, no stream)
Exit code 0 only if: gzip CRC/ISIZE OK, raw EOF reached, no non-zero tail, every member's MAT check OK,
and the 450 grid is complete without duplicates or unparsed names.
"""
import argparse
import csv
import datetime as dt
import hashlib
import logging
import os
import re
import struct
import sys
import tarfile
import time
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "emg": ROOT / "data" / "archive" / "EMG_ConvertedData.tar.gz",
    "eog": ROOT / "data" / "archive" / "EOG_ConvertedData.tar.gz",
}
CHUNK = 16 * 1024 * 1024
SUBJECTS = range(1, 26)
SESSIONS = (1, 2, 3)
TASKS = ("reaching", "multigrasp", "twist")
CONDITIONS = ("realMove", "MI")
FIELDS = ["name", "size", "type", "session", "subject", "task", "condition", "canonical_id",
          "parse_status", "note", "sha256", "mat_check", "mat_elements", "mat_variables"]

# Known naming typos, mapped explicitly (never renamed in the archive). Evidence (E0, 2026-12-14):
# same 'reaMove' typo as the EEG member EEG_session2_sub2_twist_reaMove.mat (mapped in the EEG inventory);
# sub02_ses2_twist_realMove is the only missing grid cell; the member's mrk struct (pos, toe, y,
# className, misc) and nfo.T are identical to the EEG recording sub02_ses2_twist_realMove
# (checked by tools/inspect_emg_eog_members.py, see reports/emg_eog_phase0_inspection.md).
TYPO_NOTE = ("typo 'reaMove' mapped to realMove: same typo as the EEG member; only missing grid cell; "
             "mrk and nfo.T identical to EEG sub02_ses2_twist_realMove")
KNOWN_TYPOS = {
    "emg": {"EMG_ConvertedData/EMG_session2_sub2_twist_reaMove.mat": ((2, 2, "twist", "realMove"), TYPO_NOTE)},
    "eog": {"EOG_ConvertedData/EOG_session2_sub2_twist_reaMove.mat": ((2, 2, "twist", "realMove"), TYPO_NOTE)},
}
TYPOS_ENABLED = True  # set by --no-typo-map for the evidence run

log = logging.getLogger("inventory_emg_eog")


def name_re(mod):
    M = mod.upper()
    return re.compile(rf"^{M}_ConvertedData/{M}_session(\d+)_sub(\d+)_(reaching|multigrasp|twist)_(realMove|MI)\.mat$")


def canonical_id(session, subject, task, condition):
    return f"sub{int(subject):02d}_ses{int(session)}_{task}_{condition}"


def parse_name(mod, name):
    if TYPOS_ENABLED and name in KNOWN_TYPOS[mod]:
        (s, n, t, c), note = KNOWN_TYPOS[mod][name]
        return s, n, t, c, "OK_TYPO_MAPPED", note
    m = name_re(mod).match(name)
    if m:
        return int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), "OK", ""
    return None, None, None, None, "UNPARSED", "name does not match expected pattern"


# ------------------------------------------------------------------------------- gzip reader
class CheckedGunzip:
    """File-like read() over a (multi-member) gzip stream; records CRC32/ISIZE results instead of raising.

    self.members: list of dicts per gzip member; self.errors: structural problems (truncation,
    deflate errors, trailing garbage). Reading stops at the first structural error.
    """

    def __init__(self, raw):
        self.raw = raw
        self.members = []
        self.errors = []
        self.trailing_bytes = 0
        self.trailing_nonzero = 0
        self.out_total = 0
        self._gen = self._run()
        self._buf = bytearray()
        self._done = False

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
            if not fill(1):
                return
            if not fill(10) or pend[:3] != b"\x1f\x8b\x08":
                # not a gzip header: trailing data
                rest = pend
                pend = b""
                while True:
                    self.trailing_bytes += len(rest)
                    self.trailing_nonzero += len(rest) - rest.count(0)
                    rest = self.raw.read(CHUNK)
                    if not rest:
                        break
                return
            start = self.raw.n - len(pend)
            flg = pend[3]
            mtime = struct.unpack("<I", pend[4:8])[0]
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
                            self.errors.append("EOF inside gzip header")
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
                        self.errors.append(f"gzip member {len(self.members)}: compressed data ended before "
                                           f"the end of the deflate stream (truncated) after {isz} output bytes")
                        return
                try:
                    out = d.decompress(pend, CHUNK)
                except zlib.error as e:
                    self.errors.append(f"gzip member {len(self.members)}: deflate error after {isz} output "
                                       f"bytes, near compressed offset {self.raw.n - len(pend)}: {e}")
                    return
                pend = d.unused_data if d.eof else d.unconsumed_tail
                if out:
                    crc = zlib.crc32(out, crc)
                    isz += len(out)
                    yield out
            if not fill(8):
                self.errors.append(f"gzip member {len(self.members)}: EOF inside the 8-byte trailer")
                return
            tcrc, tisz = struct.unpack("<II", pend[:8])
            pend = pend[8:]
            self.members.append({
                "member": len(self.members), "start_offset": start, "end_offset": self.raw.n - len(pend),
                "mtime": mtime, "crc_stored": f"0x{tcrc:08x}", "crc_computed": f"0x{crc:08x}",
                "isize_stored": tisz, "isize_computed_mod_2_32": isz % 2 ** 32, "uncompressed_bytes": isz,
                "crc_ok": tcrc == crc, "isize_ok": tisz == isz % 2 ** 32,
            })

    def read(self, size=-1):
        while (size < 0 or len(self._buf) < size) and not self._done:
            try:
                self._buf += next(self._gen)
            except StopIteration:
                self._done = True
        if size < 0:
            size = len(self._buf)
        out = bytes(self._buf[:size])
        del self._buf[:size]
        self.out_total += len(out)
        return out


class HashingReader:
    def __init__(self, f):
        self.f = f
        self.sha = hashlib.sha256()
        self.md5 = hashlib.md5()
        self.n = 0

    def read(self, size=-1):
        b = self.f.read(size)
        self.sha.update(b)
        self.md5.update(b)
        self.n += len(b)
        return b


# ------------------------------------------------------------------------------- MAT check
def mat_check(buf):
    """Deep structural check of a Level-5 MAT file in memory. Returns (status, n_elements, var_names)."""
    n = len(buf)
    if n < 128 or buf[:6] != b"MATLAB":
        return "FAIL: no Level-5 MAT header", 0, ""
    if buf[126:128] != b"IM":
        return f"FAIL: endian indicator {buf[126:128]!r} (expected little-endian 'IM')", 0, ""
    off, k, names = 128, 0, []
    while off < n:
        if off + 8 > n:
            return f"FAIL: truncated tag at {off}", k, "|".join(names)
        dtype, nbytes = struct.unpack("<II", buf[off:off + 8])
        if dtype >> 16:
            return f"FAIL: small-format element at top level (offset {off})", k, "|".join(names)
        end = off + 8 + nbytes
        if end > n:
            return f"FAIL: element {k} at {off} claims {nbytes} bytes beyond end of file", k, "|".join(names)
        data = bytes(buf[off + 8:end])
        if dtype == 15:  # miCOMPRESSED
            d = zlib.decompressobj()
            try:
                inner = d.decompress(data)
                inner += d.flush()
            except zlib.error as e:
                return f"FAIL: element {k} at {off}: zlib error {e}", k, "|".join(names)
            if not d.eof:
                return f"FAIL: element {k} at {off}: zlib stream incomplete", k, "|".join(names)
            if d.unused_data:
                return f"FAIL: element {k} at {off}: {len(d.unused_data)} bytes after zlib stream end", k, "|".join(names)
        elif dtype == 14:
            inner = buf[off:end]
        else:
            return f"FAIL: top-level element {k} has type {dtype}", k, "|".join(names)
        idt, inb = struct.unpack("<II", inner[:8])
        if idt != 14 or inb != len(inner) - 8:
            return f"FAIL: element {k}: inner tag type {idt} nbytes {inb} vs {len(inner) - 8}", k, "|".join(names)
        names.append(_var_name(inner))
        k += 1
        off = end
    return "OK", k, "|".join(names)


def _var_name(el):
    """Name of a miMATRIX element (tag + array flags + dims + name)."""
    p = 8
    for _ in range(2):  # skip array flags, dimensions
        t, nb = struct.unpack("<II", el[p:p + 8])
        if t >> 16:
            p += 8
        else:
            p += 8 + nb + ((-nb) % 8)
    t, nb = struct.unpack("<II", el[p:p + 8])
    if t >> 16:  # small data element
        nb = t >> 16
        return bytes(el[p + 4:p + 4 + nb]).decode("ascii", "replace")
    return bytes(el[p + 8:p + 8 + nb]).decode("ascii", "replace")


# ------------------------------------------------------------------------------- stream
def stream(mod, extract_first, extract_ids, extract_names, out_dir):
    arch = ARCHIVES[mod]
    total = arch.stat().st_size
    rows, extracted = [], []
    t0 = time.time()
    n_files = 0
    tar_error = ""
    with open(arch, "rb", buffering=0) as f:
        raw = HashingReader(f)
        gz = CheckedGunzip(raw)
        tf = tarfile.open(fileobj=gz, mode="r|", bufsize=8 * 1024 * 1024)
        try:
            for ti in tf:
                typ = "file" if ti.isfile() else ("dir" if ti.isdir() else f"other({ti.type!r})")
                row = {"name": ti.name, "size": ti.size, "type": typ, "sha256": "", "mat_check": "",
                       "mat_elements": "", "mat_variables": ""}
                if ti.isfile():
                    n_files += 1
                    s, n, t, c, st, note = parse_name(mod, ti.name)
                    cid = canonical_id(s, n, t, c) if st.startswith("OK") else ""
                    want = (n_files <= extract_first) or (cid and cid in extract_ids) or ti.name in extract_names
                    buf = tf.extractfile(ti).read()
                    if len(buf) != ti.size:
                        row["mat_check"] = f"FAIL: read {len(buf)} bytes, header says {ti.size}"
                    row["sha256"] = hashlib.sha256(buf).hexdigest()
                    if not row["mat_check"]:
                        mc, ne, vn = mat_check(buf)
                        row.update(mat_check=mc, mat_elements=ne, mat_variables=vn)
                    if row["mat_check"] != "OK":
                        log.error("MAT CHECK %s: %s", ti.name, row["mat_check"])
                    if want:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        dst = out_dir / Path(ti.name).name
                        part = dst.with_name(dst.name + ".partial")
                        part.write_bytes(buf)
                        os.replace(part, dst)
                        extracted.append((ti.name, cid))
                        log.info("extracted %s -> %s", ti.name, dst)
                    del buf
                rows.append(row)
                el = time.time() - t0
                pos = raw.n
                eta = el / pos * (total - pos) if pos else float("nan")
                log.info("[%d] %s size=%d mat=%s compressed %.2f/%.2f GB elapsed %.1f min ETA %.1f min",
                         len(rows), ti.name, ti.size, row["mat_check"] or "-", pos / 1e9, total / 1e9,
                         el / 60, eta / 60)
        except tarfile.TarError as e:
            tar_error = f"{type(e).__name__}: {e}"
            log.error("tar error: %s", tar_error)
        tar_bytes_consumed = gz.out_total
        # drain the gzip stream to EOF (trailer check of the last member)
        tail = tail_nz = 0
        for b in iter(lambda: gz.read(CHUNK), b""):
            tail += len(b)
            tail_nz += len(b) - b.count(0)
        rest = f.read()
    integrity = {
        "archive_bytes": total,
        "archive_sha256": raw.sha.hexdigest(),
        "archive_md5": raw.md5.hexdigest(),
        "compressed_bytes_read": raw.n,
        "raw_eof_reached": raw.n == total and len(rest) == 0,
        "gzip_members": gz.members,
        "gzip_errors": gz.errors,
        "bytes_after_last_gzip_member": gz.trailing_bytes,
        "nonzero_bytes_after_last_gzip_member": gz.trailing_nonzero,
        "tar_error": tar_error,
        "decompressed_total": sum(m["uncompressed_bytes"] for m in gz.members),
        "decompressed_bytes_read_by_tar": tar_bytes_consumed,
        "decompressed_tail_after_tar_eoa_bytes": tail,
        "nonzero_bytes_in_tail": tail_nz,
        "stream_minutes": round((time.time() - t0) / 60, 2),
    }
    integrity["gzip_ok"] = bool(gz.members and all(m["crc_ok"] and m["isize_ok"] for m in gz.members)
                                and not gz.errors and gz.trailing_nonzero == 0)
    integrity["integrity_ok"] = bool(integrity["gzip_ok"] and integrity["raw_eof_reached"] and not tar_error
                                     and tail_nz == 0)
    return rows, extracted, integrity


def write_csv(path, rows):
    part = path.with_name(path.name + ".partial")
    with open(part, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    os.replace(part, path)


def main():
    global TYPOS_ENABLED
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", required=True, choices=sorted(ARCHIVES))
    ap.add_argument("--extract-first", type=int, default=0)
    ap.add_argument("--extract-ids", default="")
    ap.add_argument("--extract-names", default="")
    ap.add_argument("--reparse", action="store_true")
    ap.add_argument("--no-typo-map", action="store_true", help="do not apply KNOWN_TYPOS (evidence run)")
    a = ap.parse_args()
    TYPOS_ENABLED = not a.no_typo_map
    mod = a.modality
    out_csv = ROOT / "inventory" / f"{mod}_archive_members.csv"
    out_md = ROOT / "reports" / f"{mod}_archive_grid_check.md"
    out_dir = ROOT / "data" / "tmp" / f"inspect_{mod}"

    (ROOT / "logs").mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    lf = ROOT / "logs" / f"inventory_{mod}_{ts}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for hd in (logging.FileHandler(lf, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        hd.setFormatter(fmt)
        log.addHandler(hd)
    log.info("start %s args=%s", mod, vars(a))

    integrity, extracted = None, []
    if a.reparse:
        with open(out_csv, newline="", encoding="utf-8") as f:
            rows = [{k: r[k] for k in ("name", "size", "type", "sha256", "mat_check", "mat_elements", "mat_variables")}
                    for r in csv.DictReader(f)]
        prev = out_md.read_text(encoding="utf-8") if out_md.exists() else ""
        m = re.search(r"^- Integrity: .*$", prev, re.M)
        integrity_line = m.group(0) if m else "- Integrity: (not re-measured; --reparse)"
    else:
        ids = {x.strip() for x in a.extract_ids.split(",") if x.strip()}
        names = {x.strip() for x in a.extract_names.split(",") if x.strip()}
        rows, extracted, integrity = stream(mod, a.extract_first, ids, names, out_dir)
        integrity_line = f"- Integrity: {integrity}"

    for r in rows:
        if r["type"] == "file":
            s, n, t, c, st, note = parse_name(mod, r["name"])
        else:
            s, n, t, c, st, note = None, None, None, None, "NOT_A_FILE", "non-file member"
        r.update(session=s, subject=n, task=t, condition=c, parse_status=st, note=note,
                 canonical_id=canonical_id(s, n, t, c) if st.startswith("OK") else "")

    keys = Counter(r["canonical_id"] for r in rows if r["parse_status"].startswith("OK"))
    expected = {canonical_id(s, n, t, c) for s in SESSIONS for n in SUBJECTS for t in TASKS for c in CONDITIONS}
    missing = sorted(expected - set(keys))
    extra = sorted(set(keys) - expected)
    dups = sorted((k, v) for k, v in keys.items() if v > 1)
    for r in rows:
        if r["canonical_id"] and keys[r["canonical_id"]] > 1:
            r["note"] = (r["note"] + "; " if r["note"] else "") + "DUPLICATE recording key"
    unparsed = [r for r in rows if r["parse_status"] == "UNPARSED"]
    nonfile = [r for r in rows if r["parse_status"] == "NOT_A_FILE"]
    files = [r for r in rows if r["type"] == "file"]
    bad_mat = [(r["name"], r["mat_check"]) for r in files if r["mat_check"] != "OK"]
    varsets = Counter(r["mat_variables"] for r in files if r["mat_check"] == "OK")
    write_csv(out_csv, rows)

    tot = sum(int(r["size"]) for r in files)
    grid_ok = not missing and not extra and not dups and not unparsed
    integ_ok = integrity["integrity_ok"] if integrity else None
    arch = ARCHIVES[mod]
    lines = [
        f"# {mod.upper()} archive member inventory, integrity and grid check",
        "",
        f"- Generated: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"- Archive: `{arch}` ({arch.stat().st_size:,} bytes = {arch.stat().st_size / 2 ** 30:.2f} GiB)",
        integrity_line,
        f"- Members: {len(rows)} total, {len(files)} regular files, {len(nonfile)} non-file",
        f"- Uncompressed size of regular files: {tot:,} bytes ({tot / 2 ** 30:.2f} GiB)",
        f"- Deep MAT check (all miCOMPRESSED elements inflated, Adler-32 verified, structure ends at EOF): "
        f"{len(files) - len(bad_mat)}/{len(files)} OK; failures: {bad_mat if bad_mat else 'none'}",
        f"- Variable sets (count): {dict(varsets)}",
        f"- Parsed recordings: {sum(keys.values())} (unique {len(keys)}); expected grid 450",
        f"- Typo-mapped: {[(r['name'], r['note']) for r in rows if r['parse_status'] == 'OK_TYPO_MAPPED']}",
        f"- Missing recordings: {len(missing)} {missing if missing else ''}",
        f"- Recordings outside the grid: {len(extra)} {extra if extra else ''}",
        f"- Duplicate recordings: {len(dups)} {dups if dups else ''}",
        f"- Unparsed file members: {len(unparsed)} {[r['name'] for r in unparsed] if unparsed else ''}",
        f"- Non-file members: {[r['name'] + ' (' + r['type'] + ')' for r in nonfile]}",
        f"- Extracted for inspection: {extracted}",
        "",
        f"**INTEGRITY {'OK' if integ_ok else ('FAILED' if integ_ok is False else 'not re-measured')}; "
        f"MAT CHECK {'OK' if not bad_mat else 'FAILED'}; "
        f"GRID {'COMPLETE: 450/450, no duplicates' if grid_ok else 'PROBLEMS FOUND (see above)'}**",
    ]
    part = out_md.with_name(out_md.name + ".partial")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(part, out_md)
    for ln in lines:
        log.info(ln)
    return 0 if (grid_ok and not bad_mat and integ_ok is not False) else 1


if __name__ == "__main__":
    sys.exit(main())
