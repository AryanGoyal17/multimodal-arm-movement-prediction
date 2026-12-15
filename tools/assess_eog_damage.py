"""EOG archive damage assessment (read-only on the archive).

Streams data/archive/EOG_ConvertedData.tar.gz once (own gzip reader: CRC32/ISIZE recorded, not raised),
and for every file member:
  - SHA-256 (compared with the E0 inventory),
  - every MAT element: full zlib decompression (Adler-32 checked by zlib), exact stream end, inner
    miMATRIX length; checking continues past a failing element.
For every failing element:
  - zlib prefix: the compressed stream is fed byte by byte (after a fast pass) so that every output byte
    zlib produces before the error is kept; input offset of the error;
  - deflate block map with an independent pure-Python inflater (its output must equal zlib's prefix):
    start of the block in which the error occurs; complete samples before that block and before the error;
  - inner variable header (name, class, dims, data tag) from the prefix;
  - signal plausibility around the cut (descriptive only).
Phase 2 (localization; fixed rules JUMP/FLAT/ZRUN below, set from the intact channels before use):
  - first implausible sample of the zlib prefix; the deflate symbol that produced it; zero runs in the
    compressed data;
  - a second read-only pass maps .gz byte offsets to tar offsets around the damage (stored 1:1 or compressed;
    4 KiB page alignment);
  - first damaged byte -> valid prefix = samples whose bytes all come from deflate symbols that end before it;
  - resync: block boundaries after the damage from which decoding (unknown 32 KiB history) runs block by block
    to the exact end of the stream; recovered tail = common suffix of all such candidates of the first cluster,
    placed by the known total length (reported only; not stored by the converter).
The damaged members are copied to data/tmp/eog_damage/ (development tests; deleted afterwards).

Outputs: reports/eog_damage_assessment.md, inventory/eog_damage_assessment.json,
         inventory/eog_element_check.csv (one row per element of every member).
Usage: .venv\\Scripts\\python.exe -I -u tools\\assess_eog_damage.py
"""
import csv
import datetime as dt
import hashlib
import json
import os
import struct
import sys
import tarfile
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "data" / "archive" / "EOG_ConvertedData.tar.gz"
PUBLISHED_MD5 = "5bfeec2eac0ecb66c342318a11d62f11"
INV = ROOT / "inventory" / "eog_archive_members.csv"
TMPD = ROOT / "data" / "tmp" / "eog_damage"
OUT_MD = ROOT / "reports" / "eog_damage_assessment.md"
OUT_JSON = ROOT / "inventory" / "eog_damage_assessment.json"
OUT_CSV = ROOT / "inventory" / "eog_element_check.csv"
CHUNK = 16 * 1024 * 1024
FS = 2500


class CheckedGunzip:
    """read() over a gzip stream; records CRC32/ISIZE per member instead of raising (as in inventory_emg_eog)."""

    def __init__(self, raw):
        self.raw, self.members, self.errors = raw, [], []
        self.out_total, self._buf, self._done = 0, bytearray(), False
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
                        fill(len(pend) + 1)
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
            fill(8)
            tcrc, tisz = struct.unpack("<II", pend[:8])
            pend = pend[8:]
            self.members.append({"crc_stored": f"0x{tcrc:08x}", "crc_computed": f"0x{crc:08x}",
                                 "isize_stored": tisz, "isize_computed_mod_2_32": isz % 2 ** 32,
                                 "uncompressed_bytes": isz,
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
        self.out_total += len(out)
        return out


class HashingReader:
    def __init__(self, f):
        self.f, self.md5, self.sha, self.n = f, hashlib.md5(), hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.f.read(size)
        self.md5.update(b)
        self.sha.update(b)
        self.n += len(b)
        return b


# ------------------------------------------------------------------------------- MAT elements
def mat_elements(buf):
    """Top-level elements of a little-endian Level-5 MAT file: list of (k, offset, type, nbytes)."""
    if len(buf) < 128 or buf[:6] != b"MATLAB" or buf[126:128] != b"IM":
        raise ValueError("not a little-endian Level-5 MAT file")
    out, off, k = [], 128, 0
    while off < len(buf):
        t, nb = struct.unpack("<II", buf[off:off + 8])
        if t >> 16 or off + 8 + nb > len(buf):
            raise ValueError(f"bad top-level tag at {off}")
        out.append((k, off, t, nb))
        off += 8 + nb
        k += 1
    return out


def parse_matrix_header(inner):
    """miMATRIX header from (possibly partial) decompressed bytes -> dict incl. data_start offset."""
    t, nb = struct.unpack("<II", inner[:8])
    if t != 14:
        raise ValueError(f"inner tag type {t} != miMATRIX")
    p, sub = 8, []
    for _ in range(3):  # array flags, dims, name
        st, snb = struct.unpack("<II", inner[p:p + 8])
        if st >> 16:
            small_n = st >> 16
            sub.append((st & 0xFFFF, bytes(inner[p + 4:p + 4 + small_n])))
            p += 8
        else:
            sub.append((st, bytes(inner[p + 8:p + 8 + snb])))
            p += 8 + snb + ((-snb) % 8)
    flags = struct.unpack("<II", sub[0][1][:8])
    dims = list(struct.unpack(f"<{len(sub[1][1]) // 4}i", sub[1][1]))
    name = sub[2][1].decode("ascii", "replace")
    dt_, dnb = struct.unpack("<II", inner[p:p + 8])
    return {"miMATRIX_nbytes": nb, "expected_total_bytes": 8 + nb, "class": flags[0] & 0xFF, "dims": dims,
            "name": name, "data_type": dt_, "data_nbytes": dnb, "data_start": p + 8}


def check_element(data):
    """Full check of one miCOMPRESSED element payload -> (status, inner_bytes or None, name)."""
    d = zlib.decompressobj()
    try:
        inner = d.decompress(data) + d.flush()
    except zlib.error as e:
        return f"FAIL: zlib error: {e}", None, ""
    if not d.eof:
        return "FAIL: zlib stream incomplete", None, ""
    if d.unused_data:
        return f"FAIL: {len(d.unused_data)} bytes after the zlib stream", None, ""
    t, nb = struct.unpack("<II", inner[:8])
    if t != 14 or nb != len(inner) - 8:
        return f"FAIL: inner tag {t}/{nb} vs {len(inner) - 8}", None, ""
    return "OK", inner, parse_matrix_header(inner)["name"]


def zlib_prefix(data):
    """Feed a zlib stream; return (all output produced before the error, input offset of the error, message)."""
    d, out, step = zlib.decompressobj(), bytearray(), 1 << 16
    for i in range(0, len(data), step):
        try:
            out += d.decompress(data[i:i + step])
        except zlib.error:
            d2, out2 = zlib.decompressobj(), bytearray()
            out2 += d2.decompress(data[:i])
            for j in range(i, min(i + step, len(data))):
                try:
                    out2 += d2.decompress(data[j:j + 1])
                except zlib.error as e:
                    return bytes(out2), j, str(e)
            raise RuntimeError("zlib error not reproduced byte by byte")
    return bytes(out), None, ""


# ------------------------------------------------------------------------------- pure-Python inflate
LBASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
LEXT = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
DBASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
         4097, 6145, 8193, 12289, 16385, 24577]
DEXT = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
CLORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]


class InflateError(Exception):
    pass


def build_table(lengths, kind):
    """LSB-first lookup table: entry = (symbol << 4) | length, 0 = invalid. Mirrors zlib's completeness rules."""
    maxl = max(lengths) if lengths else 0
    if maxl == 0:
        if kind == "codes":
            raise InflateError("invalid code lengths set")
        return [0] * 2, 1  # no codes (allowed for distances): any use is an error
    count = [0] * 16
    for L in lengths:
        count[L] += 1
    count[0] = 0
    left = 1
    for L in range(1, 16):
        left = (left << 1) - count[L]
        if left < 0:
            raise InflateError({"codes": "invalid code lengths set", "lens": "invalid literal/lengths set",
                                "dists": "invalid distances set"}[kind])
    if left > 0 and (kind == "codes" or maxl != 1):
        raise InflateError({"codes": "invalid code lengths set", "lens": "invalid literal/lengths set",
                            "dists": "invalid distances set"}[kind])
    nxt, code = [0] * 16, 0
    for L in range(1, 16):
        code = (code + count[L - 1]) << 1
        nxt[L] = code
    tab = [0] * (1 << maxl)
    for sym, L in enumerate(lengths):
        if L:
            c = nxt[L]
            nxt[L] += 1
            rev = int(f"{c:0{L}b}"[::-1], 2)
            for i in range(rev, 1 << maxl, 1 << L):
                tab[i] = (sym << 4) | L
    return tab, maxl


def inflate_trace(data, rec=None):
    """Raw deflate -> (output, blocks, error or None, error bit position). Stops at the first error.
    rec = (keep, list): symbols for which keep(bit_start, bit_end, out_start, out_end) is true are appended to the list
    as (bit_start, bit_end, out_start, out_end), bit_end exclusive; a stored block as ("S", first_payload_byte, out_start, out_end)."""
    n, pos, bb, bc = len(data), 0, 0, 0
    out = bytearray()
    blocks = []

    def refill(k):
        nonlocal pos, bb, bc
        while bc < k:
            if pos < n:
                bb |= data[pos] << bc
                pos += 1
                bc += 8
            else:
                raise InflateError("input exhausted")

    def bits(k):
        nonlocal bb, bc
        refill(k)
        v = bb & ((1 << k) - 1)
        bb >>= k
        bc -= k
        return v

    def sym(tab, maxl):
        nonlocal bb, bc, pos
        while bc < maxl and pos < n:
            bb |= data[pos] << bc
            pos += 1
            bc += 8
        e = tab[bb & ((1 << maxl) - 1)]
        L = e & 15
        if L == 0 or L > bc:
            return None
        bb >>= L
        bc -= L
        return e >> 4

    fixed_l = build_table([8] * 144 + [9] * 112 + [7] * 24 + [8] * 8, "lens")
    fixed_d = build_table([5] * 32, "dists")  # 30, 31 exist in the fixed code but are invalid (checked below)
    try:
        while True:
            bitpos = pos * 8 - bc
            final, btype = bits(1), bits(2)
            blk = {"index": len(blocks), "bit": bitpos, "out_start": len(out), "type": btype, "final": final}
            blocks.append(blk)
            if btype == 0:
                bb >>= bc % 8
                bc -= bc % 8
                ln, nln = bits(16), bits(16)
                if ln != (~nln & 0xFFFF):
                    raise InflateError("invalid stored block lengths")
                o0, p0 = len(out), pos - bc // 8
                while ln and bc:
                    out.append(bits(8))
                    ln -= 1
                if pos + ln > n:
                    raise InflateError("input exhausted")
                out += data[pos:pos + ln]
                pos += ln
                if rec is not None and len(out) > o0 and rec[0](p0 * 8, pos * 8, o0, len(out)):
                    rec[1].append(("S", p0, o0, len(out)))
            elif btype in (1, 2):
                if btype == 1:
                    (lt, lm), (dtb, dm) = fixed_l, fixed_d
                else:
                    hlit, hdist, hclen = bits(5) + 257, bits(5) + 1, bits(4) + 4
                    if hlit > 286 or hdist > 30:
                        raise InflateError("too many length or distance symbols")
                    cl = [0] * 19
                    for i in range(hclen):
                        cl[CLORDER[i]] = bits(3)
                    ct, cm = build_table(cl, "codes")
                    lens = []
                    while len(lens) < hlit + hdist:
                        s = sym(ct, cm)
                        if s is None:
                            raise InflateError("invalid code lengths set (bad code)")
                        if s < 16:
                            lens.append(s)
                        elif s == 16:
                            if not lens:
                                raise InflateError("invalid bit length repeat")
                            lens += [lens[-1]] * (3 + bits(2))
                        elif s == 17:
                            lens += [0] * (3 + bits(3))
                        else:
                            lens += [0] * (11 + bits(7))
                        if len(lens) > hlit + hdist:
                            raise InflateError("invalid bit length repeat")
                    if lens[256] == 0:
                        raise InflateError("invalid code -- missing end-of-block")
                    lt, lm = build_table(lens[:hlit], "lens")
                    dtb, dm = build_table(lens[hlit:], "dists")
                while True:
                    b0, o0 = pos * 8 - bc, len(out)
                    s = sym(lt, lm)
                    if s is None:
                        raise InflateError("invalid literal/length code")
                    if s < 256:
                        out.append(s)
                    elif s == 256:
                        break
                    else:
                        if s > 285:
                            raise InflateError("invalid literal/length code")
                        i = s - 257
                        length = LBASE[i] + (bits(LEXT[i]) if LEXT[i] else 0)
                        ds = sym(dtb, dm)
                        if ds is None or ds > 29:
                            raise InflateError("invalid distance code")
                        dist = DBASE[ds] + (bits(DEXT[ds]) if DEXT[ds] else 0)
                        if dist > len(out):
                            raise InflateError("invalid distance too far back")
                        if dist >= length:
                            st = len(out) - dist
                            out += out[st:st + length]
                        else:
                            for _ in range(length):
                                out.append(out[-dist])
                    if rec is not None and rec[0](b0, pos * 8 - bc, o0, len(out)):
                        rec[1].append((b0, pos * 8 - bc, o0, len(out)))
            else:
                raise InflateError("invalid block type")
            blk["out_end"] = len(out)
            if final:
                return bytes(out), blocks, None, pos * 8 - bc
    except InflateError as e:
        return bytes(out), blocks, str(e), pos * 8 - bc


# ------------------------------------------------------------------------------- localization (phase 2)
# Fixed rules (set before applying them to the damaged variables; reference values from the intact channels of the
# two damaged recordings: max |first difference| <= 1796, longest run of identical samples <= 40):
JUMP = 8192     # |x[i] - x[i-1]| > JUMP is implausible: the signals are low-passed (< ~49 Hz) at 2500 Hz, so by
                # Bernstein's inequality |x[i]-x[i-1]| <= 2*pi*49/2500*32767 ~ 4000 for any int16 signal
FLAT = 2500     # >= 1 s of identical consecutive samples is implausible
ZRUN = 4096     # a run of >= 4096 zero bytes in compressed data is damage (deflate output is never like that)
PAGE = 4096
RESYNC_SCAN_BYTES = 262144
CLUSTER_BITS = 4096


def first_implausible(x):
    """First implausible sample of an int16 prefix by the fixed rules -> (sample, rule) or (None, None)."""
    x = x.astype(np.int64)
    cands = []
    j = np.flatnonzero(np.abs(np.diff(x)) > JUMP)
    if j.size:
        cands.append((int(j[0]) + 1, f"jump > {JUMP}"))
    ch = np.flatnonzero(np.diff(x) != 0)
    starts = np.concatenate([[0], ch + 1])
    lens = np.diff(np.concatenate([starts, [len(x)]]))
    k = np.flatnonzero(lens >= FLAT)
    if k.size:
        cands.append((int(starts[k[0]]), f"constant run >= {FLAT} samples"))
    return min(cands) if cands else (None, None)


def known_output_before(syms, bad_byte):
    """Output bytes produced only from input bytes < bad_byte (symbols in decode order)."""
    end, bad_bit = None, bad_byte * 8
    for e in syms:
        o0 = e[2]
        crossing = (e[1] + e[3] - e[2] > bad_byte) if e[0] == "S" else (e[1] > bad_bit)
        if end is not None and o0 != end and crossing:
            raise RuntimeError("symbol record not contiguous at the damaged byte")
        if e[0] == "S":
            _, p0, o0, o1 = e
            if p0 + (o1 - o0) <= bad_byte:
                end = o1
                continue
            end = o0 + max(0, bad_byte - p0)
            return end
        b0, b1, o0, o1 = e
        if b1 <= bad_bit:
            end = o1
        else:
            if end is None:
                raise RuntimeError("symbol record does not reach back to the damaged byte")
            return end
    raise RuntimeError("symbol record ends before the damaged byte")


def decode_from(data, p, max_blocks=None, max_out=None):
    """Raw deflate from bit p with an unknown 32 KiB history (back-references into it give 'unknown' bytes).
    -> dict(val, known, blocks, err, final, endbit)."""
    n, WIN = len(data), 32768
    pos, bb, bc = p // 8 + 1, data[p // 8] >> (p % 8), 8 - p % 8
    val, known, blocks = bytearray(WIN), bytearray(WIN), []

    def refill(k):
        nonlocal pos, bb, bc
        while bc < k:
            if pos < n:
                bb |= data[pos] << bc
                pos += 1
                bc += 8
            else:
                raise InflateError("input exhausted")

    def bits(k):
        nonlocal bb, bc
        refill(k)
        v = bb & ((1 << k) - 1)
        bb >>= k
        bc -= k
        return v

    def sym(tab, maxl):
        nonlocal bb, bc, pos
        while bc < maxl and pos < n:
            bb |= data[pos] << bc
            pos += 1
            bc += 8
        e = tab[bb & ((1 << maxl) - 1)]
        L = e & 15
        if L == 0 or L > bc:
            return None
        bb >>= L
        bc -= L
        return e >> 4

    fixed_l = build_table([8] * 144 + [9] * 112 + [7] * 24 + [8] * 8, "lens")
    fixed_d = build_table([5] * 32, "dists")
    err, final = None, 0
    try:
        while True:
            blocks.append(pos * 8 - bc)
            final, btype = bits(1), bits(2)
            if btype == 0:
                bb >>= bc % 8
                bc -= bc % 8
                ln, nln = bits(16), bits(16)
                if ln != (~nln & 0xFFFF):
                    raise InflateError("invalid stored block lengths")
                while ln and bc:
                    val.append(bits(8))
                    known.append(1)
                    ln -= 1
                if pos + ln > n:
                    raise InflateError("input exhausted")
                val += data[pos:pos + ln]
                known += b"\x01" * ln
                pos += ln
            elif btype in (1, 2):
                if btype == 1:
                    (lt, lm), (dtb, dm) = fixed_l, fixed_d
                else:
                    hlit, hdist, hclen = bits(5) + 257, bits(5) + 1, bits(4) + 4
                    if hlit > 286 or hdist > 30:
                        raise InflateError("too many length or distance symbols")
                    cl = [0] * 19
                    for i in range(hclen):
                        cl[CLORDER[i]] = bits(3)
                    ct, cm = build_table(cl, "codes")
                    lens = []
                    while len(lens) < hlit + hdist:
                        s = sym(ct, cm)
                        if s is None:
                            raise InflateError("invalid code lengths set (bad code)")
                        if s < 16:
                            lens.append(s)
                        elif s == 16:
                            if not lens:
                                raise InflateError("invalid bit length repeat")
                            lens += [lens[-1]] * (3 + bits(2))
                        elif s == 17:
                            lens += [0] * (3 + bits(3))
                        else:
                            lens += [0] * (11 + bits(7))
                        if len(lens) > hlit + hdist:
                            raise InflateError("invalid bit length repeat")
                    if lens[256] == 0:
                        raise InflateError("invalid code -- missing end-of-block")
                    lt, lm = build_table(lens[:hlit], "lens")
                    dtb, dm = build_table(lens[hlit:], "dists")
                while True:
                    s = sym(lt, lm)
                    if s is None:
                        raise InflateError("invalid literal/length code")
                    if s < 256:
                        val.append(s)
                        known.append(1)
                    elif s == 256:
                        break
                    else:
                        if s > 285:
                            raise InflateError("invalid literal/length code")
                        i = s - 257
                        length = LBASE[i] + (bits(LEXT[i]) if LEXT[i] else 0)
                        ds = sym(dtb, dm)
                        if ds is None or ds > 29:
                            raise InflateError("invalid distance code")
                        dist = DBASE[ds] + (bits(DEXT[ds]) if DEXT[ds] else 0)
                        st = len(val) - dist
                        if dist >= length:
                            val += val[st:st + length]
                            known += known[st:st + length]
                        else:
                            for _ in range(length):
                                val.append(val[-dist])
                                known.append(known[-dist])
            else:
                raise InflateError("invalid block type")
            if final or (max_blocks and len(blocks) >= max_blocks) or (max_out and len(val) - WIN >= max_out):
                break
    except InflateError as e:
        err = str(e)
    return {"val": val[WIN:], "known": known[WIN:], "blocks": blocks, "err": err, "final": final,
            "endbit": pos * 8 - bc}


def gz_map(regions):
    """Second read-only pass: map gz byte offsets to tar byte offsets inside the given tar regions.
    regions: {name: (tar_lo, tar_hi)} -> {name: [(gz_offset, tar_offset_before, n_output_bytes), ...]}."""
    d = zlib.decompressobj(31)
    t_out, fed, CH, MARGIN = 0, 0, 1 << 20, 1 << 16
    tail = b""
    res = {}
    pending = sorted(regions.items(), key=lambda kv: kv[1][0])
    with open(ARCH, "rb") as f:
        while pending:
            name, (lo, hi) = pending[0]
            if t_out < lo - MARGIN:      # fast forward, output bounded so that it never passes lo - MARGIN
                if not tail:
                    tail = f.read(CH)
                    if not tail:
                        raise RuntimeError("archive ended before the region " + name)
                    fed += len(tail)
                t_out += len(d.decompress(tail, lo - MARGIN - t_out))
                tail = d.unconsumed_tail
                continue
            rec = []
            while t_out < hi:            # one gz byte at a time; g = offset of that byte in the .gz file
                if tail:
                    b, tail = tail[:1], tail[1:]
                    g = fed - len(tail) - 1
                else:
                    b = f.read(1)
                    if not b:
                        raise RuntimeError("archive ended inside the region " + name)
                    fed += 1
                    g = fed - 1
                o = d.decompress(b)
                if t_out + len(o) > lo:
                    rec.append((g, t_out, len(o)))
                t_out += len(o)
            res[name] = rec
            pending.pop(0)
    return res


def gz_of_tar(rec, t):
    for g, t0, n in rec:
        if t0 <= t < t0 + n:
            return g, n
    raise RuntimeError(f"tar offset {t} not in the mapped region")


def localize_part1(d, buf):
    """Zero run, first implausible sample, symbol record around it. Adds keys to d; returns symbols."""
    off, nb = d["element_offset"], d["compressed_bytes"]
    data = buf[off + 8:off + 8 + nb]
    deflate = data[2:]
    prefix, err_in, _ = zlib_prefix(data)
    ds = d["inner_header"]["data_start"]
    x = np.frombuffer(prefix[ds:ds + 2 * ((len(prefix) - ds) // 2)], dtype="<i2")
    s_bad, rule = first_implausible(x)
    a = np.frombuffer(deflate, dtype=np.uint8)
    z = (a == 0).astype(np.int8)
    dz = np.diff(np.concatenate([[0], z, [0]]))
    zs, ze = np.flatnonzero(dz == 1), np.flatnonzero(dz == -1)
    long_ = [(int(s), int(e - s)) for s, e in zip(zs, ze) if e - s >= ZRUN and s + 2 <= (err_in or nb)]
    loc = {"first_implausible_sample": s_bad, "first_implausible_rule": rule,
           "deflate_offset_in_member": off + 10, "tar_offset_deflate_start": d["tar_offset_member_data"] + off + 10}
    if long_:
        zs0, zl = long_[0]
        loc["zero_run"] = {"deflate_byte": zs0, "length": zl, "pages": zl / PAGE,
                           "member_offset": off + 10 + zs0, "member_offset_mod_4096": (off + 10 + zs0) % PAGE,
                           "tar_offset": loc["tar_offset_deflate_start"] + zs0}
    if s_bad is None and not long_:
        raise RuntimeError(f"{d['canonical_id']}: no implausible sample and no zero run: damage not located")
    o_bad = ds + 2 * s_bad if s_bad is not None else None
    W = 65536   # symbols are recorded within +-64 KiB (output) / +-64 KiB (input) of the two indicators
    win = []
    if o_bad is not None:
        win.append(("out", o_bad - W, o_bad + W))
    if long_:
        win.append(("bit", (long_[0][0] - W) * 8, (long_[0][0] + W) * 8))
    def keep(b0, b1, o0, o1):
        return any((o0 < hi and o1 > lo) if kind == "out" else (b0 < hi and b1 > lo) for kind, lo, hi in win)
    syms = []
    t0 = time.time()
    inflate_trace(deflate, rec=(keep, syms))
    loc["symbol_trace_seconds"] = round(time.time() - t0, 1)
    if o_bad is not None:
        e = next(e for e in syms if e[0] != "S" and e[2] <= o_bad < e[3])
        loc["first_implausible_symbol"] = {"bit_start": e[0], "bit_end": e[1], "out_start": e[2], "out_end": e[3],
                                           "deflate_byte": e[0] // 8}
    d["localization"] = loc
    return syms, deflate


def localize_part2(d, syms, deflate, gzrec):
    """First damaged byte, valid prefix, resync and recoverable tail."""
    loc = d["localization"]
    ds, T = d["inner_header"]["data_start"], d["T"]
    expected = d["inner_header"]["expected_total_bytes"]
    base = loc["tar_offset_deflate_start"]
    if "zero_run" in loc:
        zr = loc["zero_run"]
        g0, n0 = gz_of_tar(gzrec, zr["tar_offset"])
        g1, _ = gz_of_tar(gzrec, zr["tar_offset"] + zr["length"] - 1)
        zr["gz_bytes_encoding_the_run"] = g1 - g0 + 1
        zr["gz_offset"] = g0
        zr["in_gz_as"] = "stored 1:1" if g1 - g0 + 1 >= zr["length"] else "compressed (deflate symbols)"
        first_bad = zr["deflate_byte"]
        loc["first_damaged_byte_rule"] = "start of the zero run"
        resync_from = zr["deflate_byte"] + zr["length"]
    else:
        fb = loc["first_implausible_symbol"]["deflate_byte"]
        g, n = gz_of_tar(gzrec, base + fb)
        gp = g - g % PAGE
        pre = [r for r in gzrec if gp <= r[0] <= g]
        if n != 1 or len(pre) != g - gp + 1 or any(r[2] != 1 for r in pre):
            raise RuntimeError("damaged byte is not inside stored (1:1) gzip data back to its 4 KiB page start")
        first_bad = fb - (g - gp)
        loc["gz_page"] = {"gz_offset_first_implausible_symbol_byte": g, "gz_page_start": gp, "gz_page_start_mod_4096": gp % PAGE,
                          "bytes_from_page_start": g - gp, "stored_1to1_around": True}
        loc["first_damaged_byte_rule"] = "start of the 4 KiB .gz page holding the first byte of the symbol that produced the first implausible sample"
        resync_from = first_bad
    loc["first_damaged_deflate_byte"] = first_bad
    loc["first_damaged_tar_offset"] = base + first_bad
    known_end = known_output_before(syms, first_bad)
    loc["valid_output_bytes"] = known_end
    loc["valid_samples"] = max(0, (known_end - ds) // 2)
    # ---- resync: block boundaries after the damage from which decoding runs to the exact end of the stream
    t0 = time.time()
    lo, hi = resync_from * 8, min(len(deflate) - 4, resync_from + RESYNC_SCAN_BYTES) * 8
    surv = []
    for p in range(lo, hi):
        if surv and p - surv[0] > CLUSTER_BITS:
            break
        r = decode_from(deflate, p, max_blocks=4, max_out=200000)
        if r["err"] is None and not r["final"] and len(r["blocks"]) >= 4:
            surv.append(p)
    rs = {"scan_from_deflate_byte": resync_from, "cluster": surv, "candidates": []}
    outs = []
    for p in surv:
        r = decode_from(deflate, p)
        exact = r["err"] is None and r["final"] == 1 and (r["endbit"] + 7) // 8 == len(deflate) - 4
        rs["candidates"].append({"bit": p, "blocks": len(r["blocks"]), "err": r["err"], "exact_end": exact,
                                 "out": len(r["val"]), "unknown": len(r["known"]) - r["known"].count(1)})
        if exact:
            outs.append(r)
    rs["seconds"] = round(time.time() - t0, 1)
    if outs:
        m = min(len(r["val"]) for r in outs)
        tail = bytes(outs[0]["val"][-m:])
        ktail = bytes(outs[0]["known"][-m:])
        agree = all(bytes(r["val"][-m:]) == tail and bytes(r["known"][-m:]) == ktail for r in outs)
        start = expected - m
        s0 = -(-(start - ds) // 2)                      # first sample fully inside the recovered output
        kb = np.frombuffer(ktail, dtype=np.uint8)[(ds + 2 * s0) - start:]
        kb = kb[: 2 * (T - s0)].reshape(-1, 2).min(1) == 1
        xv = np.frombuffer(tail[(ds + 2 * s0) - start:(ds + 2 * s0) - start + 2 * (T - s0)], dtype="<i2")
        s_imp, rule = first_implausible(xv)
        rs.update(exact_candidates=len(outs), common_suffix_agrees=agree, recovered_output_bytes=m,
                  recovered_inner_byte_start=start, recovered_first_sample=s0,
                  recovered_samples=int(T - s0), recovered_known_samples=int(kb.sum()),
                  recovered_max_abs_diff=int(np.abs(np.diff(xv.astype(np.int64))).max()),
                  recovered_first_implausible=None if s_imp is None else s0 + s_imp, recovered_implausible_rule=rule,
                  resync_deflate_byte=[c["bit"] for c in rs["candidates"] if c["exact_end"] and c["out"] == m][0] // 8)
        rs["recoverable"] = bool(agree and s_imp is None and rs["recovered_known_samples"] == rs["recovered_samples"])
    else:
        rs["recoverable"] = False
    loc["resync"] = rs
    v = loc["valid_samples"]
    s_rec = rs.get("recovered_first_sample") if rs["recoverable"] else T
    loc["lost_samples_with_recovery"] = [v, s_rec]
    loc["trials_cue_window_touching_lost_prefix_only"] = sum(1 for c in d["_trials"] if (c - 1) + 8 * FS > v)
    loc["trials_cue_window_touching_lost_with_recovery"] = sum(
        1 for c in d["_trials"] if (c - 1) + 8 * FS > v and (c - 1) - 2 * FS < s_rec)


# ------------------------------------------------------------------------------- analysis
def analyze(member, buf, k, off, nb, clab, trials):
    data = buf[off + 8:off + 8 + nb]
    res = {"member": member, "element": k, "element_offset": off, "compressed_bytes": nb}
    prefix, err_in, msg = zlib_prefix(data)
    res.update(zlib_error=msg, zlib_error_input_offset=err_in, zlib_prefix_bytes=len(prefix),
               zlib_error_fraction_of_compressed=round(err_in / nb, 6) if err_in is not None else None)
    hdr = parse_matrix_header(prefix)
    res["inner_header"] = hdr
    T = hdr["dims"][0]
    ds = hdr["data_start"]
    if not (hdr["class"] == 10 and hdr["data_type"] == 3 and hdr["dims"][1:] == [1] and hdr["data_nbytes"] == 2 * T):
        res["header_problem"] = "not an int16 (T,1) variable with a 2T-byte data element"
    if data[0] & 0x0F != 8 or data[1] & 0x20:
        res["zlib_header_problem"] = "unexpected zlib header"
    t0 = time.time()
    out, blocks, perr, pbit = inflate_trace(data[2:])
    res["pure_python_seconds"] = round(time.time() - t0, 1)
    m = min(len(out), len(prefix))
    res["pure_python_error"] = perr
    res["pure_python_output_bytes"] = len(out)
    res["pure_python_equals_zlib_prefix"] = out[:m] == prefix[:m]
    res["pure_python_common_bytes"] = m
    res["n_blocks_started"] = len(blocks)
    err_block = blocks[-1]
    res["error_block"] = {k_: err_block[k_] for k_ in ("index", "bit", "out_start", "type", "final")}
    res["error_bit_in_deflate"] = pbit
    res["error_block_completed_blocks_before"] = sum("out_end" in b for b in blocks)
    res["block_types_seen"] = sorted({b["type"] for b in blocks})
    res["median_block_output_bytes"] = int(np.median([b["out_end"] - b["out_start"] for b in blocks if "out_end" in b])) if len(blocks) > 1 else None
    n_prefix = (len(prefix) - ds) // 2
    n_block = (err_block["out_start"] - ds) // 2
    res.update(T=T, clab=clab, samples_before_zlib_error=n_prefix, samples_before_error_block=n_block,
               samples_between_block_start_and_error=n_prefix - n_block,
               missing_from_block_start=T - n_block, valid_fraction_block_rule=round(n_block / T, 6),
               cut_time_s_block_rule=round(n_block / FS, 4), recording_duration_s=T / FS)
    x = np.frombuffer(prefix[ds:ds + 2 * n_prefix], dtype="<i2").astype(np.int64)
    dx = np.abs(np.diff(x))
    q = float(np.percentile(dx[: max(1, n_block - 1)], 99.99)) if n_block > 2 else None

    def mx(a, b):
        a, b = max(a, 1), min(b, len(x))
        return int(np.abs(np.diff(x[a - 1:b])).max()) if b - a >= 1 else None
    res["plausibility"] = {
        "p99_99_abs_diff_before_block": q,
        "max_abs_diff_last_1s_before_block": mx(n_block - FS, n_block),
        "max_abs_diff_block_start_to_zlib_error": mx(n_block, n_prefix),
        "abs_max_sample_before_block": int(np.abs(x[:n_block]).max()) if n_block else None,
        "abs_max_sample_block_start_to_error": int(np.abs(x[n_block:n_prefix]).max()) if n_prefix > n_block else None,
    }
    # trials whose [cue - 2 s, cue + 8 s) window reaches the missing part (block rule)
    lost0 = n_block  # 0-based first missing sample
    res["trials_total"] = len(trials)
    res["trials_window_touching_missing"] = sum(1 for c in trials if (c - 1) + 8 * FS > lost0)
    res["trials_cue_in_missing"] = sum(1 for c in trials if c - 1 >= lost0)
    res["first_trial_touching_missing"] = next((i + 1 for i, c in enumerate(sorted(trials)) if (c - 1) + 8 * FS > lost0), None)
    return res


def main():
    t_start = time.time()
    TMPD.mkdir(parents=True, exist_ok=True)
    with open(INV, newline="", encoding="utf-8") as f:
        inv = {r["name"]: r for r in csv.DictReader(f) if r["type"] == "file"}
    trials_by = {}
    with open(ROOT / "data" / "cache" / "eeg_250hz" / "trials.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            trials_by.setdefault(r["recording_id"], []).append(int(r["cue_sample_orig"]))
    rows, damaged, sha_mismatch, n_files = [], [], [], 0
    total = ARCH.stat().st_size
    with open(ARCH, "rb", buffering=0) as fh:
        raw = HashingReader(fh)
        gz = CheckedGunzip(raw)
        tf = tarfile.open(fileobj=gz, mode="r|", bufsize=8 * 1024 * 1024)
        for ti in tf:
            if not ti.isfile():
                continue
            n_files += 1
            buf = tf.extractfile(ti).read()
            sha = hashlib.sha256(buf).hexdigest()
            iv = inv.get(ti.name)
            if iv is None or sha != iv["sha256"] or len(buf) != ti.size:
                sha_mismatch.append(ti.name)
            cid = iv["canonical_id"] if iv else ""
            els = mat_elements(buf)
            fails = []
            clabs = None
            for k, off, t, nb in els:
                if t == 15:
                    st, inner, name = check_element(buf[off + 8:off + 8 + nb])
                else:
                    st, inner, name = "FAIL: uncompressed top-level element (unexpected)", None, ""
                rows.append({"member": ti.name, "canonical_id": cid, "element": k, "offset": off, "type": t,
                             "compressed_bytes": nb, "variable": name, "status": st,
                             "inner_bytes": len(inner) if inner is not None else ""})
                if st != "OK":
                    fails.append((k, off, nb))
            if fails:
                (TMPD / Path(ti.name).name).write_bytes(buf)
                import scipy.io as sio  # only for the clab of the damaged member (nfo loads fine)
                nfo = sio.loadmat(TMPD / Path(ti.name).name, variable_names=["nfo"], squeeze_me=True,
                                  chars_as_strings=True)["nfo"]
                clabs = [str(c) for c in np.atleast_1d(nfo["clab"].item())]
                for k, off, nb in fails:
                    hdr_name = parse_matrix_header(zlib_prefix(buf[off + 8:off + 8 + nb])[0])["name"]
                    ch = int(hdr_name[2:]) if hdr_name.startswith("ch") else None
                    a = analyze(ti.name, buf, k, off, nb, clabs[ch - 1] if ch else "", trials_by.get(cid, []))
                    a["canonical_id"] = cid
                    a["tar_offset_member_data"] = ti.offset_data
                    a["member_size"] = ti.size
                    damaged.append(a)
                    print(f"DAMAGED {ti.name} element {k} ({hdr_name}): {a['zlib_error']}; samples before error "
                          f"{a['samples_before_zlib_error']}, before error block {a['samples_before_error_block']} of {a['T']}",
                          flush=True)
            del buf
            if n_files % 25 == 0:
                el = time.time() - t_start
                print(f"[{n_files}/450] {raw.n / 1e9:.2f}/{total / 1e9:.2f} GB, {el / 60:.1f} min", flush=True)
        for _ in iter(lambda: gz.read(CHUNK), b""):
            pass
        rest = fh.read()
        raw.md5.update(rest)
        raw.n += len(rest)
    # ---- phase 2: localization, valid prefix, gz mapping, resync (read-only; second pass over the archive)
    parts = {}
    for d in damaged:
        d["_trials"] = trials_by.get(d["canonical_id"], [])
        buf = (TMPD / Path(d["member"]).name).read_bytes()
        if hashlib.sha256(buf).hexdigest() != inv[d["member"]]["sha256"]:
            raise RuntimeError(f"copy of {d['member']} in {TMPD} differs from the inventory hash")
        parts[d["canonical_id"]] = localize_part1(d, buf)
        print(f"LOCATE-1 {d['canonical_id']}: {json.dumps(d['localization'])}", flush=True)
    regions = {}
    for d in damaged:
        loc = d["localization"]
        if "zero_run" in loc:
            t = loc["zero_run"]["tar_offset"]
            regions[d["canonical_id"]] = (t - 8192, t + loc["zero_run"]["length"] + 8192)
        else:
            t = loc["tar_offset_deflate_start"] + loc["first_implausible_symbol"]["deflate_byte"]
            regions[d["canonical_id"]] = (t - 8192, t + 8192)
    t0 = time.time()
    gzrecs = gz_map(regions)
    print(f"gz map pass {time.time() - t0:.0f} s", flush=True)
    for d in damaged:
        syms, deflate = parts.pop(d["canonical_id"])
        localize_part2(d, syms, deflate, gzrecs[d["canonical_id"]])
        d.pop("_trials")
        print(f"LOCATE-2 {d['canonical_id']}: {json.dumps(d['localization'])}", flush=True)
    integ = {"archive": str(ARCH.relative_to(ROOT)), "archive_bytes": total, "bytes_read": raw.n,
             "md5": raw.md5.hexdigest(), "sha256": raw.sha.hexdigest(), "published_md5": PUBLISHED_MD5,
             "gzip_members": gz.members, "gzip_errors": gz.errors, "file_members": n_files,
             "sha256_mismatch_vs_E0_inventory": sha_mismatch}
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_el = len(rows)
    bad = [r for r in rows if r["status"] != "OK"]
    per_member_bad = sorted({r["member"] for r in bad})
    summary = {"run": dt.datetime.now().isoformat(timespec="seconds"), "minutes": round((time.time() - t_start) / 60, 1),
               "integrity": integ, "elements_checked": n_el, "elements_failed": len(bad),
               "members_with_failures": per_member_bad, "damaged": damaged}
    OUT_JSON.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_md(summary, rows)
    print(f"elements {n_el}, failed {len(bad)} in {per_member_bad}; md5 {integ['md5']}; "
          f"gzip {gz.members}; minutes {summary['minutes']}")
    return 0


def write_md(s, rows):
    ig = s["integrity"]
    gm = ig["gzip_members"][0] if ig["gzip_members"] else {}
    L = ["# EOG archive damage assessment", "",
         f"Run {s['run']} ({s['minutes']} min), tools/assess_eog_damage.py, read-only on the archive.", "",
         "## Archive", "",
         f"- {ig['archive']}: {ig['archive_bytes']} bytes, read {ig['bytes_read']}; MD5 {ig['md5']} "
         f"(published {ig['published_md5']}); SHA-256 {ig['sha256']}.",
         f"- gzip: {len(ig['gzip_members'])} member(s); CRC32 stored {gm.get('crc_stored')} vs computed {gm.get('crc_computed')} "
         f"({'OK' if gm.get('crc_ok') else 'MISMATCH'}); ISIZE {'OK' if gm.get('isize_ok') else 'MISMATCH'}; "
         f"structural errors: {ig['gzip_errors'] or 'none'}.",
         f"- File members: {ig['file_members']}; SHA-256 differing from the E0 inventory: {ig['sha256_mismatch_vs_E0_inventory'] or 'none'}.",
         "", "## Every MAT element of every member", "",
         f"- Elements checked: {s['elements_checked']} (full zlib decompression with Adler-32, exact stream end, inner "
         f"miMATRIX length); failed: {s['elements_failed']}.",
         f"- Members with a failing element: {s['members_with_failures']}.", ""]
    for m in s["members_with_failures"]:
        L.append(f"- {m}: " + "; ".join(f"element {r['element']} {r['variable'] or '?'} {r['status']}"
                                        for r in rows if r["member"] == m))
    L += ["", "Per-element table: inventory/eog_element_check.csv.", "", "## Damaged variables", ""]
    for d in s["damaged"]:
        h, p = d["inner_header"], d["plausibility"]
        L += [f"### {d['canonical_id']} ({d['member']}), element {d['element']} = {h['name']} ({d['clab']})", "",
              f"- Variable: class {h['class']} (int16), dims {h['dims']}, data {h['data_nbytes']} bytes; expected "
              f"decompressed size {h['expected_total_bytes']} bytes; compressed {d['compressed_bytes']} bytes.",
              f"- zlib: '{d['zlib_error']}' at compressed byte {d['zlib_error_input_offset']} of {d['compressed_bytes']} "
              f"({100 * d['zlib_error_fraction_of_compressed']:.2f} %); {d['zlib_prefix_bytes']} bytes decompressed before the error.",
              f"- Samples zlib decompresses before the error (upper bound, not a valid count): {d['samples_before_zlib_error']} of {d['T']} "
              f"({100 * d['samples_before_zlib_error'] / d['T']:.2f} %).",
              f"- Deflate block map (independent pure-Python inflater; its output equals zlib's prefix: "
              f"{d['pure_python_equals_zlib_prefix']} over {d['pure_python_common_bytes']} bytes; its error: '{d['pure_python_error']}'): "
              f"{d['n_blocks_started']} blocks started, block types {d['block_types_seen']}, median block output "
              f"{d['median_block_output_bytes']} bytes. The error occurs in block {d['error_block']['index']} "
              f"(type {d['error_block']['type']}), which starts at output byte {d['error_block']['out_start']}.",
              f"- Upper bound, not a valid count (see Localization): samples from blocks that decoded without a "
              f"structural error up to the error block: {d['samples_before_error_block']} of {d['T']} ({100 * d['valid_fraction_block_rule']:.2f} %; "
              f"cut at {d['cut_time_s_block_rule']:.3f} s of {d['recording_duration_s']:.1f} s). Samples between that block "
              f"start and the error: {d['samples_between_block_start_and_error']}.",
              f"- Plausibility (descriptive): 99.99th percentile of |first difference| before the block "
              f"{p['p99_99_abs_diff_before_block']}; max in the last 1 s before the block {p['max_abs_diff_last_1s_before_block']}; "
              f"max between block start and error {p['max_abs_diff_block_start_to_zlib_error']}; max |sample| before the "
              f"block {p['abs_max_sample_before_block']}, between block start and error {p['abs_max_sample_block_start_to_error']}.",
              f"- Trials of this recording: {d['trials_total']}; window [cue - 2 s, cue + 8 s) reaching the missing part: "
              f"{d['trials_window_touching_missing']} (first: trial {d['first_trial_touching_missing']} in cue order); "
              f"cue inside the missing part: {d['trials_cue_in_missing']} (counts for the upper bound above).", ""]
        L += md_localization(d)
    L += md_conclusions(s)
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def md_localization(d):
    loc, T = d["localization"], d["T"]
    rs = loc["resync"]
    L = ["#### Localization, valid prefix, recoverable tail", ""]
    L.append(f"- First implausible sample of the zlib prefix: {loc['first_implausible_sample']} "
             f"(rule: {loc['first_implausible_rule']})." if loc["first_implausible_sample"] is not None else
             "- No implausible sample by the jump/flat rules.")
    if "first_implausible_symbol" in loc:
        fs = loc["first_implausible_symbol"]
        L.append(f"  Produced by the deflate symbol at bits {fs['bit_start']}-{fs['bit_end'] - 1} (deflate byte {fs['deflate_byte']}), "
                 f"output bytes {fs['out_start']}-{fs['out_end'] - 1}.")
    if "zero_run" in loc:
        z = loc["zero_run"]
        L.append(f"- Zero run in the compressed data: {z['length']} bytes (= {z['pages']:g} x 4096) from deflate byte "
                 f"{z['deflate_byte']} = .mat file offset {z['member_offset']} (offset mod 4096 = {z['member_offset_mod_4096']}). "
                 f"In the .gz these zeros are {z['in_gz_as']} ({z['gz_bytes_encoding_the_run']} .gz bytes from .gz offset "
                 f"{z['gz_offset']}): they were already in the .mat file when the archive was compressed.")
    if "gz_page" in loc:
        g = loc["gz_page"]
        L.append(f"- In the .gz: the first byte of that symbol is .gz offset {g['gz_offset_first_implausible_symbol_byte']}, "
                 f"{g['bytes_from_page_start']} bytes after the 4 KiB page start {g['gz_page_start']} (mod 4096 = "
                 f"{g['gz_page_start_mod_4096']}), inside stored (1:1) gzip data: damage to the .gz file after it was "
                 f"made; the gzip CRC mismatch is consistent with it (the only damage found that postdates the archive).")
    L += [f"- First damaged byte ({loc['first_damaged_byte_rule']}): deflate byte {loc['first_damaged_deflate_byte']} "
          f"(tar offset {loc['first_damaged_tar_offset']}).",
          f"- **Valid prefix: {loc['valid_samples']} samples** (0-{loc['valid_samples'] - 1}; {loc['valid_samples'] / FS:.3f} s): "
          f"every byte of them comes from deflate symbols that end before the first damaged byte "
          f"({loc['valid_output_bytes']} output bytes incl. the 56-byte variable header). zlib decodes further, but that output comes "
          f"from damaged bytes. This is the count the converter stores (documented exception).",
          f"- Resync scan from deflate byte {rs['scan_from_deflate_byte']}: first cluster of block-boundary candidates (bits) "
          f"{rs['cluster']}; full decodes: " + "; ".join(
              f"{c['bit']}: {c['blocks']} blocks, {'exact end' if c['exact_end'] else 'NOT exact: ' + str(c['err'])}, "
              f"{c['out']} bytes, {c['unknown']} unknown" for c in rs["candidates"]) + f" ({rs['seconds']} s)."]
    if rs.get("recovered_samples") is not None:
        L.append(f"- Common suffix of the exact candidates: {rs['recovered_output_bytes']} bytes (agree: "
                 f"{rs['common_suffix_agrees']}), placed by the known total length at variable byte "
                 f"{rs['recovered_inner_byte_start']}: samples {rs['recovered_first_sample']}-{T - 1} "
                 f"({rs['recovered_samples']} samples, {rs['recovered_samples'] / FS:.1f} s; known {rs['recovered_known_samples']}); "
                 f"max |first difference| {rs['recovered_max_abs_diff']}; implausible by the fixed rules: "
                 f"{rs['recovered_first_implausible'] if rs['recovered_first_implausible'] is not None else 'none'}. "
                 f"Resync at deflate byte {rs['resync_deflate_byte']}.")
    lo, hi = loc["lost_samples_with_recovery"]
    L += [f"- **Recoverable after the damage: {'yes' if rs['recoverable'] else 'no'}.** "
          + (f"With the recovered tail, missing would be samples {lo}-{hi - 1} ({hi - lo} samples, {(hi - lo) / FS:.2f} s) "
             f"instead of {lo}-{T - 1} ({T - lo} samples). Not stored (decision 2026-12-15, see Conclusions)." if rs["recoverable"] else ""),
          f"- Trials whose [cue - 2 s, cue + 8 s) window touches missing samples: {loc['trials_cue_window_touching_lost_prefix_only']} "
          f"with the valid prefix only; {loc['trials_cue_window_touching_lost_with_recovery']} if the recovered tail were added.", ""]
    return L


TAIL_DECISION = ("- **Recovered tails: deliberately not stored (user decision 2026-12-15).** Both tails can be recovered by restart decoding (sub03_ses1_reaching_MI hEOG_L samples 9281508-10022499, 740992 samples; sub03_ses2_reaching_MI vEOG_U samples 618468-8427899, 7809432 samples), but the cache stores only checksum-verified data, so both channels keep only their verified prefixes and the rest stays marked missing. Why: no checksum covers the tails (each variable's zlib Adler-32 also covers the lost bytes), so the recovered part can be checked only structurally (block-by-block decode to the exact stream end, agreement of all restart candidates, placement by the known length, plausibility), not bit for bit; a back-reference that copied wrong bytes would not be caught by the plausibility rules. (The restart decode tracked back-references into the lost region and found none in either tail.) To be revisited with RawData (decision after 2026-12-21), which would allow both channels to be restored from the original recordings.")


def md_conclusions(s):
    L = ["## Conclusions", ""]
    for d in s["damaged"]:
        loc = d["localization"]
        how = ("zero bytes already in the .mat file when the archive was made (not a download or storage error of the .gz)"
               if "zero_run" in loc else "a damaged 4 KiB page of the .gz file, inside stored gzip data (consistent with the gzip CRC mismatch)")
        L.append(f"- {d['canonical_id']} {d['clab']} ({d['inner_header']['name']}): {how}; valid prefix "
                 f"{loc['valid_samples']} of {d['T']} samples; recoverable tail: "
                 + (f"samples {loc['resync']['recovered_first_sample']}-{d['T'] - 1}" if loc["resync"]["recoverable"] else "none") + ".")
    L += ["- Every other variable of these two files and every variable of the other 448 files decompresses with a valid "
          "Adler-32 (section 'Every MAT element').", TAIL_DECISION, ""]
    return L


if __name__ == "__main__":
    sys.exit(main())
