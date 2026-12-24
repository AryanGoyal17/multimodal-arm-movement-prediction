"""EEG preprocessing v1, stage 3: final eye removal, computed when the EEG is loaded.

    import sys; sys.path.insert(0, "preprocessing/EEG")
    import eye_final
    out = eye_final.load_eeg_clean("sub05_ses1_reaching_MI", "slow")      # band "slow" or "rhythm"
    out.data                 float64 (T, 61) uV: eye-cleaned and band-filtered; NaN where the EOG is missing
    out.eye_clean_available  bool (T,): EOG present (None when no eye removal is applied)
    out.settled              bool (T,): every filter settled (high-pass, EOG high-pass after a gap, band filter)
    out.channels, out.fs, out.lookahead_ms (88 ms, the cache's decimation FIR), out.filter_delay_ms

Inputs (read-only, checked): the stage 2 Part A outputs (data/processed/eeg_v1_stage2 = steps 1-5; config hash,
settings digest and every file's sha256), the EOG cache (H = hEOG_L - hEOG_R, V = vEOG_U - vEOG_D, as in stage 1)
and the starting weights in data/processed/eeg_v1_stage3 (learned on sessions 1-2 by `run_stage3.py weights`;
config hash and sha256 checked). Nothing is saved here: the cleaned EEG is computed on every call.

Methods (the stage 2 Part B functions of eye_compare.py, called unchanged):
  slow    causal Butterworth low-pass 3 Hz (order 4). C_120s: running weights for [1, H, V], one set for all
          frequencies, recursive least squares with 120 s memory on the broadband EEG; then the low-pass,
          restarted in every EOG-available run.
  rhythm  causal Butterworth band-pass 8-30 Hz (order 4). D_300s: EEG and EOG band-passed first, running weights
          in the band with 300 s memory - or no eye removal if D_300s failed the stage 3 safety test (the
          manifest written by `run_stage3.py manifest` records which).
Running weights: reset at the start of every recording and started from weights learned on other sessions
(session 1 <- session 2, session 2 <- session 1, session 3 <- sessions 1+2; never the recording's own session),
with information matrix N x that data's second moments of [1, H, V] (N = memory x fs). The output at time t uses
only weights learned from earlier samples (weights read out at 1 s window boundaries, because a spike window is
known only when it has ended); no update during spike windows, the high-pass settling, the EOG settling after a gap,
the band filter's settling (rhythm) or missing EOG. No labels are used. Only the H and V terms are subtracted.

Session 3 is the test session: load_eeg_clean refuses it unless allow_test_session=True. Importing this module
installs an audit hook that refuses to open any session-3 data file (except inside such an explicit call) and any
file in data/sealed/ (always). In a process where another stage's guard forbids session 3, it stays refused.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.signal as ss
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_io  # noqa: E402
import eye  # noqa: E402
import eye_compare  # noqa: E402
import filters  # noqa: E402
import spikes  # noqa: E402
import stage2  # noqa: E402
import to_250hz  # noqa: E402

STAGE3_CONFIG = eeg_io.EEG_DIR / "config_stage3.yaml"
CODE_FILES = ("EEG/eye_final.py", "EEG/run_stage3.py", "EEG/eye_compare.py", "EEG/stage2.py")
BANDS = ("slow", "rhythm")
METHOD_RE = re.compile(r"^(C|D)_(\d+)s$")
TOP_KEYS = {"version", "base", "paths", "run", "bands", "start_weights", "safety", "delay", "tests"}


class SealedFileError(PermissionError):
    """A file in data/sealed/ was about to be opened."""


def read_stage3_config(path: Path = STAGE3_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        s3 = yaml.safe_load(f)
    if not isinstance(s3, dict) or s3.get("version") != "eeg_v1_stage3":
        raise eeg_io.InputError(f"{path}: not an eeg_v1_stage3 config")
    if set(s3) != TOP_KEYS:
        raise eeg_io.InputError(f"{path}: top-level keys {sorted(s3)}, expected {sorted(TOP_KEYS)}")
    if s3["base"] != stage2.STAGE2_CONFIG.name:
        raise eeg_io.InputError(f"{path}: base must be {stage2.STAGE2_CONFIG.name}")
    return s3


# ------------------------------------------------------------------------------------------------ guard
def _norm(p) -> str:
    return os.path.abspath(os.fspath(p)).replace("\\", "/").lower()


_S3 = read_stage3_config()
TEST_SESSION = int(_S3["run"]["test_session"])
_DATA = _norm(eeg_io.ROOT / "data")
_SEALED = _norm(eeg_io.ROOT / _S3["paths"]["sealed"])
if not _SEALED.startswith(_DATA + "/"):
    raise eeg_io.InputError("paths.sealed must lie under data/")
_GUARD = {"allow_test": 0}
OPENED: list = []                                   # every data file opened in this process (lower-case paths)


def _audit(event, args):
    if event != "open" or not args:
        return
    p = args[0]
    if isinstance(p, os.PathLike):
        p = os.fspath(p)
    if isinstance(p, bytes):
        p = p.decode(errors="replace")
    if not isinstance(p, str):
        return                                      # integer file descriptors: the path was checked when opened
    low = os.path.abspath(p).replace("\\", "/").lower()
    if not low.startswith(_DATA + "/"):
        return
    if low == _SEALED or low.startswith(_SEALED + "/"):
        raise SealedFileError(f"refused to open a file in data/sealed/: {p}")
    m = eeg_io.SES_IN_PATH_RE.search(low)
    if m and int(m.group(1)) == TEST_SESSION and _GUARD["allow_test"] == 0:
        raise eeg_io.ForbiddenSessionError(f"refused to open a session-{TEST_SESSION} file: {p}")
    OPENED.append(low)


sys.addaudithook(_audit)


@contextlib.contextmanager
def _test_session_open(enabled: bool):
    if enabled:
        _GUARD["allow_test"] += 1
    try:
        yield
    finally:
        if enabled:
            _GUARD["allow_test"] -= 1


def opened_forbidden(paths=None) -> list:
    """Data files of the test session or in data/sealed/ among `paths` (default: all opened in this process)."""
    out = []
    for p in (OPENED if paths is None else paths):
        low = str(p).replace("\\", "/").lower()
        m = eeg_io.SES_IN_PATH_RE.search(low)
        if low.startswith(_SEALED) or "/sealed/" in low or (m and int(m.group(1)) == TEST_SESSION):
            out.append(low)
    return out


# ------------------------------------------------------------------------------------------------ helpers
def parse_method(method: str):
    if method == "none":
        return "none", None
    m = METHOD_RE.match(method)
    if not m:
        raise eeg_io.InputError(f"unknown eye-removal method {method!r}")
    return m.group(1), float(m.group(2))


def group_delay_ms(sos: np.ndarray, fs: float, freqs) -> np.ndarray:
    """Group delay (ms) of a second-order-section filter at the given frequencies (Hz)."""
    w = np.asarray(freqs, dtype=np.float64)
    tot = np.zeros(w.size)
    for sec in sos:
        _, g = ss.group_delay((sec[:3], sec[3:]), w=w, fs=fs)
        tot += g
    return tot * 1000.0 / fs


def band_delay(sos: np.ndarray, fs: float, spec: dict) -> dict:
    at = [float(f) for f in spec["at_hz"]]
    lo, hi = (float(v) for v in spec["passband_hz"])
    if not 0 < lo < hi < fs / 2:
        raise eeg_io.InputError(f"delay passband {spec['passband_hz']}")
    g_at = group_delay_ms(sos, fs, at)
    g_pb = group_delay_ms(sos, fs, np.linspace(lo, hi, 291))
    return {"group_delay_ms_at_hz": {f"{f:g}": round(float(v), 1) for f, v in zip(at, g_at)},
            "passband_hz": [lo, hi], "group_delay_ms_passband_range": [round(float(g_pb.min()), 1),
                                                                        round(float(g_pb.max()), 1)]}


def start_key(sessions) -> str:
    return "from_ses" + "".join(str(int(s)) for s in sorted(sessions))


# ------------------------------------------------------------------------------------------------ environment
class Stage3:
    """Configs, stage 2 outputs and checks; one per process (get_env())."""

    def __init__(self):
        _, cfg_a, cfg_b = stage2.load_configs()
        s3 = read_stage3_config()
        self.cfg_a, self.cfg_b, self.s3 = cfg_a, cfg_b, s3
        cfg = copy.deepcopy(cfg_b)
        cfg["stage"] = "stage3"
        cfg["stage3"] = copy.deepcopy(s3)
        self.cfg = cfg
        self.config_hash = eeg_io.config_hash(cfg)
        self.s2 = stage2.Stage2(cfg_a)                         # Part A outputs (config hash checked on use)
        self.ctx = self.s2.ctx
        self.pb = SimpleNamespace(ctx=self.ctx, pb=cfg_b["part_b"])   # what the Part B functions read
        self.fs, self.win = self.ctx.fs, self.ctx.win
        self.out = eeg_io.ROOT / s3["paths"]["output"]
        self.reports = eeg_io.ROOT / s3["paths"]["reports"]
        self.subjects = [int(s) for s in s3["run"]["subjects"]]
        self.learn_sessions = sorted(int(s) for s in s3["run"]["learn_sessions"])
        if TEST_SESSION in self.learn_sessions or self.learn_sessions != sorted(cfg_b["part_b"]["sessions"]):
            raise eeg_io.InputError("run.learn_sessions must be the Part B sessions and exclude the test session")
        mems = {float(m) for m in cfg_b["part_b"]["running"]["memory_s"]}
        if set(s3["bands"]) != set(BANDS):
            raise eeg_io.InputError(f"bands must be {BANDS}")
        self.band = {}
        for name in BANDS:
            spec = s3["bands"][name]
            if set(spec) != {"part_b_band", "method", "method_if_unsafe"}:
                raise eeg_io.InputError(f"bands.{name}: keys {sorted(spec)}")
            b = spec["part_b_band"]
            if b not in self.ctx.band_sos:
                raise eeg_io.InputError(f"bands.{name}.part_b_band {b!r} is not an eye band of the base config")
            for key in ("method", "method_if_unsafe"):
                kind, mem = parse_method(spec[key])
                if kind != "none" and mem not in mems:
                    raise eeg_io.InputError(f"bands.{name}.{key}: memory {mem} s was not part of Part B")
            self.band[name] = {"part_b_band": b, "sos": self.ctx.band_sos[b], "method": spec["method"],
                               "method_if_unsafe": spec["method_if_unsafe"]}
        sw = s3["start_weights"]
        if set(sw) != {str(s) for s in self.learn_sessions + [TEST_SESSION]}:
            raise eeg_io.InputError(f"start_weights: keys {sorted(sw)}")
        self.start_from = {}
        for k, v in sw.items():
            ses, src = int(k), tuple(sorted(int(s) for s in v))
            if not src or ses in src or not set(src) <= set(self.learn_sessions):
                raise eeg_io.InputError(f"start_weights[{k}] = {v}: must be learning sessions other than {ses}")
            self.start_from[ses] = src
        self.cfg_open = copy.deepcopy(cfg_a)                     # eye.load_eog_250 refuses the test session
        self.cfg_open["run"]["forbidden_sessions"] = [TEST_SESSION]
        self.cfg_open_test = copy.deepcopy(cfg_a)                # only inside an explicit allow_test_session call
        self.cfg_open_test["run"]["forbidden_sessions"] = []
        self.delay_ms = {name: band_delay(self.band[name]["sos"], self.fs, s3["delay"][name]) for name in BANDS}
        self.code_sha256 = {f: eeg_io.sha256_file(eeg_io.PRE_DIR / f) for f in CODE_FILES}
        self._settings: dict = {}
        self._verified: set = set()
        self._weights: dict = {}
        self._manifest = None

    # ---------------------------------------------------------------------------------------- stage 2 inputs
    def settings(self, subject: int):
        if subject not in self._settings:
            have = stage2.load_subject_settings(self.s2, subject)
            if have is None:
                raise eeg_io.InputError(f"sub{subject:02d}: stage 2 settings missing")
            st, sjs = have
            if sjs["skipped"]:
                raise eeg_io.InputError(f"sub{subject:02d}: skipped in stage 2")
            self._settings[subject] = (st, sjs["settings_digest"])
        return self._settings[subject]

    def inputs(self, rid: str, need_eog: bool = True, cols=None) -> dict:
        """Steps 1-5 EEG (float64; all 61 channels, or the column indices `cols`), and for eye removal the spike
        mask, EOG at 250 Hz and usable windows."""
        subject, ses, _, _ = eeg_io.parse_rid(rid)
        st, digest = self.settings(subject)
        if rid not in self._verified:
            if not stage2.finished(self.s2, rid, digest):
                raise eeg_io.InputError(f"{rid}: stage 2 output missing or its checksums / config hash do not match")
            self._verified.add(rid)
        d = self.s2.out / rid[:5] / rid
        x = np.load(d / "eeg.npy", mmap_mode="r")
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != len(self.ctx.channels61):
            raise eeg_io.InputError(f"{rid}: eeg.npy {x.dtype} {x.shape}")
        Y = np.asarray(x if cols is None else x[:, list(cols)], dtype=np.float64)
        del x
        if not np.all(np.isfinite(Y)):
            raise eeg_io.InputError(f"{rid}: non-finite values in eeg.npy")
        T = Y.shape[0]
        out = {"Y": Y, "T": T, "good": st.good}
        if need_eog:
            sm = np.load(d / "spike_mask.npy")
            if sm.dtype != np.bool_ or sm.shape != (spikes.n_windows(T, self.win), len(self.ctx.channels60)):
                raise eeg_io.InputError(f"{rid}: spike_mask.npy {sm.dtype} {sm.shape}")
            cfg = self.cfg_open_test if ses == TEST_SESSION else self.cfg_open
            e250, _ = eye.load_eog_250(cfg, rid, T)
            usable = spikes.usable_windows(T, self.win, self.ctx.settle, self.ctx.kept(rid))
            out.update(sm=sm, e250=e250, usable=usable)
        return out

    # ---------------------------------------------------------------------------------------- stage 3 outputs
    def weights_dir(self, subject: int) -> Path:
        return self.out / f"sub{subject:02d}"

    def manifest(self) -> dict:
        if self._manifest is None:
            p = self.out / "manifest.json"
            if not p.exists():
                raise eeg_io.InputError(f"{p} missing: run run_stage3.py weights and manifest first")
            m = json.loads(p.read_text(encoding="utf-8"))
            if m.get("config_hash") != self.config_hash:
                raise eeg_io.InputError("stage 3 manifest was made with a different config")
            if set(m["methods"]) != set(BANDS):
                raise eeg_io.InputError(f"stage 3 manifest methods {m['methods']}")
            self._manifest = m
        return self._manifest

    def final_method(self, band: str) -> str:
        return self.manifest()["methods"][band]

    def subject_weights(self, subject: int):
        if subject not in self._weights:
            d = self.weights_dir(subject)
            js = json.loads((d / "start_weights.json").read_text(encoding="utf-8"))
            _, digest = self.settings(subject)
            if js.get("config_hash") != self.config_hash or js.get("subject") != subject:
                raise eeg_io.InputError(f"sub{subject:02d}: starting weights made with a different config")
            if js.get("settings_digest") != digest:
                raise eeg_io.InputError(f"sub{subject:02d}: starting weights made from other stage 2 settings")
            if eeg_io.sha256_file(d / "start_weights.npz") != js["npz_sha256"]:
                raise eeg_io.InputError(f"sub{subject:02d}: start_weights.npz checksum mismatch")
            with np.load(d / "start_weights.npz") as z:
                arr = {k: np.array(z[k]) for k in z.files}
            self._weights[subject] = (js, arr)
        return self._weights[subject]

    def start(self, subject: int, ses: int, band: str, method: str):
        """(W0 (3, 61), Cxx0 (3, 3), source sessions) for a recording of session `ses`."""
        js, arr = self.subject_weights(subject)
        src = self.start_from[ses]
        if ses in src:
            raise eeg_io.InputError("a recording must never start from weights learned on its own session")
        if js["methods"].get(band) != method:
            raise eeg_io.InputError(f"sub{subject:02d}: saved weights are for {js['methods']}, not {band}={method}")
        key = start_key(src)
        W, C = arr[f"{band}_W_{key}"], arr[f"{band}_Cxx_{key}"]
        if W.shape != (3, len(self.ctx.channels61)) or C.shape != (3, 3) or not (np.all(np.isfinite(W))
                                                                                 and np.all(np.isfinite(C))):
            raise eeg_io.InputError(f"sub{subject:02d}: starting weights {key} have shape {W.shape} / {C.shape}")
        if json.dumps(js["start_sets"][key]["sessions"]) != json.dumps(list(src)):
            raise eeg_io.InputError(f"sub{subject:02d}: start set {key} was learned on {js['start_sets'][key]}")
        return W, C, src


_ENV = None


def get_env() -> Stage3:
    global _ENV
    if _ENV is None:
        _ENV = Stage3()
    return _ENV


# ------------------------------------------------------------------------------------------------ computation
def clean_arrays(env: Stage3, Y, sm, e250, usable, good, band: str, method: str, W0=None, Cxx0=None):
    """(data (T, k), eye_clean_available (T,) or None, settled (T,)) for steps 1-5 EEG Y (T, k).

    method 'none': the band filter only (zero initial state, as Part B). C_<N>s / D_<N>s: the Part B running
    weights started from W0 (3, k) with information matrix N x Cxx0."""
    pb, ctx = env.pb, env.ctx
    T = Y.shape[0]
    b = env.band[band]["part_b_band"]
    sos = ctx.band_sos[b]
    if method == "none":
        return filters.causal_filter(Y, sos, init="zero"), None, np.arange(T) >= ctx.settle
    kind, mem = parse_method(method)
    if e250.shape != (T, 4) or W0.shape != (3, Y.shape[1]) or Cxx0.shape != (3, 3):
        raise eeg_io.InputError(f"clean_arrays: shapes {e250.shape} {W0.shape} {Cxx0.shape} for T={T}")
    ep = eye_compare.eog_part(pb, e250)
    m = eye_compare.masks(pb, T, sm, good, usable, ep)
    N = mem * ctx.fs
    lam = 1.0 - 1.0 / N
    ones = np.ones(T)
    if kind == "C":
        X = np.column_stack([ones, ep["H"], ep["V"]])
        E, _ = eye_compare.rls_run(X, Y, m["upd"], N * Cxx0, W0, lam, ctx.win)
        out = eye_compare.band_filter_runs(pb, E, ep["runs"], b)
    else:
        d = ep["bands"][b]
        Yb = filters.causal_filter(Y, sos, init="zero")
        X = np.column_stack([ones, d["H"], d["V"]])
        out, _ = eye_compare.rls_run(X, Yb, m["upd_b"][b], N * Cxx0, W0, lam, ctx.win)
    return out, ep["avail"].copy(), m["fin"][b].copy()


@dataclass(frozen=True)
class CleanEEG:
    recording: str
    band: str                                   # slow | rhythm
    method: str                                 # C_120s | D_300s | none
    data: np.ndarray                            # float64 (T, 61) uV
    channels: tuple
    fs: float
    lookahead_ms: float                         # from the cache's decimation FIR (all look-ahead in the data)
    filter_delay_ms: dict                       # group delay of the band filter
    eye_clean_available: np.ndarray | None      # bool (T,): EOG present; None without eye removal
    settled: np.ndarray                         # bool (T,): all filters settled
    start_weights_from: tuple | None            # sessions whose data gave the starting weights
    config_hash: str


def load_eeg_clean(recording: str, band: str, eye_removal: bool = True,
                   allow_test_session: bool = False) -> CleanEEG:
    """Steps 1-5 EEG of `recording`, band-filtered ('slow': causal low-pass 3 Hz; 'rhythm': causal 8-30 Hz) and,
    with eye_removal=True, eye-cleaned with the stage 3 method of that band. Session 3 only with
    allow_test_session=True. Missing EOG gives NaN (never filled)."""
    if not isinstance(recording, str):
        raise TypeError("recording must be a recording id string")
    if not isinstance(eye_removal, bool) or not isinstance(allow_test_session, bool):
        raise TypeError("eye_removal and allow_test_session must be bool")
    subject, ses, _, _ = eeg_io.parse_rid(recording)
    if band not in BANDS:
        raise ValueError(f"band must be one of {BANDS}, not {band!r}")
    if ses == TEST_SESSION and not allow_test_session:
        raise eeg_io.ForbiddenSessionError(f"{recording}: session {ses} is the test session; it is opened only "
                                           f"with allow_test_session=True")
    env = get_env()
    if subject not in env.subjects:
        raise eeg_io.InputError(f"{recording}: subject not in run.subjects")
    with _test_session_open(ses == TEST_SESSION):
        method = env.final_method(band) if eye_removal else "none"
        inp = env.inputs(recording, need_eog=method != "none")
        W0 = C0 = src = None
        if method != "none":
            W0, C0, src = env.start(subject, ses, band, method)
        data, avail, settled = clean_arrays(env, inp["Y"], inp.get("sm"), inp.get("e250"), inp.get("usable"),
                                            inp["good"], band, method, W0, C0)
    return CleanEEG(recording=recording, band=band, method=method, data=data, channels=tuple(env.ctx.channels61),
                    fs=env.fs, lookahead_ms=float(to_250hz.LOOKAHEAD_MS), filter_delay_ms=env.delay_ms[band],
                    eye_clean_available=avail, settled=settled, start_weights_from=src,
                    config_hash=env.config_hash)
