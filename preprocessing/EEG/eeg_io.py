"""EEG preprocessing v1: config, paths, the EEG cache loader and the session guard.

tools/load_data.py loads only the lossless EMG/EOG caches (it needs info.json signal.resolution and signal.fs, which
the EEG cache does not have), so the EEG cache is read here:
    rec = load_eeg(cfg, "sub23_ses1_reaching_MI")
    rec.signal   float64 (T, 60), microvolts = int16 x info.json signal.scale_per_channel
Every unexpected property raises InputError.

Session guard: install_session_guard() adds a process-wide audit hook. Any attempt to open a file whose path
contains a recording id of a forbidden session (_ses3_) raises ForbiddenSessionError before the file is opened,
and every opened file under data/ is recorded in OPENED_DATA_FILES (test 7). load_eeg/eog paths also check the
session before touching the disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

EEG_DIR = Path(__file__).resolve().parent
PRE_DIR = EEG_DIR.parent
ROOT = PRE_DIR.parent
for p in (PRE_DIR, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import to_250hz  # noqa: E402

CONFIG_PATH = EEG_DIR / "config.yaml"
RID_RE = re.compile(r"^sub(\d{2})_ses(\d)_(reaching|multigrasp|twist)_(realMove|MI)$")
SES_IN_PATH_RE = re.compile(r"sub\d{2}_ses(\d)_")


class InputError(RuntimeError):
    """Unexpected input: the pipeline stops."""


class ForbiddenSessionError(PermissionError):
    """A signal file of a forbidden session was about to be opened."""


# ------------------------------------------------------------------------------------------------ config
def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or cfg.get("version") != "eeg_v1":
        raise InputError(f"{path}: not an eeg_v1 config")
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rpath(cfg: dict, key: str) -> Path:
    return ROOT / cfg["paths"][key]


def parse_rid(rid: str):
    m = RID_RE.match(rid)
    if not m:
        raise InputError(f"malformed recording id {rid!r}")
    return int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)


def make_rid(subject: int, session: int, task: str, condition: str) -> str:
    return f"sub{subject:02d}_ses{session}_{task}_{condition}"


# ------------------------------------------------------------------------------------------------ guard
OPENED_DATA_FILES: list = []
_GUARD = {"installed": False, "forbidden": frozenset(), "data_root": ""}


def _audit(event, args):
    if event != "open" or not _GUARD["installed"]:
        return
    p = args[0] if args else None
    if isinstance(p, os.PathLike):
        p = os.fspath(p)
    if isinstance(p, bytes):
        p = p.decode(errors="replace")
    if not isinstance(p, str):
        return                                   # integer file descriptors: the path was checked when opened
    norm = os.path.abspath(p).replace("\\", "/")
    low = norm.lower()
    if not low.startswith(_GUARD["data_root"]):
        return
    m = SES_IN_PATH_RE.search(norm)
    if m and int(m.group(1)) in _GUARD["forbidden"]:
        raise ForbiddenSessionError(f"refused to open a forbidden-session file: {p}")
    OPENED_DATA_FILES.append(norm)


def install_session_guard(cfg: dict) -> None:
    _GUARD["forbidden"] = frozenset(int(s) for s in cfg["run"]["forbidden_sessions"])
    _GUARD["data_root"] = str(ROOT / "data").replace("\\", "/").lower()
    if not _GUARD["installed"]:
        sys.addaudithook(_audit)
        _GUARD["installed"] = True


def assert_allowed(cfg: dict, rid: str) -> None:
    _, ses, _, _ = parse_rid(rid)
    if ses in cfg["run"]["forbidden_sessions"]:
        raise ForbiddenSessionError(f"{rid}: session {ses} signals must not be opened in this stage")


# ------------------------------------------------------------------------------------------------ EEG
@dataclass(frozen=True)
class EEGRecording:
    recording_id: str
    signal: np.ndarray            # float64 (T, 60) microvolts
    channels: tuple
    fs: float
    scale: np.ndarray             # float64 (60,) microvolts per stored unit
    signal_sha256: str
    info: dict = field(repr=False)


def eeg_dir(cfg: dict, rid: str) -> Path:
    return rpath(cfg, "eeg_cache") / rid[:5] / rid


def eog_dir(cfg: dict, rid: str) -> Path:
    return rpath(cfg, "eog_cache") / rid[:5] / rid


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_eeg_info(cfg: dict, rid: str) -> dict:
    assert_allowed(cfg, rid)
    d = eeg_dir(cfg, rid)
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    s = info.get("signal") or {}
    inp = cfg["input"]
    want_ch = list(inp["eeg_channels"])
    problems = []
    if info.get("status") != "OK":
        problems.append(f"status {info.get('status')!r}")
    if info.get("canonical_id") != rid:
        problems.append(f"canonical_id {info.get('canonical_id')!r}")
    if s.get("dtype") != inp["eeg_dtype"] or s.get("layout") != "time x channel":
        problems.append(f"dtype/layout {s.get('dtype')!r}/{s.get('layout')!r}")
    if s.get("clab") != want_ch:
        problems.append("channel labels differ from config input.eeg_channels")
    if float(s.get("fs_cache", -1)) != float(inp["fs_eeg"]):
        problems.append(f"fs_cache {s.get('fs_cache')!r}")
    if (s.get("filter") or {}).get("h_sha256") != to_250hz.H_SHA256:
        problems.append("decimation filter sha256 differs from to_250hz.H")
    shape = s.get("shape")
    if not (isinstance(shape, list) and len(shape) == 2 and shape[1] == len(want_ch)):
        problems.append(f"shape {shape!r}")
    scale = np.asarray(s.get("scale_per_channel", []), dtype=np.float64)
    if scale.shape != (len(want_ch),) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        problems.append("scale_per_channel invalid")
    if problems:
        raise InputError(f"{rid}: EEG info.json: " + "; ".join(problems))
    return info


def load_eeg(cfg: dict, rid: str) -> EEGRecording:
    info = read_eeg_info(cfg, rid)
    d = eeg_dir(cfg, rid)
    s = info["signal"]
    T, C = s["shape"]
    sha = sha256_file(d / "signal.npy") if cfg["input"]["verify_signal_sha256"] else ""
    if sha and sha != info["files_sha256"]["signal.npy"]:
        raise InputError(f"{rid}: signal.npy sha256 differs from info.json")
    raw = np.load(d / "signal.npy", allow_pickle=False)
    if raw.dtype != np.int16 or raw.shape != (T, C):
        raise InputError(f"{rid}: signal.npy {raw.dtype} {raw.shape} != int16 {(T, C)}")
    scale = np.asarray(s["scale_per_channel"], dtype=np.float64)
    sig = raw.astype(np.float64)
    sig *= scale
    del raw
    return EEGRecording(recording_id=rid, signal=sig, channels=tuple(s["clab"]), fs=float(s["fs_cache"]),
                        scale=scale, signal_sha256=sha, info=info)


def read_mnt_pos3d(cfg: dict, rid: str) -> np.ndarray:
    """mnt.pos_3d (3, 60) of the source file (BBCI montage stored in meta.npz), in the cache channel order."""
    assert_allowed(cfg, rid)
    with np.load(eeg_dir(cfg, rid) / "meta.npz", allow_pickle=False) as z:
        schema = json.loads(str(z["__schema__"]))
        mnt = schema["variables"]["mnt"]
        if mnt["k"] != "struct" or len(mnt["el"]) != 1:
            raise InputError(f"{rid}: meta.npz mnt is not a 1x1 struct")
        fields = dict(zip(mnt["fields"], mnt["el"][0]))
        pos = np.asarray(z[fields["pos_3d"]["key"]], dtype=np.float64)
        clab_node = fields["clab"]
        if clab_node["k"] != "cell" or any(e["k"] != "array" for e in clab_node["el"]):
            raise InputError(f"{rid}: mnt.clab is not a cell array of char rows")
        clab = ["".join(np.asarray(z[e["key"]]).ravel().tolist()) for e in clab_node["el"]]
    if clab != list(cfg["input"]["eeg_channels"]):
        raise InputError(f"{rid}: mnt.clab differs from the channel order")
    if pos.shape != (3, len(clab)) or not np.all(np.isfinite(pos)):
        raise InputError(f"{rid}: mnt.pos_3d shape {pos.shape} or non-finite values")
    return pos
