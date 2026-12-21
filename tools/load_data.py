"""Shared loader for the lossless EMG/EOG caches and the trial tables (data-v1 layout).

Use only this module to read the data; do not re-implement int16 scaling, missing-sample handling or table dtypes.

    from load_data import load_recording, load_tables
    rec = load_recording(r"...\\EOG\\MI\\sub03_ses2_reaching_MI")   # any recording folder, by path
    rec.signal      float64 (time, channels), microvolts; NaN exactly where rec.valid is False
    rec.valid       bool (time, channels); False = missing sample
    rec.fs          sampling rate in Hz, from info.json
    rec.channels    channel names in column order, from info.json
    rec.markers     dict of arrays from markers.npz (pos_orig = 1-based sample, toe = marker code)
    tables = load_tables(root)   # repo root, a sample folder (OUTPUT_ROOT), or its meta/ folder

Recording folder (tools/convert_lossless.py): signal.npy (int16, time x channel), info.json, markers.npz,
markers.csv, meta.npz, and channel_valid.npy only for recordings with missing samples.

Validity mask: taken ONLY from channel_valid.npy and the damaged_channels entries of info.json, which must agree
exactly. It is never derived from sample values. Missing samples are stored as -32768; they become NaN and are never
scaled. A -32768 or +32767 outside the mask is a real stored value (e.g. amplifier saturation) and is scaled as usual.

Every inconsistency raises LoadError; nothing is guessed or silently skipped.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SENTINEL = -32768
REQUIRED_FILES = ("info.json", "signal.npy", "markers.npz")


class LoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Recording:
    recording_id: str
    modality: str
    path: Path
    signal: np.ndarray            # float64 (T, C), microvolts, NaN where not valid
    valid: np.ndarray             # bool (T, C)
    fs: float
    channels: tuple
    resolution: np.ndarray        # float64 (C,), microvolts per stored unit
    markers: dict = field(repr=False)
    info: dict = field(repr=False)


# ----------------------------------------------------------------------------------------------- recordings
def _read_info(d: Path) -> dict:
    if not d.is_dir():
        raise LoadError(f"{d}: not a recording folder")
    missing = [f for f in REQUIRED_FILES if not (d / f).is_file()]
    if missing:
        raise LoadError(f"{d}: missing {missing}")
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    if info.get("status") != "OK":
        raise LoadError(f"{d}: info.json status {info.get('status')!r}")
    return info


def _signal_spec(d: Path, info: dict):
    s = info.get("signal") or {}
    shape, clab, res, fs = s.get("shape"), s.get("clab"), s.get("resolution"), s.get("fs")
    if s.get("dtype") != "int16" or s.get("layout") != "time x channel":
        raise LoadError(f"{d}: unsupported signal dtype/layout {s.get('dtype')!r} {s.get('layout')!r}")
    if not (isinstance(shape, list) and len(shape) == 2 and isinstance(clab, list) and isinstance(res, list)):
        raise LoadError(f"{d}: info.json signal shape/clab/resolution missing")
    n_ch = shape[1]
    if len(clab) != n_ch or len(res) != n_ch or len(set(clab)) != n_ch:
        raise LoadError(f"{d}: {n_ch} channels but clab {clab}, {len(res)} resolutions")
    res = np.asarray(res, dtype=np.float64)
    if not np.all(np.isfinite(res)) or np.any(res <= 0):
        raise LoadError(f"{d}: invalid resolution {res}")
    if not isinstance(fs, (int, float)) or not fs > 0 or (info.get("row") or {}).get("fs") != fs:
        raise LoadError(f"{d}: sampling rate {fs!r} missing or inconsistent with row.fs")
    return (int(shape[0]), int(n_ch)), list(clab), res, fs


def _expected_mask_entries(d: Path, info: dict, clab: list, T: int):
    """(column, valid_start, valid_stop) per damaged channel, from info.json; both representations must agree."""
    entries = info.get("damaged_channels") or []
    mod = info.get("modality")
    out, strs = [], []
    for e in entries:
        k, a, b = e.get("column"), e.get("valid_start"), e.get("valid_stop")
        if not (isinstance(k, int) and 0 <= k < len(clab) and e.get("clab") == clab[k]
                and isinstance(a, int) and isinstance(b, int) and 0 <= a <= b <= T and e.get("n_samples") == T):
            raise LoadError(f"{d}: malformed damaged_channels entry {e}")
        out.append((k, a, b))
        strs.append(f"{mod}:{clab[k]}:{a}:{b}")
    row_str = (info.get("row") or {}).get("damaged_channels", "")
    if sorted(x for x in (row_str or "").split(";") if x) != sorted(strs):
        raise LoadError(f"{d}: row.damaged_channels {row_str!r} != damaged_channels {strs}")
    return out


def validity_mask(path, shape=None) -> np.ndarray:
    """bool (T, C) validity mask of a recording folder, from channel_valid.npy / damaged_channels only."""
    d = Path(path)
    info = _read_info(d)
    (T, C), clab, _, _ = _signal_spec(d, info)
    if shape is not None and tuple(shape) != (T, C):
        raise LoadError(f"{d}: signal shape {tuple(shape)} != info.json {(T, C)}")
    entries = _expected_mask_entries(d, info, clab, T)
    want = np.ones((T, C), dtype=bool)
    for k, a, b in entries:
        want[:a, k] = False
        want[b:, k] = False
    f = d / "channel_valid.npy"
    if f.exists():
        if not entries:
            raise LoadError(f"{d}: channel_valid.npy present but no damaged_channels in info.json")
        m = np.load(f, allow_pickle=False)
        if m.dtype != np.bool_ or m.shape != (T, C) or not np.array_equal(m, want):
            raise LoadError(f"{d}: channel_valid.npy disagrees with damaged_channels")
        return m
    if entries:
        raise LoadError(f"{d}: damaged_channels listed but channel_valid.npy missing")
    return want


def load_recording(path) -> Recording:
    d = Path(path)
    info = _read_info(d)
    (T, C), clab, res, fs = _signal_spec(d, info)
    raw = np.load(d / "signal.npy", allow_pickle=False)
    if raw.dtype != np.int16 or raw.shape != (T, C):
        raise LoadError(f"{d}: signal.npy {raw.dtype} {raw.shape} != int16 {(T, C)}")
    valid = validity_mask(d, raw.shape)
    if not np.all(raw[~valid] == SENTINEL):
        raise LoadError(f"{d}: masked samples do not all hold the missing-sample placeholder {SENTINEL}")
    signal = raw.astype(np.float64) * res
    signal[~valid] = np.nan
    with np.load(d / "markers.npz", allow_pickle=False) as z:
        markers = {k: z[k] for k in z.files}
    for k in ("pos_orig", "toe", "source"):
        if k not in markers:
            raise LoadError(f"{d}: markers.npz lacks {k}")
    rid = info.get("canonical_id")
    if rid != d.name:
        raise LoadError(f"{d}: folder name != canonical_id {rid!r}")
    return Recording(recording_id=rid, modality=info.get("modality"), path=d, signal=signal, valid=valid, fs=fs,
                     channels=tuple(clab), resolution=res, markers=markers, info=info)


# ----------------------------------------------------------------------------------------------- tables
# Explicit column types, taken from the FULL data-v1 tables (every value of every column checked). Parsing is
# strict and identical for any subset: text -> pandas "string" (empty stays ""), int64 (no empty allowed),
# Int64 (nullable int, empty -> <NA>), float64 (empty -> NaN), bool (True/False only),
# boolean (nullable, True/False/empty -> <NA>).
S, I, IN, F, B, BN = "string", "int64", "Int64", "float64", "bool", "boolean"
TABLE_DTYPES = {
    "trials": {
        "trial_id": S, "recording_id": S, "subject": I, "session": I, "task": S, "condition": S, "cue_code": I,
        "class_name": S, "class_id": I, "class_name_canonical": S, "trial_index_in_class": I, "cue_sample_orig": I,
        "cue_sample_250": I, "end_sample_250": I, "cue_to_end_s": F, "segment_id": S, "late_end": B,
        "shared_recording": S, "condition_check": S, "window_clipped": B, "mi_emg_active_trial": BN},
    "segments": {
        "recording_id": S, "segment_id": S, "status": S, "kind": S, "start_sample_250": F, "end_sample_250": I,
        "start_s": F, "end_s": F, "n_trials": I, "cue_counts": S, "reason": S},
    "unlabeled_intervals": {
        "interval_id": S, "recording_id": S, "segment_id": S, "start_sample_250": I, "end_sample_250": I,
        "duration_s": F, "start_is_segment_start": B, "previous_8_is_standalone": BN, "note": S},
    "recordings": {
        "recording_id": S, "subject": I, "session": I, "task": S, "condition": S, "segment_id": S,
        "start_sample_250": I, "end_sample_250": I, "start_s": F, "end_s": F, "n_trials": I, "n_late_end": I,
        "shared_recording": S, "condition_check": S, "e3_n_valid": I, "e3_median_lr_max": F, "e3_frac_act": F,
        "e3_emg_verdict": S, "posthoc_pre_median_lr_max": F, "posthoc_pre_frac_act": F, "pair_diff_lr_max": F,
        "pair_me_gt_mi": B, "posthoc_pair_diff_pre": F, "posthoc_pair_me_gt_mi_pre": B, "late_onset_n_late": IN,
        "late_onset_n_normal": IN, "late_onset_diff_s": F, "late_onset_p": F, "emg_note": S, "damaged_channels": S},
    "class_map": {
        "class_id": I, "task": S, "cue_code": I, "class_name_canonical": S, "file_spellings": S, "n_trials": I},
}
REPO_LAYOUT = {"trials": "data/cache/eeg_250hz/trials.csv", "segments": "data/cache/eeg_250hz/segments.csv",
               "unlabeled_intervals": "data/cache/eeg_250hz/unlabeled_intervals.csv",
               "recordings": "data/cache/recordings.csv", "class_map": "reports/class_map.csv"}
_INT = re.compile(r"-?\d+")
_FLOAT = re.compile(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def table_paths(root) -> dict:
    """Locate the five tables: repo root (data-v1 layout), a sample folder (meta/), or a folder holding them."""
    r = Path(root)
    for cand in ({n: r / f"{n}.csv" for n in TABLE_DTYPES}, {n: r / "meta" / f"{n}.csv" for n in TABLE_DTYPES},
                 {n: r / p for n, p in REPO_LAYOUT.items()}):
        if all(p.is_file() for p in cand.values()):
            return cand
    raise LoadError(f"{r}: no complete set of tables {sorted(TABLE_DTYPES)} (flat, meta/ or repo layout)")


def _convert(col: pd.Series, kind: str, where: str) -> pd.Series:
    v = col.to_numpy(dtype=object)
    empty = v == ""

    def need(ok, what):
        if not ok.all():
            raise LoadError(f"{where}: {what}; first bad value {v[~ok][0]!r}")

    if kind == S:
        return col.astype("string")
    if kind in (I, IN):
        need(np.array([bool(_INT.fullmatch(x)) or (kind == IN and x == "") for x in v]), f"not {kind}")
        out = pd.array([None if x == "" else int(x) for x in v], dtype="Int64")
        return pd.Series(out, index=col.index).astype(np.int64) if kind == I else pd.Series(out, index=col.index)
    if kind == F:
        need(np.array([x == "" or bool(_FLOAT.fullmatch(x)) for x in v]), "not float64")
        return pd.Series(np.array([np.nan if x == "" else float(x) for x in v], dtype=np.float64), index=col.index)
    if kind in (B, BN):
        need(np.isin(v, ["True", "False"]) | (empty & (kind == BN)), f"not {kind}")
        if kind == B:
            return pd.Series(v == "True", index=col.index, dtype=bool)
        return pd.Series(pd.array([None if x == "" else x == "True" for x in v], dtype="boolean"), index=col.index)
    raise LoadError(f"{where}: unknown kind {kind}")


def read_table(path, name: str) -> pd.DataFrame:
    spec = TABLE_DTYPES[name]
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    if list(raw.columns) != list(spec):
        raise LoadError(f"{path}: columns {list(raw.columns)} != expected {list(spec)}")
    return pd.DataFrame({c: _convert(raw[c], k, f"{path}:{c}") for c, k in spec.items()}, index=raw.index)


def load_tables(root) -> dict:
    """dict name -> DataFrame for trials, segments, unlabeled_intervals, recordings, class_map."""
    return {n: read_table(p, n) for n, p in table_paths(root).items()}
