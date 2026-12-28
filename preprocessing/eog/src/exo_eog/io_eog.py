"""Discovery, inspection, calibrated 4-electrode loading, and canonical event ledger for EOG data.

Supported source formats (read-only):
- BrainVision groups (.vhdr + .vmrk + .eeg) parsed with stdlib/NumPy
- MATLAB .mat v5/v7 via scipy.io.loadmat (explicit HDF5 v7.3 detection isolated to h5py)
- Documented EOG-inclusive NPZ/NPY exports with sidecar JSON metadata

Never modifies source files. Never fabricates EOG channels from EEG-only caches.
"""

from __future__ import annotations

import configparser
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Exact unit conversion factors to microvolts (uV)
UNIT_TO_UV: dict[str, float] = {
    "uV": 1.0,
    "µV": 1.0,
    "μV": 1.0,
    "uv": 1.0,
    "mV": 1e3,
    "mv": 1e3,
    "V": 1e6,
    "v": 1e6,
}

# Canonical Jeong et al. (2020) GigaDB 100788 task/class counts per complete subject-session
EXPECTED_TASK_COUNTS: dict[str, int] = {
    "reaching": 300,
    "multigrasp": 150,
    "twist": 100,
}
EXPECTED_PER_CLASS = 50
EXPECTED_TOTAL_PER_SESSION = 550
EXPECTED_TOTAL_STUDY = 41250

REQUIRED_ELECTRODES = ("EOG1", "EOG2", "EOG3", "EOG4")

# Explicit label mapping for BBCI Jeong et al. (2020) lossless_2500hz_v1 folders:
#   HEOG = EOG1 - EOG4 = hEOG_L - hEOG_R
#   VEOG = EOG2 - EOG3 = vEOG_U - vEOG_D
BBCI_ELECTRODE_ALIASES: dict[str, str] = {
    "EOG1": "hEOG_L",
    "EOG2": "vEOG_U",
    "EOG3": "vEOG_D",
    "EOG4": "hEOG_R",
}

BBCI_NON_MOVEMENT_MARKERS = {"rest", "start", "end", ""}

# Known naming note in Jeong et al. (2020) multigrasp task
KNOWN_LABEL_NOTES: dict[str, str] = {
    "lateral": "Documented naming difference in Jeong et al. (2020): 'lateral' vs 'lumbrical' not silently merged.",
    "lumbrical": "Documented naming difference in Jeong et al. (2020): 'lumbrical' vs 'lateral' not silently merged.",
}

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


class SourceError(RuntimeError):
    """Raised when a recording cannot be safely loaded, mapped, or verified."""


@dataclass
class SourceRecord:
    """Inventory entry describing a candidate dataset file or BrainVision group."""

    path: str
    format: str
    recording_id: str
    subject: str
    session: str
    task: str
    condition: str
    native_hz: float | None
    shape: tuple[int, ...] | None
    channels: list[str]
    units: str | None
    marker_source: str | None
    context: str  # continuous | epoch_only | unknown
    status: str  # ELIGIBLE | EEG_ONLY_NO_EOG | EXCLUDED_CONDITION | DUPLICATE | EPOCH_ONLY | UNREADABLE | AMBIGUOUS | MISSING_EOG_CHANNELS
    reason: str
    sha256: str | None = None
    duplicate_of: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedRecording:
    """Calibrated continuous 4-channel EOG recording in float64 microvolts (samples, 4)."""

    recording_id: str
    source_path: str
    format: str
    subject: str
    session: str
    task: str
    condition: str
    data_uv: np.ndarray  # float64, shape (samples, 4), column order EOG1, EOG2, EOG3, EOG4
    native_hz: float
    time_origin_s: float
    units_raw: str
    conversion_factor: float
    channel_map: list[dict[str, Any]]
    raw_markers: list[dict[str, Any]]
    metadata: dict[str, Any]


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_hdf5_mat(path: Path) -> bool:
    """Detect MATLAB v7.3 (HDF5-based) files by magic bytes."""
    with path.open("rb") as fh:
        sig = fh.read(8)
    return sig == HDF5_SIGNATURE


def normalize_unit(unit: str | None) -> tuple[str | None, float | None]:
    """Return canonical unit label and multiplicative factor to uV."""
    if unit is None:
        return None, None
    u = str(unit).strip()
    if not u:
        return None, None
    if u in UNIT_TO_UV:
        canon = "uV" if UNIT_TO_UV[u] == 1.0 else ("mV" if UNIT_TO_UV[u] == 1e3 else "V")
        return canon, UNIT_TO_UV[u]
    # Try case-insensitive fallback for microvolt spellings
    u_low = u.lower()
    if u_low in {"microvolt", "microvolts", "uv", "μv", "µv"}:
        return "uV", 1.0
    if u_low in {"millivolt", "millivolts", "mv"}:
        return "mV", 1e3
    if u_low in {"volt", "volts", "v"}:
        return "V", 1e6
    return u, None


def _infer_ids_from_name(path: Path) -> dict[str, str]:
    """Extract provisional subject, session, task, and condition tokens from filename/path."""
    text = f"{path.parent.name}_{path.stem}"
    subj = "unknown"
    sess = "unknown"
    task = "unknown"
    cond = "unknown"

    m_sub = re.search(r"(?:sub(?:ject)?[_-]?0*)(\d+)", text, re.IGNORECASE)
    if m_sub:
        subj = f"sub{int(m_sub.group(1)):02d}"
    m_ses = re.search(r"(?:ses(?:sion)?[_-]?0*)(\d+)", text, re.IGNORECASE)
    if m_ses:
        sess = f"ses{int(m_ses.group(1))}"
    for t in ("reaching", "multigrasp", "twist"):
        if re.search(t, text, re.IGNORECASE):
            task = t
            break
    if re.search(r"real[_-]?move|execution|\bme\b", text, re.IGNORECASE):
        cond = "realMove"
    elif re.search(r"imagery|motor[_-]?imag|\bmi\b", text, re.IGNORECASE):
        cond = "motorImagery"
    return {"subject": subj, "session": sess, "task": task, "condition": cond}


def _parse_brainvision_vhdr(vhdr_path: Path) -> dict[str, Any]:
    """Parse BrainVision .vhdr header metadata without reading full binary payload."""
    raw_lines = vhdr_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Skip BrainVision magic header line(s) before the first [Section] header
    first_section_idx = next((i for i, ln in enumerate(raw_lines) if ln.strip().startswith("[")), 0)
    text = "\n".join(raw_lines[first_section_idx:])
    # Preserve case in keys and values; disable inline comment stripping
    cfg = configparser.ConfigParser(interpolation=None, comment_prefixes=(";",))
    cfg.optionxform = str  # type: ignore[assignment]
    cfg.read_string(text)

    common = dict(cfg["Common Infos"]) if cfg.has_section("Common Infos") else {}
    binary = dict(cfg["Binary Infos"]) if cfg.has_section("Binary Infos") else {}
    chan_sec = dict(cfg["Channel Infos"]) if cfg.has_section("Channel Infos") else {}

    data_file = common.get("DataFile")
    marker_file = common.get("MarkerFile")
    sampling_interval_us = float(common["SamplingInterval"]) if "SamplingInterval" in common else None
    native_hz = (1e6 / sampling_interval_us) if (sampling_interval_us and sampling_interval_us > 0) else None
    orientation = common.get("DataOrientation", "MULTIPLEXED").strip().upper()
    num_ch = int(common["NumberOfChannels"]) if "NumberOfChannels" in common else len(chan_sec)
    bin_fmt = binary.get("BinaryFormat", "IEEE_FLOAT_32").strip().upper()

    channels: list[dict[str, Any]] = []
    for k in sorted(chan_sec.keys(), key=lambda x: int(re.sub(r"\D", "", x) or 0)):
        parts = [p.strip() for p in chan_sec[k].split(",")]
        name = parts[0] if len(parts) >= 1 else k
        ref = parts[1] if len(parts) >= 2 else ""
        res = float(parts[2]) if len(parts) >= 3 and parts[2] != "" else 1.0
        unit = parts[3] if len(parts) >= 4 and parts[3] != "" else None
        channels.append({"index": len(channels), "label": name, "reference": ref, "resolution": res, "unit": unit})

    return {
        "data_file": (vhdr_path.parent / data_file) if data_file else None,
        "marker_file": (vhdr_path.parent / marker_file) if marker_file else None,
        "native_hz": native_hz,
        "orientation": orientation,
        "num_channels": num_ch,
        "binary_format": bin_fmt,
        "channels": channels,
    }


def _parse_brainvision_vmrk(vmrk_path: Path) -> list[dict[str, Any]]:
    """Parse BrainVision .vmrk marker entries (BrainVision positions are 1-based samples)."""
    markers: list[dict[str, Any]] = []
    in_markers = False
    for raw_line in vmrk_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("["):
            in_markers = line.lower() == "[marker infos]"
            continue
        if not in_markers or "=" not in line:
            continue
        key, val = line.split("=", 1)
        parts = [p.strip() for p in val.split(",")]
        mtype = parts[0] if len(parts) > 0 else ""
        desc = parts[1] if len(parts) > 1 else ""
        pos = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None
        size = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 1
        chan = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
        if pos is not None:
            markers.append(
                {
                    "row_index": len(markers),
                    "marker_id": key.strip(),
                    "marker_type": mtype,
                    "marker_code": desc,
                    "position": pos,
                    "index_base": 1,
                    "time_unit": "sample",
                    "size_samples": size,
                    "channel": chan,
                }
            )
    return markers


def _bv_dtype(binary_format: str) -> np.dtype[Any]:
    fmt = binary_format.upper()
    if fmt == "IEEE_FLOAT_32":
        return np.dtype("<f4")
    if fmt == "IEEE_FLOAT_64":
        return np.dtype("<f8")
    if fmt == "INT_16":
        return np.dtype("<i2")
    if fmt == "INT_32":
        return np.dtype("<i4")
    raise SourceError(f"Unsupported BrainVision BinaryFormat: {binary_format}")


def _resolve_eog_columns(
    labels: list[str],
    electrode_map: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Resolve EOG1..EOG4 column indices strictly without guessing or duplicating."""
    if not labels:
        return None, "No channel labels available"

    norm_to_idx: dict[str, list[int]] = {}
    for idx, lbl in enumerate(labels):
        key = str(lbl).strip()
        norm_to_idx.setdefault(key, []).append(idx)

    mapping_spec: dict[str, str]
    if electrode_map is not None:
        if set(electrode_map.keys()) != set(REQUIRED_ELECTRODES):
            return None, f"electrode_map keys must be exactly {REQUIRED_ELECTRODES}, got {sorted(electrode_map.keys())}"
        mapping_spec = {k: str(v).strip() for k, v in electrode_map.items()}
        evidence = "explicit_config_electrode_map"
    else:
        # Match exact canonical names EOG1..EOG4 (case-insensitive)
        lower_map = {str(lbl).strip().upper(): idx for idx, lbl in enumerate(labels)}
        if not all(e in lower_map for e in REQUIRED_ELECTRODES):
            return None, f"Could not find all canonical EOG labels {REQUIRED_ELECTRODES} in {labels}"
        # Check for duplicate EOG labels
        for e in REQUIRED_ELECTRODES:
            matches = [i for i, lbl in enumerate(labels) if str(lbl).strip().upper() == e]
            if len(matches) != 1:
                return None, f"Ambiguous duplicate label for {e} at columns {matches}"
        mapping_spec = {e: labels[lower_map[e]] for e in REQUIRED_ELECTRODES}
        evidence = "file_header_exact_EOG1_4_labels"

    used_cols: set[int] = set()
    resolved: list[dict[str, Any]] = []
    for elec in REQUIRED_ELECTRODES:
        src_lbl = mapping_spec[elec]
        matches = norm_to_idx.get(src_lbl, [])
        if len(matches) != 1:
            return None, f"Label '{src_lbl}' for {elec} matched {len(matches)} columns (expected exactly 1)"
        col = matches[0]
        if col in used_cols:
            return None, f"Duplicate column mapping detected: column {col} ('{src_lbl}') assigned more than once"
        used_cols.add(col)
        resolved.append(
            {
                "source_column": col,
                "original_label": src_lbl,
                "electrode_identity": elec,
                "evidence": evidence,
            }
        )
    return resolved, None


def _sidecar_json_for(path: Path) -> Path | None:
    """Locate companion JSON metadata file for .npz or .npy exports."""
    candidates = [
        path.with_suffix(".json"),
        path.parent / f"{path.stem}_metadata.json",
        path.parent / "metadata.json",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def is_bbci_lossless_dir(path: Path) -> bool:
    """Return True if path is a BBCI lossless_2500hz_v1 recording directory."""
    if not path.is_dir():
        return False
    needed = ("signal.npy", "info.json", "markers.csv")
    return all((path / f).is_file() for f in needed)


def _inspect_bbci_dir(
    rec_dir: Path,
    *,
    condition_filter: str = "realMove",
    electrode_map: dict[str, str] | None = None,
) -> SourceRecord:
    """Inspect one BBCI lossless_2500hz_v1 folder without loading full waveform into RAM."""
    p = rec_dir.resolve()
    ids = _infer_ids_from_name(p)
    try:
        info = json.loads((p / "info.json").read_text(encoding="utf-8"))
    except Exception as exc:
        return SourceRecord(
            path=str(p), format="bbci_lossless_v1", recording_id=p.name,
            subject=ids["subject"], session=ids["session"], task=ids["task"],
            condition=ids["condition"], native_hz=None, shape=None, channels=[],
            units=None, marker_source=None, context="unknown", status="UNREADABLE",
            reason=f"Cannot parse info.json: {exc}",
        )

    sig_info = info.get("signal", {})
    rec_id = str(info.get("canonical_id", p.name))
    ids = _infer_ids_from_name(Path(rec_id))
    labels = [str(x) for x in sig_info.get("clab", [])]
    res_list = sig_info.get("resolution", [])
    native_hz = float(sig_info["fs"]) if sig_info.get("fs") is not None else None
    raw_shape = sig_info.get("shape")
    shape = tuple(int(d) for d in raw_shape) if isinstance(raw_shape, list) else None
    sig_sha = (info.get("files_sha256") or {}).get("signal.npy") or file_sha256(p / "signal.npy")

    # Resolve using explicit config map or documented BBCI labels
    eff_map = electrode_map
    if eff_map is None and all(lbl in labels for lbl in BBCI_ELECTRODE_ALIASES.values()):
        eff_map = dict(BBCI_ELECTRODE_ALIASES)

    resolved, map_err = _resolve_eog_columns(labels, eff_map)
    if ids["condition"] not in {"unknown", condition_filter}:
        status, reason = "EXCLUDED_CONDITION", f"Condition '{ids['condition']}' != '{condition_filter}'"
    elif resolved is None:
        status, reason = "MISSING_EOG_CHANNELS", map_err or "Could not resolve BBCI EOG channels"
    elif native_hz is None or native_hz <= 0:
        status, reason = "AMBIGUOUS", "Missing valid signal.fs in info.json"
    elif len(res_list) != len(labels) or not all(isinstance(r, (int, float)) and r > 0 for r in res_list):
        status, reason = "AMBIGUOUS", "Missing or invalid per-channel resolution array in info.json"
    else:
        status, reason = "ELIGIBLE", "Continuous BBCI lossless_2500hz_v1 folder with 4 resolved EOG channels (units uV by BBCI convention)"

    return SourceRecord(
        path=str(p),
        format="bbci_lossless_v1",
        recording_id=rec_id,
        subject=ids["subject"],
        session=ids["session"],
        task=ids["task"],
        condition=ids["condition"],
        native_hz=native_hz,
        shape=shape,
        channels=labels,
        units="uV (BBCI convention; unstated in header)",
        marker_source=str((p / "markers.csv").resolve()),
        context="continuous",
        status=status,
        reason=reason,
        sha256=sig_sha,
        extra={"info_json": str((p / "info.json").resolve()), "resolution": res_list},
    )


def inspect_source(
    path: Path,
    *,
    condition_filter: str = "realMove",
    electrode_map: dict[str, str] | None = None,
) -> SourceRecord:
    """Inspect one candidate file or BBCI recording folder without modifying disk."""
    p = path.resolve()
    if p.is_dir():
        if is_bbci_lossless_dir(p):
            return _inspect_bbci_dir(p, condition_filter=condition_filter, electrode_map=electrode_map)
        raise SourceError(f"Directory is not a recognized BBCI lossless_2500hz_v1 recording folder: {p}")
    ids = _infer_ids_from_name(p)
    sha = None
    try:
        sha = file_sha256(p)
    except OSError as exc:
        return SourceRecord(
            path=str(p),
            format=p.suffix.lower(),
            recording_id=p.stem,
            subject=ids["subject"],
            session=ids["session"],
            task=ids["task"],
            condition=ids["condition"],
            native_hz=None,
            shape=None,
            channels=[],
            units=None,
            marker_source=None,
            context="unknown",
            status="UNREADABLE",
            reason=f"Cannot read file: {exc}",
        )

    suffix = p.suffix.lower()

    # 1. BrainVision header
    if suffix == ".vhdr":
        try:
            hdr = _parse_brainvision_vhdr(p)
        except Exception as exc:
            return SourceRecord(
                path=str(p), format="brainvision", recording_id=p.stem,
                subject=ids["subject"], session=ids["session"], task=ids["task"],
                condition=ids["condition"], native_hz=None, shape=None, channels=[],
                units=None, marker_source=None, context="unknown",
                status="UNREADABLE", reason=f"BrainVision header parse failed: {exc}", sha256=sha,
            )
        labels = [c["label"] for c in hdr["channels"]]
        units_set = {c["unit"] for c in hdr["channels"] if c["unit"]}
        unit_str = sorted(units_set)[0] if len(units_set) == 1 else (",".join(sorted(units_set)) if units_set else None)
        data_file = hdr["data_file"]
        marker_file = hdr["marker_file"]
        shape = None
        if data_file and data_file.is_file() and hdr["num_channels"] > 0:
            itemsize = _bv_dtype(hdr["binary_format"]).itemsize
            n_total = data_file.stat().st_size // itemsize
            n_samples = n_total // hdr["num_channels"]
            shape = (n_samples, hdr["num_channels"])
        resolved, map_err = _resolve_eog_columns(labels, electrode_map)
        if not data_file or not data_file.is_file():
            status, reason = "UNREADABLE", f"Missing BrainVision DataFile: {data_file}"
        elif ids["condition"] not in {"unknown", condition_filter}:
            status, reason = "EXCLUDED_CONDITION", f"Condition '{ids['condition']}' != '{condition_filter}'"
        elif resolved is None:
            status = "EEG_ONLY_NO_EOG" if len(labels) >= 60 and not any("EOG" in l.upper() for l in labels) else "MISSING_EOG_CHANNELS"
            reason = map_err or "Missing EOG channels"
        elif hdr["native_hz"] is None:
            status, reason = "AMBIGUOUS", "Missing SamplingInterval in .vhdr"
        else:
            status, reason = "ELIGIBLE", "Continuous BrainVision file with 4 resolved EOG channels"
        return SourceRecord(
            path=str(p), format="brainvision", recording_id=p.stem,
            subject=ids["subject"], session=ids["session"], task=ids["task"],
            condition=ids["condition"], native_hz=hdr["native_hz"], shape=shape,
            channels=labels, units=unit_str,
            marker_source=str(marker_file) if marker_file and marker_file.is_file() else None,
            context="continuous", status=status, reason=reason, sha256=sha,
        )

    # 2. NumPy NPZ or NPY
    if suffix in {".npz", ".npy"}:
        sidecar = _sidecar_json_for(p)
        meta: dict[str, Any] = {}
        if sidecar is not None:
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except Exception as exc:
                return SourceRecord(
                    path=str(p), format=suffix.lstrip("."), recording_id=p.stem,
                    subject=ids["subject"], session=ids["session"], task=ids["task"],
                    condition=ids["condition"], native_hz=None, shape=None, channels=[],
                    units=None, marker_source=None, context="unknown",
                    status="UNREADABLE", reason=f"Invalid sidecar JSON {sidecar}: {exc}", sha256=sha,
                )
        subject = str(meta.get("subject", ids["subject"]))
        session = str(meta.get("session", ids["session"]))
        task = str(meta.get("task", ids["task"]))
        condition = str(meta.get("condition", ids["condition"]))
        rec_id = str(meta.get("recording_id", p.stem))
        native_hz = float(meta["native_hz"]) if meta.get("native_hz") is not None else None
        units = meta.get("units")
        labels = [str(x) for x in meta.get("channels", [])]
        context = str(meta.get("context", "unknown"))
        marker_src = str(sidecar) if (meta.get("markers") is not None or meta.get("marker_file")) else None

        try:
            if suffix == ".npy":
                arr = np.load(p, mmap_mode="r", allow_pickle=False)
                shape = tuple(int(d) for d in arr.shape)
            else:
                with np.load(p, allow_pickle=False) as z:
                    if "data" in z.files:
                        shape = tuple(int(d) for d in z["data"].shape)
                    elif "eog" in z.files:
                        shape = tuple(int(d) for d in z["eog"].shape)
                    elif "X" in z.files:
                        shape = tuple(int(d) for d in z["X"].shape)
                    else:
                        shape = None
                    if not labels and "channels" in z.files:
                        labels = [str(x) for x in z["channels"].tolist()]
                    if native_hz is None and "native_hz" in z.files:
                        native_hz = float(np.asarray(z["native_hz"]).item())
                    if units is None and "units" in z.files:
                        units = str(np.asarray(z["units"]).item())
                    if context == "unknown" and "context" in z.files:
                        context = str(np.asarray(z["context"]).item())
                    if marker_src is None and "markers" in z.files:
                        marker_src = str(p)
        except Exception as exc:
            return SourceRecord(
                path=str(p), format=suffix.lstrip("."), recording_id=rec_id,
                subject=subject, session=session, task=task, condition=condition,
                native_hz=native_hz, shape=None, channels=labels, units=units,
                marker_source=marker_src, context=context, status="UNREADABLE",
                reason=f"Cannot inspect NumPy archive: {exc}", sha256=sha,
            )

        # Auto-detect epoch-only 3D arrays
        if shape is not None and len(shape) == 3 and context == "unknown":
            context = "epoch_only"
        elif shape is not None and len(shape) == 2 and context == "unknown":
            context = "continuous"

        # Determine status
        if condition not in {"unknown", condition_filter}:
            status, reason = "EXCLUDED_CONDITION", f"Condition '{condition}' != '{condition_filter}'"
        elif shape is not None and len(shape) == 2 and (60 in shape) and not any("EOG" in l.upper() for l in labels):
            status, reason = "EEG_ONLY_NO_EOG", f"Array shape {shape} appears to be 60-channel EEG cache with no EOG electrodes"
        elif p.name.lower().startswith("eeg_") and not any("EOG" in l.upper() for l in labels):
            status, reason = "EEG_ONLY_NO_EOG", "Filename indicates EEG-only cache with no EOG channels"
        elif context == "epoch_only" or (shape is not None and len(shape) == 3):
            status, reason = "EPOCH_ONLY", f"Epoch-only array shape {shape} lacks continuous rest/context for full pipeline"
        else:
            resolved, map_err = _resolve_eog_columns(labels, electrode_map or meta.get("electrode_map"))
            if resolved is None:
                status, reason = "MISSING_EOG_CHANNELS", map_err or "Cannot resolve EOG1..EOG4"
            elif native_hz is None:
                status, reason = "AMBIGUOUS", "Missing native_hz in metadata"
            elif units is None:
                status, reason = "AMBIGUOUS", "Missing physical units in metadata"
            else:
                status, reason = "ELIGIBLE", "Continuous EOG export with 4 resolved channels and metadata"

        return SourceRecord(
            path=str(p), format=suffix.lstrip("."), recording_id=rec_id,
            subject=subject, session=session, task=task, condition=condition,
            native_hz=native_hz, shape=shape, channels=labels, units=units,
            marker_source=marker_src, context=context, status=status, reason=reason,
            sha256=sha, extra={"sidecar": str(sidecar) if sidecar else None},
        )

    # 3. MATLAB .mat (detect HDF5 v7.3 explicitly!)
    if suffix == ".mat":
        hdf5 = is_hdf5_mat(p)
        if hdf5:
            try:
                import h5py  # isolated optional dependency for v7.3 MAT files
                with h5py.File(p, "r") as hf:
                    top_keys = sorted(hf.keys())
                return SourceRecord(
                    path=str(p), format="mat_v73_hdf5", recording_id=p.stem,
                    subject=ids["subject"], session=ids["session"], task=ids["task"],
                    condition=ids["condition"], native_hz=None, shape=None,
                    channels=[], units=None, marker_source=None, context="unknown",
                    status="AMBIGUOUS",
                    reason=f"HDF5-based MATLAB v7.3 file detected; keys={top_keys}. Needs documented schema/channel map.",
                    sha256=sha, extra={"keys": top_keys, "hdf5": True},
                )
            except ImportError:
                return SourceRecord(
                    path=str(p), format="mat_v73_hdf5", recording_id=p.stem,
                    subject=ids["subject"], session=ids["session"], task=ids["task"],
                    condition=ids["condition"], native_hz=None, shape=None,
                    channels=[], units=None, marker_source=None, context="unknown",
                    status="UNREADABLE",
                    reason="HDF5-based MATLAB v7.3 file detected, but 'h5py' is not installed.",
                    sha256=sha, extra={"hdf5": True},
                )
            except Exception as exc:
                return SourceRecord(
                    path=str(p), format="mat_v73_hdf5", recording_id=p.stem,
                    subject=ids["subject"], session=ids["session"], task=ids["task"],
                    condition=ids["condition"], native_hz=None, shape=None,
                    channels=[], units=None, marker_source=None, context="unknown",
                    status="UNREADABLE",
                    reason=f"Failed to open HDF5 MATLAB v7.3 file: {exc}", sha256=sha,
                )
        else:
            try:
                from scipy.io import whosmat
                info = whosmat(str(p))
                var_summary = {name: (tuple(int(d) for d in shp), dt) for name, shp, dt in info}
                return SourceRecord(
                    path=str(p), format="mat_v5", recording_id=p.stem,
                    subject=ids["subject"], session=ids["session"], task=ids["task"],
                    condition=ids["condition"], native_hz=None, shape=None,
                    channels=[], units=None, marker_source=None, context="unknown",
                    status="AMBIGUOUS",
                    reason=f"MATLAB v5/v7 file inspected (vars={list(var_summary.keys())}); requires documented field mapping before loading.",
                    sha256=sha, extra={"variables": var_summary, "hdf5": False},
                )
            except Exception as exc:
                return SourceRecord(
                    path=str(p), format="mat_v5", recording_id=p.stem,
                    subject=ids["subject"], session=ids["session"], task=ids["task"],
                    condition=ids["condition"], native_hz=None, shape=None,
                    channels=[], units=None, marker_source=None, context="unknown",
                    status="UNREADABLE", reason=f"Failed to inspect MATLAB file: {exc}", sha256=sha,
                )

    return SourceRecord(
        path=str(p), format=suffix.lstrip(".") or "unknown", recording_id=p.stem,
        subject=ids["subject"], session=ids["session"], task=ids["task"],
        condition=ids["condition"], native_hz=None, shape=None, channels=[],
        units=None, marker_source=None, context="unknown", status="UNREADABLE",
        reason=f"Unsupported file format '{suffix}'", sha256=sha,
    )


def discover(
    source_root: str | Path,
    *,
    condition_filter: str = "realMove",
    electrode_map: dict[str, str] | None = None,
) -> list[SourceRecord]:
    """Recursively inventory candidate recordings without modifying the source tree.

    Deduplicates identical copies (same SHA-256 or identical logical recording key).
    """
    root = Path(source_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Source path does not exist: {root}")

    candidates: list[Path] = []
    if root.is_file() or is_bbci_lossless_dir(root):
        candidates.append(root)
    else:
        seen_dirs: set[Path] = set()
        for p in sorted(root.rglob("*")):
            if p.is_dir() and is_bbci_lossless_dir(p):
                candidates.append(p)
                seen_dirs.add(p)
                continue
            if not p.is_file():
                continue
            # Do not double-count signal.npy / markers.npz inside a BBCI recording folder
            if p.parent in seen_dirs:
                continue
            suf = p.suffix.lower()
            if suf in {".vhdr", ".npz", ".npy", ".mat"}:
                candidates.append(p)

    records: list[SourceRecord] = []
    seen_sha: dict[str, str] = {}
    seen_logical: dict[tuple[str, str, str, str], int] = {}

    for p in candidates:
        rec = inspect_source(p, condition_filter=condition_filter, electrode_map=electrode_map)
        # Deduplicate exact file copies and logical duplicates only among ELIGIBLE records
        # so excluded/EEG-only/epoch-only files retain their primary rejection reason.
        if rec.status == "ELIGIBLE":
            if rec.sha256 and rec.sha256 in seen_sha:
                rec.status = "DUPLICATE"
                rec.duplicate_of = seen_sha[rec.sha256]
                rec.reason = f"Exact SHA-256 duplicate of {rec.duplicate_of}"
            else:
                if rec.sha256:
                    seen_sha[rec.sha256] = rec.path
                if "unknown" not in {rec.subject, rec.session, rec.task, rec.condition}:
                    lkey = (rec.subject, rec.session, rec.task, rec.condition)
                    if lkey in seen_logical:
                        prev_idx = seen_logical[lkey]
                        prev_rec = records[prev_idx]
                        prev_hz = prev_rec.native_hz or 0.0
                        cur_hz = rec.native_hz or 0.0
                        if cur_hz > prev_hz:
                            # Prefer higher native sampling rate copy over already-downsampled copy
                            prev_rec.status = "DUPLICATE"
                            prev_rec.duplicate_of = rec.path
                            prev_rec.reason = f"Lower-rate logical duplicate for {lkey} of {rec.path}"
                            seen_logical[lkey] = len(records)
                        else:
                            rec.status = "DUPLICATE"
                            rec.duplicate_of = prev_rec.path
                            rec.reason = f"Logical duplicate for {lkey} of {prev_rec.path}"
                    else:
                        seen_logical[lkey] = len(records)
        records.append(rec)

    return records


def write_inventory_csv(records: list[SourceRecord], out_path: str | Path) -> Path:
    """Write reports/inventory.csv with all required P0.2 columns."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path", "format", "recording_id", "subject", "session", "task", "condition",
        "rate_hz", "shape", "channels", "units", "marker_source", "context",
        "status", "duplicate_of", "sha256", "reason",
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow(
                {
                    "path": r.path,
                    "format": r.format,
                    "recording_id": r.recording_id,
                    "subject": r.subject,
                    "session": r.session,
                    "task": r.task,
                    "condition": r.condition,
                    "rate_hz": r.native_hz if r.native_hz is not None else "",
                    "shape": str(r.shape) if r.shape is not None else "",
                    "channels": ";".join(r.channels),
                    "units": r.units or "",
                    "marker_source": r.marker_source or "",
                    "context": r.context,
                    "status": r.status,
                    "duplicate_of": r.duplicate_of or "",
                    "sha256": r.sha256 or "",
                    "reason": r.reason,
                }
            )
    return out


def _ensure_time_first(arr: np.ndarray, n_channels: int, orientation: str | None) -> np.ndarray:
    """Orient 2D array to (samples, channels) strictly using documented metadata."""
    if arr.ndim != 2:
        raise SourceError(f"Expected 2D continuous array, got shape {arr.shape}")
    if orientation is not None:
        ori = orientation.strip().lower()
        if ori in {"samples_by_channels", "time_first", "(samples,channels)", "tc"}:
            if arr.shape[1] != n_channels:
                raise SourceError(f"Documented time-first array shape {arr.shape} does not match {n_channels} channels")
            return arr
        if ori in {"channels_by_samples", "channel_first", "(channels,samples)", "ct"}:
            if arr.shape[0] != n_channels:
                raise SourceError(f"Documented channel-first array shape {arr.shape} does not match {n_channels} channels")
            return arr.T
        raise SourceError(f"Unrecognized orientation declaration: {orientation!r}")
    # Without orientation metadata, reject ambiguous square arrays
    if arr.shape[0] == arr.shape[1]:
        raise SourceError(f"Ambiguous square array shape {arr.shape}; explicit orientation metadata required")
    if arr.shape[1] == n_channels:
        return arr
    if arr.shape[0] == n_channels:
        return arr.T
    raise SourceError(f"Neither axis of shape {arr.shape} matches {n_channels} labelled channels")


def _load_bbci_dir(
    rec_dir: Path,
    *,
    electrode_map: dict[str, str] | None = None,
    units_override: str | None = None,
    time_origin_s: float | None = None,
) -> LoadedRecording:
    """Load one BBCI lossless_2500hz_v1 folder into calibrated float64 (samples, 4) uV.

    Reads info.json independently per recording, converts int16 -> float64 * resolution[k]
    BEFORE bipolar derivation, maps [hEOG_L, vEOG_U, vEOG_D, hEOG_R] -> [EOG1, EOG2, EOG3, EOG4]
    so derive_bipolar computes exact HEOG = hEOG_L - hEOG_R and VEOG = vEOG_U - vEOG_D,
    and reads markers.csv preserving 1-based MATLAB pos_orig.
    """
    p = rec_dir.resolve()
    info = json.loads((p / "info.json").read_text(encoding="utf-8"))
    sig_info = info["signal"]
    rec_id = str(info.get("canonical_id", p.name))
    ids = _infer_ids_from_name(Path(rec_id))
    labels = [str(x) for x in sig_info["clab"]]
    res_list = [float(r) for r in sig_info["resolution"]]
    native_hz = float(sig_info["fs"])
    if native_hz <= 0 or not math.isfinite(native_hz):
        raise SourceError(f"Invalid signal.fs ({native_hz}) in {p / 'info.json'}")

    sig_path = p / sig_info.get("file", "signal.npy")
    if not sig_path.is_file():
        raise SourceError(f"Missing signal file: {sig_path}")

    # Verify read-only SHA-256 integrity if recorded in info.json
    expected_sha = (info.get("files_sha256") or {}).get(sig_path.name)
    actual_sha = file_sha256(sig_path)
    if expected_sha and actual_sha != expected_sha:
        raise SourceError(f"SHA-256 mismatch for {sig_path}: expected {expected_sha}, got {actual_sha}")

    raw_int = np.load(sig_path, allow_pickle=False)
    if raw_int.ndim != 2 or raw_int.shape[1] != len(labels):
        raise SourceError(f"Unexpected signal.npy shape {raw_int.shape} for {len(labels)} labels in {p}")
    if len(res_list) != len(labels):
        raise SourceError(f"Resolution count ({len(res_list)}) != channel label count ({len(labels)}) in {p}")

    eff_map = electrode_map
    if eff_map is None and all(lbl in labels for lbl in BBCI_ELECTRODE_ALIASES.values()):
        eff_map = dict(BBCI_ELECTRODE_ALIASES)
    resolved, err = _resolve_eog_columns(labels, eff_map)
    if resolved is None:
        raise SourceError(f"Cannot resolve BBCI EOG channels in {p}: {err}")

    # Determine unit conversion (BBCI convention is uV; allow explicit override if ever stated otherwise)
    u_raw = units_override or "uV"
    u_canon, u_factor = normalize_unit(u_raw)
    if u_factor is None or u_canon is None:
        raise SourceError(f"Unknown unit override {u_raw!r}")

    n_samp = raw_int.shape[0]
    selected = np.empty((n_samp, 4), dtype=np.float64)
    channel_map: list[dict[str, Any]] = []
    for out_col, entry in enumerate(resolved):
        src_col = entry["source_column"]
        res_k = res_list[src_col]
        if res_k <= 0 or not math.isfinite(res_k):
            raise SourceError(f"Invalid resolution[{src_col}]={res_k} in {p / 'info.json'}")
        # Convert int16 -> float64 and multiply by per-channel resolution factor ONCE
        selected[:, out_col] = raw_int[:, src_col].astype(np.float64) * res_k * u_factor
        channel_map.append(
            {
                "source_column": src_col,
                "original_label": entry["original_label"],
                "electrode_identity": entry["electrode_identity"],
                "reference": "BBCI_unipolar_source",
                "raw_unit": "int16_scaled_uV_BBCI_convention" if units_override is None else u_raw,
                "canonical_unit": u_canon,
                "header_resolution": res_k,
                "conversion_to_uv": res_k * u_factor,
                "evidence": f"{entry['evidence']};info.json.signal.resolution[{src_col}]",
            }
        )

    # Read markers.csv and build raw movement markers linked to preceding/following Rest
    mk_df = pd.read_csv(p / "markers.csv")
    mrk = mk_df[mk_df["source"] == "mrk"].sort_values("pos_orig").reset_index(drop=True)
    raw_markers: list[dict[str, Any]] = []
    last_rest_pos: float | None = None
    trial_counter = 0
    for r_idx, mrow in mrk.iterrows():
        cname = str(mrow["class_name"]) if pd.notna(mrow["class_name"]) else ""
        pos_orig = float(mrow["pos_orig"])
        if cname.strip().lower() == "rest":
            last_rest_pos = pos_orig
            continue
        if cname.strip().lower() in BBCI_NON_MOVEMENT_MARKERS:
            continue
        # Find immediately following Rest marker as verified execution end
        follow_rest_pos: float | None = None
        if r_idx + 1 < len(mrk):
            nxt_name = str(mrk.loc[r_idx + 1, "class_name"]) if pd.notna(mrk.loc[r_idx + 1, "class_name"]) else ""
            if nxt_name.strip().lower() == "rest":
                follow_rest_pos = float(mrk.loc[r_idx + 1, "pos_orig"])
        # Derive provisional cue_start = exec_start - 3.0 s (protocol: NO explicit cue marker exists)
        # Convert pos_orig (1-based) to seconds once in resolve_markers via index_base=1!
        exec_s_calc = (pos_orig - 1.0) / native_hz
        cue_s_est = exec_s_calc - 3.0
        cue_pos_est = (cue_s_est * native_hz) + 1.0  # kept in 1-based units so _to_seconds gives exact cue_s_est

        raw_markers.append(
            {
                "row_index": int(mrow.get("index_in_source", r_idx)),
                "original_trial_id": f"T{trial_counter:03d}",
                "marker_code": f"toe_{int(mrow['toe'])}" if pd.notna(mrow.get("toe")) else "",
                "class_name": cname,
                "class_index": int(mrow["class_index"]) if pd.notna(mrow.get("class_index")) else -1,
                "pos_orig": pos_orig,
                "rest_start": last_rest_pos,
                "cue_start": cue_pos_est if last_rest_pos is not None else None,
                "exec_start": pos_orig,
                "exec_end": follow_rest_pos,
                "time_unit": "sample",
                "index_base": 1,
                "marker_role": "execution_onset",
                "cue_estimated_from_protocol": True,
                "after_pause": bool(last_rest_pos is not None and ((pos_orig - last_rest_pos) / native_hz > 10.0)),
            }
        )
        trial_counter += 1

    # Capture int16 extreme sample counts (expected ~1-2 per channel from lossless max-range quantization)
    ext_pos = {labels[c]: int((raw_int[:, c] == 32767).sum()) for c in range(len(labels))}
    ext_neg = {labels[c]: int((raw_int[:, c] <= -32767).sum()) for c in range(len(labels))}

    meta = {
        "recording_id": rec_id,
        "format": "bbci_lossless_v1",
        "source_member": info.get("source_member"),
        "archive": info.get("archive"),
        "signal_sha256": actual_sha,
        "original_shape": list(raw_int.shape),
        "original_dtype": str(raw_int.dtype),
        "original_clab": labels,
        "resolution": res_list,
        "physical_units_note": sig_info.get("physical_units_note"),
        "units_confirmed_in_header": False,
        "units_basis": "BBCI convention (uV) corroborated by physiological EOG amplitude magnitude",
        "bipolar_label_formula": {"HEOG": "hEOG_L - hEOG_R", "VEOG": "vEOG_U - vEOG_D"},
        "int16_extreme_pos_counts": ext_pos,
        "int16_extreme_neg_counts": ext_neg,
        "n_total_markers_csv": int(len(mk_df)),
        "n_rest_markers": int((mrk["class_name"].astype(str).str.lower() == "rest").sum()),
        "n_movement_markers": int(trial_counter),
        "has_explicit_cue_marker": False,
        "cue_estimation_rule": "exec_start_s - 3.0 s (provisional from Jeong et al. 2020 protocol; no explicit cue trigger in markers.csv)",
        "flags": info.get("flags", []),
        "damaged_channels": info.get("damaged_channels", []),
        "header_applied_once": True,
    }
    return LoadedRecording(
        recording_id=rec_id,
        source_path=str(p),
        format="bbci_lossless_v1",
        subject=ids["subject"],
        session=ids["session"],
        task=ids["task"],
        condition=ids["condition"],
        data_uv=selected,
        native_hz=native_hz,
        time_origin_s=float(time_origin_s or 0.0),
        units_raw="uV (BBCI convention)",
        conversion_factor=res_list[0] * u_factor,
        channel_map=channel_map,
        raw_markers=raw_markers,
        metadata=meta,
    )


def load_recording(
    source_path: str | Path,
    *,
    electrode_map: dict[str, str] | None = None,
    units_override: str | None = None,
    time_origin_s: float | None = None,
) -> LoadedRecording:
    """Load one continuous recording, resolve EOG1..EOG4 strictly, and calibrate to float64 uV."""
    p = Path(source_path).expanduser().resolve()
    if is_bbci_lossless_dir(p):
        return _load_bbci_dir(p, electrode_map=electrode_map, units_override=units_override, time_origin_s=time_origin_s)
    suf = p.suffix.lower()

    if suf == ".vhdr":
        hdr = _parse_brainvision_vhdr(p)
        data_file = hdr["data_file"]
        if data_file is None or not data_file.is_file():
            raise SourceError(f"BrainVision DataFile missing: {data_file}")
        if hdr["native_hz"] is None or hdr["native_hz"] <= 0:
            raise SourceError("BrainVision header missing valid SamplingInterval")
        dtype = _bv_dtype(hdr["binary_format"])
        raw = np.fromfile(data_file, dtype=dtype)
        n_ch = hdr["num_channels"]
        if n_ch <= 0 or raw.size % n_ch != 0:
            raise SourceError(f"Binary size ({raw.size}) not divisible by NumberOfChannels ({n_ch})")
        n_samp = raw.size // n_ch
        if hdr["orientation"] == "MULTIPLEXED":
            mat = raw.reshape(n_samp, n_ch)
        elif hdr["orientation"] == "VECTORIZED":
            mat = raw.reshape(n_ch, n_samp).T
        else:
            raise SourceError(f"Unsupported BrainVision DataOrientation: {hdr['orientation']}")
        labels = [c["label"] for c in hdr["channels"]]
        resolved, err = _resolve_eog_columns(labels, electrode_map)
        if resolved is None:
            raise SourceError(f"Cannot resolve EOG channels in {p}: {err}")

        selected = np.empty((n_samp, 4), dtype=np.float64)
        channel_map: list[dict[str, Any]] = []
        raw_units_list: list[str] = []
        factors_list: list[float] = []
        for out_col, entry in enumerate(resolved):
            cinfo = hdr["channels"][entry["source_column"]]
            u_raw = units_override or cinfo["unit"]
            u_canon, u_factor = normalize_unit(u_raw)
            if u_factor is None or u_canon is None:
                raise SourceError(f"Unknown or missing unit {u_raw!r} for channel {entry['original_label']}")
            res = float(cinfo["resolution"])
            # Apply header resolution and unit conversion ONCE
            selected[:, out_col] = mat[:, entry["source_column"]].astype(np.float64) * res * u_factor
            raw_units_list.append(u_canon)
            factors_list.append(res * u_factor)
            channel_map.append(
                {
                    "source_column": entry["source_column"],
                    "original_label": entry["original_label"],
                    "electrode_identity": entry["electrode_identity"],
                    "reference": cinfo["reference"],
                    "raw_unit": u_raw,
                    "canonical_unit": u_canon,
                    "header_resolution": res,
                    "conversion_to_uv": res * u_factor,
                    "evidence": entry["evidence"],
                }
            )
        markers = _parse_brainvision_vmrk(hdr["marker_file"]) if (hdr["marker_file"] and hdr["marker_file"].is_file()) else []
        ids = _infer_ids_from_name(p)
        return LoadedRecording(
            recording_id=p.stem,
            source_path=str(p),
            format="brainvision",
            subject=ids["subject"],
            session=ids["session"],
            task=ids["task"],
            condition=ids["condition"],
            data_uv=selected,
            native_hz=float(hdr["native_hz"]),
            time_origin_s=float(time_origin_s or 0.0),
            units_raw=",".join(sorted(set(raw_units_list))),
            conversion_factor=factors_list[0],
            channel_map=channel_map,
            raw_markers=markers,
            metadata={"binary_format": hdr["binary_format"], "orientation": hdr["orientation"], "header_applied_once": True},
        )

    if suf in {".npz", ".npy"}:
        sidecar = _sidecar_json_for(p)
        meta: dict[str, Any] = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar else {}
        if suf == ".npy":
            raw_arr = np.load(p, allow_pickle=False)
            markers = list(meta.get("markers", []))
        else:
            with np.load(p, allow_pickle=False) as z:
                key = "data" if "data" in z.files else ("eog" if "eog" in z.files else None)
                if key is None:
                    raise SourceError(f"NPZ archive {p} missing 'data' or 'eog' array (found {z.files})")
                raw_arr = np.asarray(z[key])
                if "channels" in z.files and "channels" not in meta:
                    meta["channels"] = [str(x) for x in z["channels"].tolist()]
                if "native_hz" in z.files and "native_hz" not in meta:
                    meta["native_hz"] = float(np.asarray(z["native_hz"]).item())
                if "units" in z.files and "units" not in meta:
                    meta["units"] = str(np.asarray(z["units"]).item())
                markers = list(meta.get("markers", []))

        labels = [str(x) for x in meta.get("channels", [])]
        if not labels:
            raise SourceError(f"Missing channel labels for {p}")
        orientation = meta.get("orientation")
        data_tf = _ensure_time_first(raw_arr, len(labels), orientation)

        eff_map = electrode_map if electrode_map is not None else meta.get("electrode_map")
        resolved, err = _resolve_eog_columns(labels, eff_map)
        if resolved is None:
            raise SourceError(f"Cannot resolve EOG channels in {p}: {err}")

        u_raw = units_override or meta.get("units")
        u_canon, u_factor = normalize_unit(u_raw)
        if u_factor is None or u_canon is None:
            raise SourceError(f"Unknown or missing physical units {u_raw!r} for {p}")

        native_hz = meta.get("native_hz")
        if native_hz is None or float(native_hz) <= 0:
            raise SourceError(f"Missing or invalid native_hz ({native_hz!r}) for {p}")

        # Respect header resolution once (default 1.0)
        hdr_res = float(meta.get("resolution", 1.0))
        if bool(meta.get("reader_already_calibrated", False)):
            total_factor = 1.0 if u_canon == "uV" else u_factor
        else:
            total_factor = hdr_res * u_factor

        selected = np.empty((data_tf.shape[0], 4), dtype=np.float64)
        channel_map = []
        refs = meta.get("references", {})
        for out_col, entry in enumerate(resolved):
            src_col = entry["source_column"]
            selected[:, out_col] = data_tf[:, src_col].astype(np.float64) * total_factor
            channel_map.append(
                {
                    "source_column": src_col,
                    "original_label": entry["original_label"],
                    "electrode_identity": entry["electrode_identity"],
                    "reference": refs.get(entry["original_label"], meta.get("reference", "unknown")),
                    "raw_unit": u_raw,
                    "canonical_unit": u_canon,
                    "header_resolution": hdr_res,
                    "conversion_to_uv": total_factor,
                    "evidence": entry["evidence"],
                }
            )

        ids = _infer_ids_from_name(p)
        t0 = float(time_origin_s if time_origin_s is not None else meta.get("time_origin_s", 0.0))
        return LoadedRecording(
            recording_id=str(meta.get("recording_id", p.stem)),
            source_path=str(p),
            format=suf.lstrip("."),
            subject=str(meta.get("subject", ids["subject"])),
            session=str(meta.get("session", ids["session"])),
            task=str(meta.get("task", ids["task"])),
            condition=str(meta.get("condition", ids["condition"])),
            data_uv=selected,
            native_hz=float(native_hz),
            time_origin_s=t0,
            units_raw=str(u_raw),
            conversion_factor=total_factor,
            channel_map=channel_map,
            raw_markers=markers,
            metadata=meta,
        )

    raise SourceError(f"Unsupported or unverified recording format for direct loading: {p}")


def write_channel_map_csv(recordings: list[LoadedRecording], out_path: str | Path) -> Path:
    """Save reports/channel_map.csv documenting source columns, labels, units, and evidence."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "recording_id", "source_path", "source_column", "original_label",
        "electrode_identity", "reference", "raw_unit", "canonical_unit",
        "header_resolution", "conversion_to_uv", "evidence",
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for rec in recordings:
            for cm in rec.channel_map:
                w.writerow({"recording_id": rec.recording_id, "source_path": rec.source_path, **cm})
    return out


def _to_seconds(val: float | int | None, time_unit: str, index_base: int, native_hz: float) -> float | None:
    """Convert raw marker position to seconds relative to sample zero ONCE."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    tu = time_unit.strip().lower()
    if tu in {"sample", "samples"}:
        if index_base not in {0, 1}:
            raise SourceError(f"Invalid index_base {index_base}; must be 0 or 1")
        return (float(val) - float(index_base)) / float(native_hz)
    if tu in {"s", "sec", "second", "seconds"}:
        return float(val)
    if tu in {"ms", "msec", "millisecond", "milliseconds"}:
        return float(val) / 1000.0
    raise SourceError(f"Unsupported marker time_unit: {time_unit!r}")


def resolve_markers(
    rec: LoadedRecording,
    *,
    marker_schema: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build the canonical trial event ledger preserving source IDs, task-qualified labels, and exact timing.

    Never assumes MATLAB positions are samples; requires explicit time_unit and index_base per marker
    or schema. Never adds 3 seconds to a verified execution onset.
    """
    schema = marker_schema or rec.metadata.get("marker_schema") or {}
    default_unit = schema.get("time_unit", "sample")
    default_base = int(schema.get("index_base", 0))
    rows: list[dict[str, Any]] = []

    for i, m in enumerate(rec.raw_markers):
        t_unit = str(m.get("time_unit", default_unit))
        idx_base = int(m.get("index_base", default_base))
        subj = str(m.get("subject", rec.subject))
        sess = str(m.get("session", rec.session))
        task = str(m.get("task", rec.task))
        cond = str(m.get("condition", rec.condition))
        rec_id = str(m.get("recording_id", rec.recording_id))
        trial_id = str(m.get("original_trial_id", m.get("trial_id", i)))
        src_class = str(m.get("class_name", m.get("label", "unknown")))
        src_class_idx = m.get("class_index", "")
        raw_marker = str(m.get("marker_code", m.get("raw_marker", "")))

        # Task-qualified label keeps reaching::Left distinct from twist::Left
        task_label = f"{task}::{src_class}"
        label_note = KNOWN_LABEL_NOTES.get(src_class.strip().lower(), "")

        rest_s = _to_seconds(m.get("rest_start"), t_unit, idx_base, rec.native_hz)
        cue_s = _to_seconds(m.get("cue_start"), t_unit, idx_base, rec.native_hz)
        exec_start_s = _to_seconds(m.get("exec_start", m.get("position")), t_unit, idx_base, rec.native_hz)
        exec_end_s = _to_seconds(m.get("exec_end"), t_unit, idx_base, rec.native_hz)

        # Explicitly respect whether cue_to_exec_s is documented (never blindly assume +3s)
        marker_role = str(m.get("marker_role", schema.get("marker_role", "execution_onset")))
        if marker_role == "instruction_cue":
            cue_to_exec = m.get("cue_to_exec_s", schema.get("cue_to_exec_s"))
            if cue_to_exec is None:
                exec_start_s = None
                timing_status = "unresolved_cue_to_exec"
            else:
                cue_s = exec_start_s
                exec_start_s = (cue_s + float(cue_to_exec)) if cue_s is not None else None
                timing_status = "derived_from_documented_cue_offset"
        elif marker_role == "execution_onset":
            timing_status = "direct_execution_onset" if exec_start_s is not None else "missing_exec_start"
        else:
            raise SourceError(f"Unsupported marker_role: {marker_role!r}")

        trial_uid = f"{subj}|{sess}|{task}|{cond}|{rec_id}|{trial_id}"
        rows.append(
            {
                "trial_uid": trial_uid,
                "source_row": int(m.get("row_index", i)),
                "subject": subj,
                "session": sess,
                "task": task,
                "condition": cond,
                "recording_id": rec_id,
                "original_trial_id": trial_id,
                "raw_marker": raw_marker,
                "source_class_name": src_class,
                "source_class_index": src_class_idx,
                "task_qualified_label": task_label,
                "label_note": label_note,
                "rest_start_s": rest_s,
                "cue_start_s": cue_s,
                "exec_start_s": exec_start_s,
                "exec_end_s": exec_end_s,
                "time_unit": t_unit,
                "index_base": idx_base,
                "clock_origin_s": rec.time_origin_s,
                "marker_role": marker_role,
                "timing_status": timing_status,
                "cue_estimated_from_protocol": bool(m.get("cue_estimated_from_protocol", False)),
                "pos_orig": m.get("pos_orig", ""),
                "after_pause": bool(m.get("after_pause", False)),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Enforce unique canonical keys
    dups = df[df["trial_uid"].duplicated(keep=False)]
    if not dups.empty:
        raise SourceError(f"Duplicate canonical trial_uid(s) detected: {sorted(dups['trial_uid'].unique().tolist())}")

    # Verify strictly increasing execution onsets within each recording (ignoring None/NaN)
    valid_onsets = df["exec_start_s"].dropna().to_numpy(dtype=np.float64)
    if valid_onsets.size > 1 and not np.all(np.diff(valid_onsets) > 0):
        raise SourceError(f"Execution onsets are not strictly increasing in recording '{rec.recording_id}'")

    return df


def audit_eeg_alignment(
    eog_events: pd.DataFrame,
    eeg_trial_table: pd.DataFrame,
    *,
    eeg_hz: float = 250.0,
    max_diff_s: float = 0.004,
) -> dict[str, Any]:
    """Compare EOG event ledger against an independent EEG trial table by trial_uid and timestamps.

    Never aligns by row count alone. Requires agreement within one 250 Hz sample (4 ms) by default.
    """
    if "trial_uid" not in eog_events.columns or "trial_uid" not in eeg_trial_table.columns:
        raise SourceError("Both EOG and EEG tables must contain 'trial_uid' for alignment auditing")

    eeg = eeg_trial_table.copy()
    if "exec_start_s" not in eeg.columns:
        if "onset_250" in eeg.columns:
            eeg["exec_start_s"] = eeg["onset_250"].astype(float) / float(eeg_hz)
        else:
            raise SourceError("EEG trial table must contain 'exec_start_s' or 'onset_250'")

    eog_ids = set(eog_events["trial_uid"].astype(str))
    eeg_ids = set(eeg["trial_uid"].astype(str))
    matched_ids = sorted(eog_ids & eeg_ids)
    only_eog = sorted(eog_ids - eeg_ids)
    only_eeg = sorted(eeg_ids - eog_ids)

    if not matched_ids:
        return {
            "status": "FAIL",
            "matched_count": 0,
            "only_eog_count": len(only_eog),
            "only_eeg_count": len(only_eeg),
            "only_eog": only_eog,
            "only_eeg": only_eeg,
            "max_abs_offset_s": None,
            "mean_offset_s": None,
            "drift_s": None,
            "within_tolerance": False,
        }

    m = eog_events.merge(
        eeg[["trial_uid", "exec_start_s"] + (["task_qualified_label"] if "task_qualified_label" in eeg.columns else [])],
        on="trial_uid",
        suffixes=("_eog", "_eeg"),
        how="inner",
    ).sort_values("exec_start_s_eog")

    offsets = (m["exec_start_s_eog"].to_numpy(dtype=np.float64) - m["exec_start_s_eeg"].to_numpy(dtype=np.float64))
    abs_offsets = np.abs(offsets)
    max_abs = float(np.nanmax(abs_offsets))
    mean_off = float(np.nanmean(offsets))
    drift = float(offsets[-1] - offsets[0]) if len(offsets) > 1 else 0.0

    label_mismatches = 0
    if "task_qualified_label_eog" in m.columns and "task_qualified_label_eeg" in m.columns:
        label_mismatches = int((m["task_qualified_label_eog"].astype(str) != m["task_qualified_label_eeg"].astype(str)).sum())

    within_tol = (max_abs <= max_diff_s + 1e-12) and (label_mismatches == 0)
    return {
        "status": "PASS" if (within_tol and not only_eog and not only_eeg) else "FAIL",
        "matched_count": len(matched_ids),
        "only_eog_count": len(only_eog),
        "only_eeg_count": len(only_eeg),
        "only_eog": only_eog,
        "only_eeg": only_eeg,
        "max_abs_offset_s": max_abs,
        "mean_offset_s": mean_off,
        "drift_s": drift,
        "label_mismatches": label_mismatches,
        "within_tolerance": within_tol,
        "tolerance_s": max_diff_s,
    }
