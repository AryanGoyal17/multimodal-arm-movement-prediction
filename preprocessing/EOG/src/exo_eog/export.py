"""Atomic recording export, run manifest, and standalone independent verifier (P6.1, P6.2).

The independent verification functions below intentionally do NOT import any production
transformation function from exo_eog.signal, exo_eog.events, or exo_eog.quality.
They reconstruct waveforms, timestamps, masks, and offsets directly from source files
and standard NumPy/SciPy primitives.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import signal as sp_signal

from exo_eog import __version__
from exo_eog.io_eog import file_sha256, load_recording, resolve_markers


class ExportError(RuntimeError):
    """Raised when atomic export or post-write verification fails."""


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write bytes via temp file in destination directory and atomically replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(dest: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON atomically with NaN/Inf sanitized to null."""
    text = json.dumps(payload, indent=2, default=_json_default, allow_nan=False)
    atomic_write_bytes(dest, text.encode("utf-8"))


def _validate_npz_payload(npz_path: Path, expected_n: int, expected_ep_len: int) -> None:
    """Reload NPZ with allow_pickle=False and verify required keys, dtypes, and shapes."""
    required = {"X_uv", "blink_mask", "valid", "review", "baseline_uv", "trial_uid", "onset_250"}
    with np.load(npz_path, allow_pickle=False) as z:
        missing = required - set(z.files)
        if missing:
            raise ExportError(f"NPZ missing required key(s): {sorted(missing)}")
        if z["X_uv"].dtype != np.float32 or z["X_uv"].shape != (expected_n, 2, expected_ep_len):
            raise ExportError(f"Bad X_uv spec: dtype={z['X_uv'].dtype}, shape={z['X_uv'].shape}")
        if z["blink_mask"].dtype != np.bool_ or z["blink_mask"].shape != (expected_n, expected_ep_len):
            raise ExportError(f"Bad blink_mask spec: dtype={z['blink_mask'].dtype}, shape={z['blink_mask'].shape}")
        if z["valid"].dtype != np.bool_ or z["valid"].shape != (expected_n,):
            raise ExportError(f"Bad valid spec: dtype={z['valid'].dtype}, shape={z['valid'].shape}")
        if z["review"].dtype != np.bool_ or z["review"].shape != (expected_n,):
            raise ExportError(f"Bad review spec: dtype={z['review'].dtype}, shape={z['review'].shape}")
        if z["baseline_uv"].dtype != np.float64 or z["baseline_uv"].shape != (expected_n, 2):
            raise ExportError(f"Bad baseline_uv spec: dtype={z['baseline_uv'].dtype}, shape={z['baseline_uv'].shape}")
        if z["onset_250"].dtype != np.int64 or z["onset_250"].shape != (expected_n,):
            raise ExportError(f"Bad onset_250 spec: dtype={z['onset_250'].dtype}, shape={z['onset_250'].shape}")
        if z["trial_uid"].dtype.kind != "U" or z["trial_uid"].shape != (expected_n,):
            raise ExportError(f"Bad trial_uid spec: dtype={z['trial_uid'].dtype}, shape={z['trial_uid'].shape}")
        if len(set(z["trial_uid"].tolist())) != expected_n:
            raise ExportError("Duplicate trial_uid values detected inside saved NPZ")


def write_recording(
    out_dir: str | Path,
    *,
    recording_id: str,
    epochs_uv_f64: np.ndarray,
    blink_mask: np.ndarray,
    trials_df: pd.DataFrame,
    intervals_df: pd.DataFrame,
    metadata: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Atomically write epochs.npz, trials.csv, intervals.csv, and metadata.json for one recording.

    Uses temp files, reloads NPZ with allow_pickle=False before atomic replacement, and refuses
    to overwrite an existing directory containing conflicting recording_id unless overwrite=True.
    """
    rec_dir = Path(out_dir) / recording_id
    if rec_dir.exists() and (rec_dir / "metadata.json").is_file() and not overwrite:
        existing = json.loads((rec_dir / "metadata.json").read_text(encoding="utf-8"))
        if existing.get("recording_id") != recording_id:
            raise ExportError(f"Conflicting recording_id in existing directory {rec_dir}")
        raise ExportError(f"Output directory already exists for '{recording_id}': {rec_dir}. Use a new run_id.")

    rec_dir.mkdir(parents=True, exist_ok=True)
    n_trials, n_ch, ep_len = epochs_uv_f64.shape
    if n_ch != 2 or len(trials_df) != n_trials:
        raise ExportError("Epoch array and trials_df dimensions do not match")

    # Cast primary unscaled output to float32 preserving NaNs
    x_uv = np.asarray(epochs_uv_f64, dtype=np.float32)
    bm = np.asarray(blink_mask, dtype=bool)
    valid_arr = trials_df["valid"].to_numpy(dtype=bool)
    review_arr = trials_df["review"].to_numpy(dtype=bool)
    baseline_arr = trials_df[["baseline_heog_uv", "baseline_veog_uv"]].to_numpy(dtype=np.float64)
    onset_arr = trials_df["onset_250"].to_numpy(dtype=np.int64)
    uids = trials_df["trial_uid"].astype(str).to_numpy()
    uid_arr = np.asarray(uids, dtype=f"<U{max(1, max((len(u) for u in uids), default=1))}")

    if len(set(uids.tolist())) != n_trials:
        raise ExportError("Refusing export: duplicate trial_uid entries in trials_df")

    # Write NPZ via temporary handle, verify reload, then atomic replace
    npz_dest = rec_dir / "epochs.npz"
    fd, tmp_npz_name = tempfile.mkstemp(dir=rec_dir, prefix=".epochs.", suffix=".npz")
    tmp_npz = Path(tmp_npz_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(
                fh,
                X_uv=x_uv,
                blink_mask=bm,
                valid=valid_arr,
                review=review_arr,
                baseline_uv=baseline_arr,
                trial_uid=uid_arr,
                onset_250=onset_arr,
            )
            fh.flush()
            os.fsync(fh.fileno())
        _validate_npz_payload(tmp_npz, n_trials, ep_len)
        # Double-check float32 cast equivalence including NaNs
        with np.load(tmp_npz, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["X_uv"], x_uv)
        os.replace(tmp_npz, npz_dest)
    except Exception:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
        raise

    # Write trials.csv atomically (blank fields for NaN/None)
    csv_dest = rec_dir / "trials.csv"
    csv_bytes = trials_df.to_csv(index=False, na_rep="").encode("utf-8")
    atomic_write_bytes(csv_dest, csv_bytes)

    # Write intervals.csv atomically
    iv_dest = rec_dir / "intervals.csv"
    iv_bytes = intervals_df.to_csv(index=False, na_rep="").encode("utf-8")
    atomic_write_bytes(iv_dest, iv_bytes)

    # Enrich metadata.json with library versions and output checksums
    full_meta = dict(metadata)
    full_meta["exo_eog_version"] = __version__
    full_meta["python_version"] = platform.python_version()
    full_meta["numpy_version"] = np.__version__
    full_meta["scipy_version"] = scipy.__version__
    full_meta["pandas_version"] = pd.__version__
    full_meta["scaled"] = False
    full_meta["output_units"] = "uV"
    full_meta["channel_order"] = ["HEOG", "VEOG"]
    full_meta["artifact_checksums"] = {
        "epochs.npz": file_sha256(npz_dest),
        "trials.csv": file_sha256(csv_dest),
        "intervals.csv": file_sha256(iv_dest),
    }
    meta_dest = rec_dir / "metadata.json"
    atomic_write_json(meta_dest, full_meta)

    return {
        "recording_id": recording_id,
        "output_dir": str(rec_dir),
        "epochs_npz": str(npz_dest),
        "trials_csv": str(csv_dest),
        "intervals_csv": str(iv_dest),
        "metadata_json": str(meta_dest),
        "epochs_sha256": full_meta["artifact_checksums"]["epochs.npz"],
        "trials_sha256": full_meta["artifact_checksums"]["trials.csv"],
        "n_trials": int(n_trials),
        "n_valid": int(valid_arr.sum()),
        "n_invalid": int((~valid_arr).sum()),
        "n_review": int(review_arr.sum()),
    }


def write_manifest(
    run_dir: str | Path,
    manifest_rows: list[dict[str, Any]],
    *,
    source_root: str | Path | None = None,
) -> Path:
    """Write run-level manifest.csv with relative paths, checksums, counts, and status."""
    out_root = Path(run_dir).resolve()
    src_root = Path(source_root).resolve() if source_root is not None else None
    manifest_path = out_root / "manifest.csv"

    fieldnames = [
        "recording_id", "source_rel_path", "output_rel_dir", "source_sha256",
        "epochs_sha256", "trials_sha256", "config_hash",
        "n_trials", "n_valid", "n_invalid", "n_review",
        "recording_flagged_for_review", "status", "failure_detail",
    ]
    lines: list[dict[str, Any]] = []
    for row in manifest_rows:
        sp = row.get("source_path", "")
        op = row.get("output_dir", "")
        try:
            s_rel = str(Path(sp).resolve().relative_to(src_root)) if (src_root and sp) else sp
        except ValueError:
            s_rel = sp
        try:
            o_rel = str(Path(op).resolve().relative_to(out_root)) if op else op
        except ValueError:
            o_rel = op
        lines.append(
            {
                "recording_id": row.get("recording_id", ""),
                "source_rel_path": s_rel,
                "output_rel_dir": o_rel,
                "source_sha256": row.get("source_sha256", ""),
                "epochs_sha256": row.get("epochs_sha256", ""),
                "trials_sha256": row.get("trials_sha256", ""),
                "config_hash": row.get("config_hash", ""),
                "n_trials": row.get("n_trials", ""),
                "n_valid": row.get("n_valid", ""),
                "n_invalid": row.get("n_invalid", ""),
                "n_review": row.get("n_review", ""),
                "recording_flagged_for_review": row.get("recording_flagged_for_review", ""),
                "status": row.get("status", ""),
                "failure_detail": row.get("failure_detail", ""),
            }
        )
    df = pd.DataFrame(lines, columns=fieldnames)
    atomic_write_bytes(manifest_path, df.to_csv(index=False, na_rep="").encode("utf-8"))
    return manifest_path


def _independent_valid_runs(valid_1d: np.ndarray) -> list[tuple[int, int]]:
    """Standalone helper (does not import exo_eog.signal)."""
    padded = np.concatenate(([False], np.asarray(valid_1d, dtype=bool), [False]))
    diff = np.diff(padded.astype(np.int8))
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1))]


def verify_recording_independent(
    rec_dir: str | Path,
    *,
    source_path: str | Path | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-4,
) -> list[dict[str, Any]]:
    """Independently verify one exported recording WITHOUT importing production transforms.

    Reconstructs bipolar differences, SOS double-pass filtering, polyphase resampling,
    baseline offsets, and first/middle/last valid epochs directly from raw source bytes.
    """
    rdir = Path(rec_dir).resolve()
    checks: list[dict[str, Any]] = []

    def _add(name: str, expected: str, measured: str, status: str, detail: str = "") -> None:
        checks.append(
            {
                "recording_id": rdir.name,
                "check": name,
                "expected": expected,
                "measured": measured,
                "status": status,
                "detail": detail,
            }
        )

    meta_p = rdir / "metadata.json"
    npz_p = rdir / "epochs.npz"
    csv_p = rdir / "trials.csv"
    iv_p = rdir / "intervals.csv"
    for p in (meta_p, npz_p, csv_p, iv_p):
        if not p.is_file():
            _add(f"file_exists:{p.name}", "present", "missing", "FAIL", str(p))
            return checks

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    trials = pd.read_csv(csv_p, dtype={"trial_uid": str, "original_trial_id": str})
    with np.load(npz_p, allow_pickle=False) as z:
        x_uv = z["X_uv"]
        bm = z["blink_mask"]
        valid = z["valid"]
        review = z["review"]
        baseline_uv = z["baseline_uv"]
        trial_uid = z["trial_uid"]
        onset_250 = z["onset_250"]

    # Check 1: Unscaled microvolt metadata & units
    if meta.get("output_units") == "uV" and meta.get("scaled") is False and meta.get("channel_order") == ["HEOG", "VEOG"]:
        _add("metadata_units_unscaled", "uV, scaled=False, [HEOG, VEOG]", f"{meta.get('output_units')}, scaled={meta.get('scaled')}, {meta.get('channel_order')}", "PASS")
    else:
        _add("metadata_units_unscaled", "uV, scaled=False, [HEOG, VEOG]", f"{meta.get('output_units')}, scaled={meta.get('scaled')}, {meta.get('channel_order')}", "FAIL")

    # Check 2: Checksum verification (if present)
    chk_ok = True
    bad_files = []
    for fname, exp_sha in (meta.get("artifact_checksums") or {}).items():
        fp = rdir / fname
        if fp.is_file():
            got = file_sha256(fp)
            if got != exp_sha:
                chk_ok = False
                bad_files.append(fname)
    _add("artifact_checksums", "exact SHA-256 match", "match" if chk_ok else f"mismatch:{bad_files}", "PASS" if chk_ok else "FAIL")

    # Check 3: Row identity, order, and flag consistency between NPZ and CSV
    n_npz = x_uv.shape[0]
    n_csv = len(trials)
    ids_match = (n_npz == n_csv) and np.array_equal(trial_uid.astype(str), trials["trial_uid"].astype(str).to_numpy())
    onsets_match = (n_npz == n_csv) and np.array_equal(onset_250, trials["onset_250"].to_numpy(dtype=np.int64))
    valid_match = (n_npz == n_csv) and np.array_equal(valid, trials["valid"].to_numpy(dtype=bool))
    unique_ok = len(set(trial_uid.tolist())) == n_npz
    if ids_match and onsets_match and valid_match and unique_ok:
        _add("npz_csv_alignment", "exact 1:1 IDs, onsets, valid flags", f"N={n_npz} exact match", "PASS")
    else:
        _add("npz_csv_alignment", "exact 1:1 IDs, onsets, valid flags", f"ids={ids_match},onsets={onsets_match},valid={valid_match},uniq={unique_ok},n={n_npz}/{n_csv}", "FAIL")

    # Check 4: Valid epochs must be finite; invalid placeholders checked for consistency
    valid_finite = bool(np.all(np.isfinite(x_uv[valid]))) if np.any(valid) else True
    _add("valid_rows_finite", "all valid rows finite", str(valid_finite), "PASS" if valid_finite else "FAIL")

    # Check 5: No usable trial cannot receive waveform PASS
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        _add("waveform_reconstruction", ">=1 usable trial reconstructed", "0 usable trials", "FAIL", "No usable trials available for waveform verification")
        return checks

    src_p = Path(source_path) if source_path is not None else Path(meta.get("source_path", ""))
    if not src_p.exists():
        _add("waveform_reconstruction", "independent reconstruction from source", f"source missing: {src_p}", "BLOCKED")
        return checks

    # Independent reconstruction using ONLY raw loader + direct SciPy/NumPy primitives
    rec = load_recording(src_p)
    ev = resolve_markers(rec)
    if len(ev) != n_npz or not np.array_equal(ev["trial_uid"].astype(str).to_numpy(), trial_uid.astype(str)):
        _add("source_row_reconciliation", f"source={len(ev)} matching IDs", f"export={n_npz}", "FAIL", "Row count or trial_uid mismatch vs source")
        return checks
    _add("source_row_reconciliation", f"exact match ({len(ev)} rows)", f"{n_npz} rows matched", "PASS")

    # Independent bipolar subtraction
    raw4 = rec.data_uv
    heog = raw4[:, 0] - raw4[:, 3]
    veog = raw4[:, 1] - raw4[:, 2]
    bp = np.column_stack([heog, veog])

    # Independent SOS double-pass filter per finite block
    fs_in = float(meta["native_hz"])
    fs_out = float(meta["target_hz"])
    flt = meta["filter"]
    sos = sp_signal.butter(int(flt["order"]), [float(flt["low_hz"]), float(flt["high_hz"])], btype="bandpass", fs=fs_in, output="sos")
    padlen = 3 * (2 * sos.shape[0] + 1)
    filt = np.full_like(bp, np.nan)
    fin_runs = _independent_valid_runs(np.all(np.isfinite(bp), axis=1))
    for s, e in fin_runs:
        if (e - s) > padlen:
            filt[s:e, :] = sp_signal.sosfiltfilt(sos, bp[s:e, :], axis=0, padtype=flt["padtype"])

    # Independent polyphase resampling per finite block aligned to global grid
    from fractions import Fraction
    frac = Fraction(fs_out / fs_in).limit_denominator(10000)
    up, down = int(frac.numerator), int(frac.denominator)
    kbeta = float(meta["resample"]["kaiser_beta"])
    if up == 1 and down == 1:
        rs_global = filt.copy()
    else:
        n_out = int(math.floor(bp.shape[0] * up / down))
        rs_global = np.full((n_out, 2), np.nan, dtype=np.float64)
        for s, e in _independent_valid_runs(np.all(np.isfinite(filt), axis=1)):
            as_ = int(math.ceil(s / down) * down)
            ae_ = int(math.floor(e / down) * down)
            if ae_ <= as_:
                continue
            seg = sp_signal.resample_poly(filt[as_:ae_, :], up=up, down=down, axis=0, window=("kaiser", kbeta))
            os_ = (as_ // down) * up
            oe_ = min(n_out, os_ + ((ae_ - as_) // down) * up)
            rs_global[os_:oe_, :] = seg[: oe_ - os_, :]

    # Reconstruct first, middle, and last valid trials
    pick = sorted({int(valid_idx[0]), int(valid_idx[len(valid_idx) // 2]), int(valid_idx[-1])})
    ep_len = x_uv.shape[2]
    max_abs_err = 0.0
    onset_ok = True
    all_close = True
    for ti in pick:
        t_exec = float(ev.loc[ti, "exec_start_s"])
        exp_onset = int(math.floor(t_exec * fs_out + 0.5))
        if int(onset_250[ti]) != exp_onset:
            onset_ok = False
        reconstructed = rs_global[exp_onset : exp_onset + ep_len, :].T - baseline_uv[ti, :, None]
        reconstructed_f32 = reconstructed.astype(np.float32)
        diff = np.abs(x_uv[ti] - reconstructed_f32)
        max_abs_err = max(max_abs_err, float(np.nanmax(diff)))
        if not np.allclose(x_uv[ti], reconstructed_f32, rtol=rtol, atol=atol, equal_nan=True):
            all_close = False

    _add(
        "independent_onset_check",
        f"exact floor(t*{int(fs_out)}+0.5) on trials {pick}",
        "exact match" if onset_ok else "mismatch",
        "PASS" if onset_ok else "FAIL",
    )
    _add(
        "waveform_reconstruction",
        f"rtol={rtol}, atol={atol} uV on trials {pick}",
        f"max_abs_err={max_abs_err:.3e} uV",
        "PASS" if all_close else "FAIL",
    )
    return checks


def verify_run_independent(run_dir: str | Path, out_csv: str | Path | None = None) -> pd.DataFrame:
    """Verify every recording listed in run_dir/manifest.csv and write reports/verification.csv."""
    rroot = Path(run_dir).resolve()
    manifest_p = rroot / "manifest.csv"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing manifest.csv in {rroot}")
    manifest = pd.read_csv(manifest_p)
    all_checks: list[dict[str, Any]] = []
    for _, row in manifest.iterrows():
        if str(row.get("status", "")) != "OK":
            all_checks.append(
                {
                    "recording_id": str(row.get("recording_id", "")),
                    "check": "recording_export_status",
                    "expected": "OK",
                    "measured": str(row.get("status", "")),
                    "status": "FAIL" if str(row.get("status", "")) == "FAILED" else "BLOCKED",
                    "detail": str(row.get("failure_detail", "")),
                }
            )
            continue
        rec_dir = rroot / str(row["output_rel_dir"])
        all_checks.extend(verify_recording_independent(rec_dir))

    df = pd.DataFrame(all_checks, columns=["recording_id", "check", "expected", "measured", "status", "detail"])
    if out_csv is not None:
        dest = Path(out_csv)
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(dest, df.to_csv(index=False).encode("utf-8"))
    return df


def verify_outputs(rec_dir: str | Path) -> list[dict[str, Any]]:
    """Public alias conforming to the interface contract in Section F."""
    return verify_recording_independent(rec_dir)
