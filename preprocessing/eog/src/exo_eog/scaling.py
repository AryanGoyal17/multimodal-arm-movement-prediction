"""Optional training-only robust scaling (P6.3).

DISABLED by default. Never modifies or overwrites the primary unscaled uV export.
Strictly rejects Session 3 training IDs, missing/duplicate/overlapping IDs, nonfinite
samples, empty training sets, and zero IQR.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exo_eog.export import atomic_write_bytes, atomic_write_json
from exo_eog.io_eog import file_sha256


class ScalingError(ValueError):
    """Raised when optional robust scaling violates anti-leakage or numerical contracts."""


def fit_robust(
    X_uv: np.ndarray,
    trial_uids: np.ndarray,
    valid_mask: np.ndarray,
    train_uids: list[str],
    *,
    sessions: list[str] | None = None,
    held_out_uids: list[str] | None = None,
) -> dict[str, Any]:
    """Fit per-channel median and IQR over valid training trial-time samples ONLY."""
    arr = np.asarray(X_uv, dtype=np.float64)
    uids = [str(u) for u in trial_uids]
    uid_to_idx = {u: i for i, u in enumerate(uids)}
    if len(uid_to_idx) != len(uids):
        raise ScalingError("Duplicate trial_uid entries in dataset")

    if not train_uids:
        raise ScalingError("Training ID list is empty")
    if len(set(train_uids)) != len(train_uids):
        raise ScalingError("Duplicate IDs in training manifest")

    missing = [u for u in train_uids if u not in uid_to_idx]
    if missing:
        raise ScalingError(f"Training ID(s) missing from export: {missing[:5]}")

    if held_out_uids is not None:
        overlap = sorted(set(train_uids) & set(held_out_uids))
        if overlap:
            raise ScalingError(f"Leakage detected: overlap between training and held-out IDs: {overlap[:5]}")

    train_indices = [uid_to_idx[u] for u in train_uids]

    # Reject any Session 3 training ID (anti-leakage rule)
    for ti, u in zip(train_indices, train_uids):
        sess = sessions[ti] if sessions is not None else ""
        if "ses3" in str(u).lower() or str(sess).lower() in {"ses3", "session3", "3", "s3"}:
            raise ScalingError(f"Session 3 trial '{u}' is strictly forbidden in training fit!")

    # Restrict strictly to valid training trials
    valid_train_idx = [ti for ti in train_indices if bool(valid_mask[ti])]
    if not valid_train_idx:
        raise ScalingError("No valid training trials remain after applying valid mask")

    sub = arr[valid_train_idx, :, :]  # (n_train_valid, 2, T)
    if not np.all(np.isfinite(sub)):
        raise ScalingError("Nonfinite values detected inside valid training epochs")

    medians = []
    iqrs = []
    for c in range(sub.shape[1]):
        flat = sub[:, c, :].ravel()
        med = float(np.median(flat))
        q75 = float(np.percentile(flat, 75))
        q25 = float(np.percentile(flat, 25))
        iqr = q75 - q25
        if iqr <= 0.0:
            raise ScalingError(f"Zero or negative IQR ({iqr}) on channel index {c}; cannot robustly scale")
        medians.append(med)
        iqrs.append(iqr)

    return {
        "method": "robust_median_iqr",
        "scope": "valid_training_trials_only_per_channel",
        "channel_order": ["HEOG", "VEOG"],
        "n_train_requested": len(train_uids),
        "n_train_valid_used": len(valid_train_idx),
        "n_samples_per_channel": int(sub.shape[0] * sub.shape[2]),
        "median_uv": medians,
        "iqr_uv": iqrs,
        "train_uid_used": [uids[i] for i in valid_train_idx],
    }


def transform(X_uv: np.ndarray, valid_mask: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Apply frozen (X_uv - median) / IQR while preserving invalid NaN placeholders."""
    arr = np.asarray(X_uv, dtype=np.float64)
    med = np.asarray(params["median_uv"], dtype=np.float64)[None, :, None]
    iqr = np.asarray(params["iqr_uv"], dtype=np.float64)[None, :, None]
    out = np.full_like(arr, np.nan, dtype=np.float32)
    vm = np.asarray(valid_mask, dtype=bool)
    out[vm] = ((arr[vm] - med) / iqr).astype(np.float32)
    return out


def run_scaling_for_recording(
    rec_dir: str | Path,
    training_manifest_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Produce a SEPARATE robust-scaled copy without modifying the primary unscaled export."""
    rdir = Path(rec_dir).resolve()
    tman = Path(training_manifest_path).resolve()
    odir = Path(out_dir).resolve()
    if odir == rdir:
        raise ScalingError("Scaled output directory must be separate from primary unscaled recording directory")

    npz_p = rdir / "epochs.npz"
    csv_p = rdir / "trials.csv"
    primary_sha_before = file_sha256(npz_p)

    trials = pd.read_csv(csv_p, dtype={"trial_uid": str})
    with np.load(npz_p, allow_pickle=False) as z:
        x_uv = z["X_uv"]
        valid = z["valid"]
        uids = z["trial_uid"]
        bm = z["blink_mask"]
        review = z["review"]
        onset = z["onset_250"]

    tdf = pd.read_csv(tman, dtype={"trial_uid": str})
    if "trial_uid" not in tdf.columns:
        raise ScalingError("Training manifest CSV must contain 'trial_uid'")
    train_uids = tdf["trial_uid"].astype(str).tolist()
    sessions = trials["session"].astype(str).tolist() if "session" in trials.columns else None

    params = fit_robust(x_uv, uids, valid, train_uids, sessions=sessions)
    params["training_manifest_sha256"] = file_sha256(tman)
    params["primary_epochs_sha256"] = primary_sha_before
    x_scaled = transform(x_uv, valid, params)

    odir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(odir / "scaler.json", params)
    np.savez_compressed(
        odir / "epochs_scaled.npz",
        X_scaled=x_scaled,
        trial_uid=uids,
        valid=valid,
        review=review,
        blink_mask=bm,
        onset_250=onset,
    )

    # Confirm primary export checksum remained untouched
    assert file_sha256(npz_p) == primary_sha_before
    return {"scaler_json": str(odir / "scaler.json"), "epochs_scaled_npz": str(odir / "epochs_scaled.npz"), "primary_unchanged": True}
