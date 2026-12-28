"""Deterministic synthetic EOG recording generator (clean + fault fixtures) for P1.3 verification.

NEVER used to claim real study quality. Kept strictly outside real-data directories.
Channel construction:
  EOG1 = C + H/2
  EOG2 = C + V/2
  EOG3 = C - V/2
  EOG4 = C - H/2
So HEOG = EOG1 - EOG4 = H, VEOG = EOG2 - EOG3 = V, cancelling common-mode C identically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

# Jeong et al. (2020) classes per task (keeps Left/Right distinct between reaching and twist)
TASK_CLASSES: dict[str, list[str]] = {
    "reaching": ["Forward", "Backward", "Left", "Right", "Up", "Down"],
    "multigrasp": ["Cylindrical", "Spherical", "Lumbrical"],
    "twist": ["Left", "Right"],
}


def _gaussian_pulse(t: np.ndarray, center: float, fwhm_s: float, amplitude_uv: float) -> np.ndarray:
    """Create a Gaussian blink pulse with exact half-maximum full width fwhm_s."""
    sigma = fwhm_s / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return amplitude_uv * np.exp(-0.5 * ((t - center) / sigma) ** 2)


def generate_clean_synthetic_eog(
    *,
    fs: float = 2500.0,
    duration_s: float = 200.0,
    seed: int = 20261224,
    task: str = "reaching",
    subject: str = "sub01",
    session: str = "ses1",
    condition: str = "realMove",
    recording_id: str | None = None,
) -> dict[str, Any]:
    """Generate a deterministic >=180 s synthetic 4-channel EOG recording with independent ground truth.

    Timeline structure:
      - [0, 10): initial resting period
      - Trials of 11 s each: [rest 4 s) [instruction 3 s) [execution 4 s)
      - An explicit acquisition pause gap after trial 6: [76, 80) filled with NaN
      - Trials continue cleanly from t=80 s onward
    """
    if duration_s < 180.0:
        raise ValueError("Synthetic fixture duration_s must be at least 180.0 seconds")
    if task not in TASK_CLASSES:
        raise ValueError(f"Unknown task {task!r}; expected one of {list(TASK_CLASSES)}")

    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs))
    t = np.arange(n_samples, dtype=np.float64) / float(fs)

    # Known low-amplitude physiological-like noise + slow baseline drift + 10 Hz alpha/mu check tone
    h_noise = rng.normal(0.0, 2.0, size=n_samples)
    v_noise = rng.normal(0.0, 2.0, size=n_samples)
    # Slow drift (will be attenuated by 0.1 Hz highpass)
    h_drift = 15.0 * np.sin(2.0 * np.pi * 0.02 * t)
    v_drift = 12.0 * np.cos(2.0 * np.pi * 0.015 * t)
    # Small 10 Hz component inside passband
    h_10hz = 3.0 * np.sin(2.0 * np.pi * 10.0 * t)
    v_10hz = 2.0 * np.sin(2.0 * np.pi * 10.0 * t)

    # Common-mode interference (must cancel completely in EOG1-EOG4 and EOG2-EOG3)
    common_mode = (
        80.0 * np.sin(2.0 * np.pi * 0.05 * t)
        + 40.0 * np.sin(2.0 * np.pi * 50.0 * t)
        + rng.normal(0.0, 5.0, size=n_samples)
    )

    H = h_noise + h_drift + h_10hz
    V = v_noise + v_drift + v_10hz

    # Build chronological trials with a pause gap between trial 5 and trial 6
    classes = TASK_CLASSES[task]
    markers: list[dict[str, Any]] = []
    trial_starts: list[float] = []
    pause_interval_s = (76.0, 80.0)
    cursor = 10.0
    trial_idx = 0
    while cursor + 11.0 <= duration_s - 4.0:
        if cursor < pause_interval_s[1] and cursor + 11.0 > pause_interval_s[0]:
            cursor = pause_interval_s[1] + 2.0
            after_pause = True
        else:
            after_pause = (trial_idx == 6)
        if cursor + 11.0 > duration_s - 4.0:
            break
        rest_s = cursor
        cue_s = cursor + 4.0
        exec_s = cursor + 7.0
        exec_e = cursor + 11.0
        cls_idx = trial_idx % len(classes)
        cls_name = classes[cls_idx]

        # Inject gentle horizontal eye-movement deflection during execution
        sign = 1.0 if (cls_idx % 2 == 0) else -1.0
        exec_mask = (t >= exec_s + 0.3) & (t < exec_e - 0.5)
        H[exec_mask] += sign * 35.0 * np.sin(np.pi * (t[exec_mask] - (exec_s + 0.3)) / 3.2)

        markers.append(
            {
                "row_index": trial_idx,
                "original_trial_id": f"T{trial_idx:03d}",
                "marker_code": f"S{100 + cls_idx}",
                "class_name": cls_name,
                "class_index": cls_idx,
                "rest_start": round(rest_s, 6),
                "cue_start": round(cue_s, 6),
                "exec_start": round(exec_s, 6),
                "exec_end": round(exec_e, 6),
                "time_unit": "s",
                "index_base": 0,
                "marker_role": "execution_onset",
                "after_pause": after_pause,
            }
        )
        trial_starts.append(exec_s)
        trial_idx += 1
        cursor += 11.0

    # Inject known positive and negative Gaussian blink pulses (FWHM = 0.15 s) well separated
    blink_truth: list[dict[str, Any]] = []
    blink_specs = [
        (25.0, +160.0, 0.15),   # during trial 1 instruction
        (41.5, -140.0, 0.15),   # negative blink during trial 2 execution
        (58.0, +180.0, 0.15),   # during trial 4 execution
        (91.0, +175.0, 0.15),   # after pause
        (115.0, -155.0, 0.15),
        (140.5, +165.0, 0.15),
        (165.0, -150.0, 0.15),
    ]
    for center, amp, fwhm in blink_specs:
        if 1.0 < center < duration_s - 1.0:
            V += _gaussian_pulse(t, center, fwhm, amp)
            blink_truth.append({"center_s": center, "amplitude_uv": amp, "fwhm_s": fwhm, "sign": int(np.sign(amp))})

    # Construct 4 electrodes strictly as C+H/2, C+V/2, C-V/2, C-H/2
    data_uv = np.column_stack(
        [
            common_mode + 0.5 * H,
            common_mode + 0.5 * V,
            common_mode - 0.5 * V,
            common_mode - 0.5 * H,
        ]
    ).astype(np.float64)

    # Inject explicit pause gap as NaN (acquisition break)
    p0 = int(round(pause_interval_s[0] * fs))
    p1 = int(round(pause_interval_s[1] * fs))
    data_uv[p0:p1, :] = np.nan

    rec_id = recording_id or f"{subject}_{session}_{task}_{condition}_{int(fs)}hz"
    metadata = {
        "recording_id": rec_id,
        "subject": subject,
        "session": session,
        "task": task,
        "condition": condition,
        "native_hz": float(fs),
        "units": "uV",
        "channels": ["EOG1", "EOG2", "EOG3", "EOG4"],
        "orientation": "samples_by_channels",
        "context": "continuous",
        "time_origin_s": 0.0,
        "reference": "synthetic_common_mode",
        "markers": markers,
        "synthetic_fixture": True,
        "pause_intervals_s": [list(pause_interval_s)],
    }

    return {
        "data_uv": data_uv,
        "time_s": t,
        "true_H": H,
        "true_V": V,
        "common_mode": common_mode,
        "blink_truth": blink_truth,
        "pause_interval_samples": (p0, p1),
        "metadata": metadata,
    }


def write_synthetic_suite(out_dir: str | Path) -> dict[str, Path]:
    """Write reproducible clean (2500 Hz & 250 Hz, all 3 tasks) and fault fixtures outside real-data trees."""
    root = Path(out_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    def _save(name: str, fixture: dict[str, Any], *, data_override: np.ndarray | None = None, meta_override: dict[str, Any] | None = None) -> Path:
        arr = fixture["data_uv"] if data_override is None else data_override
        meta = fixture["metadata"] if meta_override is None else meta_override
        npz_path = root / f"{name}.npz"
        json_path = root / f"{name}.json"
        np.savez_compressed(npz_path, data=arr)
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Save independent ground truth separately
        gt_path = root / f"{name}_ground_truth.npz"
        np.savez_compressed(
            gt_path,
            true_H=fixture["true_H"],
            true_V=fixture["true_V"],
            blink_centers_s=np.array([b["center_s"] for b in fixture["blink_truth"]], dtype=np.float64),
            blink_signs=np.array([b["sign"] for b in fixture["blink_truth"]], dtype=np.int64),
            pause_samples=np.array(fixture["pause_interval_samples"], dtype=np.int64),
        )
        paths[name] = npz_path
        return npz_path

    # Clean 2500 Hz & 250 Hz for reaching, plus 2500 Hz multigrasp & twist (Left appears in reaching & twist)
    clean_2500 = generate_clean_synthetic_eog(fs=2500.0, duration_s=185.0, seed=101, task="reaching")
    _save("sub01_ses1_reaching_realMove_2500hz", clean_2500)

    clean_250 = generate_clean_synthetic_eog(fs=250.0, duration_s=185.0, seed=101, task="reaching")
    _save("sub01_ses1_reaching_realMove_250hz", clean_250)

    mg_2500 = generate_clean_synthetic_eog(fs=2500.0, duration_s=185.0, seed=102, task="multigrasp")
    _save("sub01_ses1_multigrasp_realMove_2500hz", mg_2500)

    tw_2500 = generate_clean_synthetic_eog(fs=2500.0, duration_s=185.0, seed=103, task="twist")
    _save("sub01_ses1_twist_realMove_2500hz", tw_2500)

    # Fault fixtures (isolated subfolder so clean discovery tests stay unambiguous)
    faults_dir = root / "faults"
    faults_dir.mkdir(exist_ok=True)

    # 1. NaN gap inside trial execution + flatline + clipping
    f_gap = generate_clean_synthetic_eog(fs=250.0, duration_s=180.0, seed=201, task="reaching", recording_id="fault_nan_clip_flat")
    arr_g = f_gap["data_uv"].copy()
    arr_g[int(17.5 * 250):int(18.0 * 250), 0] = np.nan  # NaN inside trial 0 execution
    arr_g[int(29.0 * 250):int(30.5 * 250), 1] = 25.0    # 1.5 s exact flatline in EOG2
    arr_g[int(40.0 * 250):int(40.2 * 250), 2] = 5000.0  # Extreme outlier / clip candidate
    meta_g = json.loads(json.dumps(f_gap["metadata"]))
    meta_g["markers"][0]["exec_start"] = 17.0
    meta_g["markers"][0]["rest_start"] = 10.0
    meta_g["markers"][0]["cue_start"] = 14.0
    np.savez_compressed(faults_dir / "fault_nan_clip_flat.npz", data=arr_g)
    (faults_dir / "fault_nan_clip_flat.json").write_text(json.dumps(meta_g, indent=2), encoding="utf-8")
    paths["fault_nan_clip_flat"] = faults_dir / "fault_nan_clip_flat.npz"

    # 2. Missing baseline (rest_start removed on trial 0)
    meta_mb = json.loads(json.dumps(clean_250["metadata"]))
    meta_mb["recording_id"] = "fault_missing_baseline"
    meta_mb["markers"][0]["rest_start"] = None
    meta_mb["markers"][0]["cue_start"] = None
    np.savez_compressed(faults_dir / "fault_missing_baseline.npz", data=clean_250["data_uv"])
    (faults_dir / "fault_missing_baseline.json").write_text(json.dumps(meta_mb, indent=2), encoding="utf-8")
    paths["fault_missing_baseline"] = faults_dir / "fault_missing_baseline.npz"

    # 3. Duplicate trial IDs
    meta_dup = json.loads(json.dumps(clean_250["metadata"]))
    meta_dup["recording_id"] = "fault_duplicate_ids"
    meta_dup["markers"][1]["original_trial_id"] = meta_dup["markers"][0]["original_trial_id"]
    np.savez_compressed(faults_dir / "fault_duplicate_ids.npz", data=clean_250["data_uv"])
    (faults_dir / "fault_duplicate_ids.json").write_text(json.dumps(meta_dup, indent=2), encoding="utf-8")
    paths["fault_duplicate_ids"] = faults_dir / "fault_duplicate_ids.npz"

    # 4. Truncated final trial
    meta_tr = json.loads(json.dumps(clean_250["metadata"]))
    meta_tr["recording_id"] = "fault_truncated_final"
    meta_tr["markers"].append(
        {
            "row_index": len(meta_tr["markers"]),
            "original_trial_id": "T_TRUNC",
            "marker_code": "S100",
            "class_name": "Forward",
            "class_index": 0,
            "rest_start": 177.0,
            "cue_start": 180.0,
            "exec_start": 183.0,  # Only 2.0 s remains before 185.0 s end!
            "exec_end": 187.0,
            "time_unit": "s",
            "index_base": 0,
            "marker_role": "execution_onset",
            "after_pause": False,
        }
    )
    np.savez_compressed(faults_dir / "fault_truncated_final.npz", data=clean_250["data_uv"])
    (faults_dir / "fault_truncated_final.json").write_text(json.dumps(meta_tr, indent=2), encoding="utf-8")
    paths["fault_truncated_final"] = faults_dir / "fault_truncated_final.npz"

    # 5. EEG-only 60-column mock cache (must fail discovery eligibility!)
    eeg_only = np.zeros((1000, 60), dtype=np.float32)
    np.save(faults_dir / "eeg_250hz.npy", eeg_only)
    paths["eeg_only"] = faults_dir / "eeg_250hz.npy"

    # 6. Motor imagery file (must be excluded!)
    meta_mi = json.loads(json.dumps(clean_250["metadata"]))
    meta_mi["recording_id"] = "sub01_ses1_reaching_motorImagery"
    meta_mi["condition"] = "motorImagery"
    np.savez_compressed(faults_dir / "sub01_ses1_reaching_motorImagery.npz", data=clean_250["data_uv"])
    (faults_dir / "sub01_ses1_reaching_motorImagery.json").write_text(json.dumps(meta_mi, indent=2), encoding="utf-8")
    paths["motor_imagery"] = faults_dir / "sub01_ses1_reaching_motorImagery.npz"

    # 7. Exact copy duplicate (must be flagged DUPLICATE!)
    dup_path = faults_dir / "sub01_ses1_reaching_realMove_250hz_COPY.npz"
    dup_path.write_bytes((root / "sub01_ses1_reaching_realMove_250hz.npz").read_bytes())
    (faults_dir / "sub01_ses1_reaching_realMove_250hz_COPY.json").write_bytes((root / "sub01_ses1_reaching_realMove_250hz.json").read_bytes())
    paths["duplicate_copy"] = dup_path

    # 8. Epoch-only file (must be flagged EPOCH_ONLY!)
    np.savez_compressed(faults_dir / "sub01_ses1_reaching_realMove_epoch_only.npz", data=np.zeros((10, 4, 1000), dtype=np.float32))
    (faults_dir / "sub01_ses1_reaching_realMove_epoch_only.json").write_text(
        json.dumps({"recording_id": "epoch_only", "subject": "sub01", "session": "ses1", "task": "reaching", "condition": "realMove", "native_hz": 250.0, "units": "uV", "channels": ["EOG1", "EOG2", "EOG3", "EOG4"], "context": "epoch_only"}, indent=2),
        encoding="utf-8",
    )
    paths["epoch_only"] = faults_dir / "sub01_ses1_reaching_realMove_epoch_only.npz"

    return paths
