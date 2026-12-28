"""Tests for P0.2 (discovery), P1.1 (calibration & mapping), P1.2 (events & EEG alignment), P1.3 (synthetic)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exo_eog.io_eog import (
    SourceError,
    audit_eeg_alignment,
    discover,
    inspect_source,
    load_recording,
    resolve_markers,
)
from exo_eog.synthetic import generate_clean_synthetic_eog, write_synthetic_suite


def test_discovery_classifies_valid_eeg_only_duplicate_imagery_and_epoch_only(tmp_path: Path):
    src = tmp_path / "data"
    write_synthetic_suite(src)

    # Also test HDF5 signature detection for MATLAB v7.3
    mat73 = src / "sub01_ses1_reaching_v73.mat"
    mat73.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)

    records = discover(src, condition_filter="realMove")
    by_name = {Path(r.path).name: r for r in records}

    assert by_name["sub01_ses1_reaching_realMove_2500hz.npz"].status == "ELIGIBLE"
    assert by_name["eeg_250hz.npy"].status == "EEG_ONLY_NO_EOG"
    assert by_name["sub01_ses1_reaching_motorImagery.npz"].status == "EXCLUDED_CONDITION"
    assert by_name["sub01_ses1_reaching_realMove_250hz_COPY.npz"].status == "DUPLICATE"
    assert by_name["sub01_ses1_reaching_realMove_epoch_only.npz"].status == "EPOCH_ONLY"
    assert by_name["sub01_ses1_reaching_v73.mat"].format == "mat_v73_hdf5"
    assert by_name["sub01_ses1_reaching_v73.mat"].status in {"AMBIGUOUS", "UNREADABLE"}


def test_unit_calibration_permuted_and_transposed(tmp_path: Path):
    # Ground-truth values in uV: EOG1=100, EOG2=200, EOG3=300, EOG4=400
    # Store in Volts with permuted columns [EOG4, EOG2, EOG1, EOG3] and transposed (channels, samples)
    n = 20
    true_uv = np.tile(np.array([100.0, 200.0, 300.0, 400.0]), (n, 1))
    permuted_v = true_uv[:, [3, 1, 0, 2]] * 1e-6  # 0.0001 V == 100 uV
    transposed_v = permuted_v.T  # shape (4, 20)

    npz = tmp_path / "perm_volts.npz"
    np.savez(npz, data=transposed_v)
    meta = {
        "recording_id": "perm_volts",
        "subject": "sub01",
        "session": "ses1",
        "task": "reaching",
        "condition": "realMove",
        "native_hz": 250.0,
        "units": "V",
        "channels": ["CH_D", "CH_B", "CH_A", "CH_C"],
        "electrode_map": {"EOG1": "CH_A", "EOG2": "CH_B", "EOG3": "CH_C", "EOG4": "CH_D"},
        "orientation": "channels_by_samples",
        "context": "continuous",
    }
    (tmp_path / "perm_volts.json").write_text(json.dumps(meta), encoding="utf-8")

    rec = load_recording(npz)
    assert rec.data_uv.shape == (n, 4)
    assert rec.data_uv.dtype == np.float64
    np.testing.assert_allclose(rec.data_uv, true_uv, rtol=0, atol=1e-9)
    assert rec.data_uv[0, 0] == pytest.approx(100.0)  # 0.0001 V -> 100 uV


def test_unknown_units_and_duplicate_mapping_blocked(tmp_path: Path):
    npz = tmp_path / "bad_units.npz"
    np.savez(npz, data=np.zeros((10, 4)))
    meta = {
        "recording_id": "bad_units",
        "native_hz": 250.0,
        "units": "furlongs",
        "channels": ["EOG1", "EOG2", "EOG3", "EOG4"],
        "orientation": "samples_by_channels",
        "context": "continuous",
    }
    (tmp_path / "bad_units.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SourceError, match="Unknown or missing physical units"):
        load_recording(npz)

    meta["units"] = "uV"
    meta["electrode_map"] = {"EOG1": "EOG1", "EOG2": "EOG1", "EOG3": "EOG3", "EOG4": "EOG4"}
    (tmp_path / "bad_units.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SourceError, match="Duplicate column mapping"):
        load_recording(npz)


def test_brainvision_group_load_and_1based_markers(tmp_path: Path):
    n_samples = 500
    arr = np.column_stack([
        np.arange(n_samples) * 1.0,
        np.arange(n_samples) * 2.0,
        np.arange(n_samples) * 3.0,
        np.arange(n_samples) * 4.0,
    ]).astype("<f4")
    (tmp_path / "rec1.eeg").write_bytes(arr.tobytes())
    (tmp_path / "rec1.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n\n"
        "[Common Infos]\n"
        "DataFile=rec1.eeg\n"
        "MarkerFile=rec1.vmrk\n"
        "DataOrientation=MULTIPLEXED\n"
        "NumberOfChannels=4\n"
        "SamplingInterval=400\n\n"  # 2500 Hz
        "[Binary Infos]\n"
        "BinaryFormat=IEEE_FLOAT_32\n\n"
        "[Channel Infos]\n"
        "Ch1=EOG1,,0.1,µV\n"
        "Ch2=EOG2,,0.1,µV\n"
        "Ch3=EOG3,,0.1,µV\n"
        "Ch4=EOG4,,0.1,µV\n",
        encoding="utf-8",
    )
    (tmp_path / "rec1.vmrk").write_text(
        "Brain Vision Data Exchange Marker File Version 1.0\n\n"
        "[Marker Infos]\n"
        "Mk1=Stimulus,S101,1,1,0\n"
        "Mk2=Stimulus,S102,251,1,0\n",
        encoding="utf-8",
    )
    rec = load_recording(tmp_path / "rec1.vhdr")
    assert rec.native_hz == pytest.approx(2500.0)
    assert rec.data_uv.shape == (n_samples, 4)
    np.testing.assert_allclose(rec.data_uv[10], np.array([1.0, 2.0, 3.0, 4.0]), atol=1e-6)
    ev = resolve_markers(rec)
    assert ev["exec_start_s"].tolist() == pytest.approx([0.0, 0.1])  # 1-based converted once


def test_marker_unit_equivalence_and_task_qualified_labels(tmp_path: Path):
    base = generate_clean_synthetic_eog(fs=2500.0, duration_s=185.0, seed=7, task="reaching")
    # Build 3 markers representing the exact same time (2.0 s, 10.0 s, 20.0 s) using 3 conventions
    rec_base = tmp_path / "mk_equiv.npz"
    np.savez(rec_base, data=base["data_uv"])
    meta = dict(base["metadata"])
    meta["markers"] = [
        {"row_index": 0, "original_trial_id": "T0", "class_name": "Left", "class_index": 0, "exec_start": 5001, "time_unit": "sample", "index_base": 1, "marker_role": "execution_onset"},
        {"row_index": 1, "original_trial_id": "T1", "class_name": "Left", "class_index": 0, "exec_start": 10000.0, "time_unit": "ms", "index_base": 0, "marker_role": "execution_onset"},
        {"row_index": 2, "original_trial_id": "T2", "class_name": "Left", "class_index": 0, "exec_start": 50000, "time_unit": "sample", "index_base": 0, "marker_role": "execution_onset"},
    ]
    (tmp_path / "mk_equiv.json").write_text(json.dumps(meta), encoding="utf-8")
    ev = resolve_markers(load_recording(rec_base))
    assert ev["exec_start_s"].tolist() == pytest.approx([2.0, 10.0, 20.0])
    assert all(lbl == "reaching::Left" for lbl in ev["task_qualified_label"])

    # Verify EEG alignment audit passes within 1 sample at 250 Hz (4 ms) and fails on shift
    eeg_ok = pd.DataFrame({
        "trial_uid": ev["trial_uid"],
        "onset_250": [500, 2500, 5000],
        "task_qualified_label": ev["task_qualified_label"],
    })
    assert audit_eeg_alignment(ev, eeg_ok)["status"] == "PASS"

    eeg_shifted = eeg_ok.copy()
    eeg_shifted.loc[1, "onset_250"] = 2503  # 12 ms shift -> FAIL
    assert audit_eeg_alignment(ev, eeg_shifted)["status"] == "FAIL"


def test_duplicate_trial_ids_rejected(tmp_path: Path):
    base = generate_clean_synthetic_eog(fs=250.0, duration_s=185.0, seed=11, task="twist")
    npz = tmp_path / "dup.npz"
    np.savez(npz, data=base["data_uv"])
    meta = dict(base["metadata"])
    meta["markers"][1]["original_trial_id"] = meta["markers"][0]["original_trial_id"]
    (tmp_path / "dup.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SourceError, match="Duplicate canonical trial_uid"):
        resolve_markers(load_recording(npz))


def test_synthetic_fixture_repeatability_and_distinct_left_labels():
    f1 = generate_clean_synthetic_eog(fs=2500.0, duration_s=185.0, seed=42, task="reaching")
    f2 = generate_clean_synthetic_eog(fs=2500.0, duration_s=185.0, seed=42, task="reaching")
    np.testing.assert_array_equal(f1["data_uv"], f2["data_uv"])
    assert f1["data_uv"].shape == (int(185.0 * 2500.0), 4)

    tw = generate_clean_synthetic_eog(fs=250.0, duration_s=185.0, seed=42, task="twist")
    r_classes = {m["class_name"] for m in f1["metadata"]["markers"]}
    t_classes = {m["class_name"] for m in tw["metadata"]["markers"]}
    assert "Left" in r_classes and "Left" in t_classes
    assert f1["metadata"]["task"] != tw["metadata"]["task"]
