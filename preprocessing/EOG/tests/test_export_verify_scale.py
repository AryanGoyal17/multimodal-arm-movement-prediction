"""Tests for P6.1 (atomic export & reload), P6.2 (standalone verifier catches 4 corruptions),
and P6.3 (optional robust scaling anti-leakage & immutability).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exo_eog.config import load_config
from exo_eog.export import verify_recording_independent
from exo_eog.io_eog import file_sha256
from exo_eog.pipeline import process_single_recording
from exo_eog.scaling import ScalingError, fit_robust, run_scaling_for_recording, transform
from exo_eog.synthetic import write_synthetic_suite

DEFAULT_CFG = Path(__file__).resolve().parents[1] / "configs" / "eog.yaml"


def _make_clean_export(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "src"
    write_synthetic_suite(src)
    rec_path = src / "sub01_ses1_reaching_realMove_2500hz.npz"
    out_run = tmp_path / "run1"
    cfg = load_config(DEFAULT_CFG)
    res = process_single_recording(rec_path, cfg, out_run)
    return Path(res["output_dir"]), rec_path


def test_p61_export_atomic_reload_and_determinism(tmp_path: Path):
    rec_dir, rec_path = _make_clean_export(tmp_path)
    with np.load(rec_dir / "epochs.npz", allow_pickle=False) as z:
        assert set(z.files) == {"X_uv", "blink_mask", "valid", "review", "baseline_uv", "trial_uid", "onset_250"}
        assert z["X_uv"].dtype == np.float32
        assert z["X_uv"].ndim == 3 and z["X_uv"].shape[1:] == (2, 1000)
        assert z["blink_mask"].dtype == np.bool_
        assert z["valid"].dtype == np.bool_
        assert z["review"].dtype == np.bool_
        assert z["baseline_uv"].dtype == np.float64
        assert z["onset_250"].dtype == np.int64
        assert z["trial_uid"].dtype.kind == "U"
        x1 = z["X_uv"].copy()
        uids1 = z["trial_uid"].copy()

    # Repeated run produces identical arrays and stable trial order
    cfg = load_config(DEFAULT_CFG)
    out_run2 = tmp_path / "run2"
    res2 = process_single_recording(rec_path, cfg, out_run2)
    with np.load(Path(res2["output_dir"]) / "epochs.npz", allow_pickle=False) as z2:
        np.testing.assert_array_equal(x1, z2["X_uv"])
        np.testing.assert_array_equal(uids1, z2["trial_uid"])


def test_p62_independent_verifier_passes_clean_and_catches_four_corruptions(tmp_path: Path):
    rec_dir, rec_path = _make_clean_export(tmp_path)

    # Clean verification must PASS every check
    checks = verify_recording_independent(rec_dir, source_path=rec_path)
    assert all(c["status"] == "PASS" for c in checks), f"Unexpected failures: {[c for c in checks if c['status'] != 'PASS']}"

    def _copy_export(name: str) -> Path:
        dst = tmp_path / f"corrupt_{name}"
        shutil.copytree(rec_dir, dst)
        return dst

    def _resign_npz(d: Path) -> None:
        meta_p = d / "metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["artifact_checksums"]["epochs.npz"] = file_sha256(d / "epochs.npz")
        meta["artifact_checksums"]["trials.csv"] = file_sha256(d / "trials.csv")
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 1. Swapped bipolar pair (HEOG <-> VEOG)
    d1 = _copy_export("swapped_pair")
    with np.load(d1 / "epochs.npz", allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    data["X_uv"] = data["X_uv"][:, [1, 0], :]
    np.savez_compressed(d1 / "epochs.npz", **data)
    _resign_npz(d1)
    c1 = verify_recording_independent(d1, source_path=rec_path)
    assert any(c["status"] == "FAIL" for c in c1), "Verifier failed to catch swapped pair!"

    # 2. Missing row
    d2 = _copy_export("missing_row")
    with np.load(d2 / "epochs.npz", allow_pickle=False) as z:
        data = {k: z[k][:-1].copy() for k in z.files}
    np.savez_compressed(d2 / "epochs.npz", **data)
    pd.read_csv(d2 / "trials.csv").iloc[:-1].to_csv(d2 / "trials.csv", index=False)
    _resign_npz(d2)
    c2 = verify_recording_independent(d2, source_path=rec_path)
    assert any(c["status"] == "FAIL" for c in c2), "Verifier failed to catch missing row!"

    # 3. One-sample shift
    d3 = _copy_export("one_sample_shift")
    with np.load(d3 / "epochs.npz", allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    data["onset_250"] = data["onset_250"] + 1
    np.savez_compressed(d3 / "epochs.npz", **data)
    tdf = pd.read_csv(d3 / "trials.csv")
    tdf["onset_250"] = tdf["onset_250"] + 1
    tdf.to_csv(d3 / "trials.csv", index=False)
    _resign_npz(d3)
    c3 = verify_recording_independent(d3, source_path=rec_path)
    assert any(c["status"] == "FAIL" for c in c3), "Verifier failed to catch one-sample shift!"

    # 4. Changed units (e.g. V instead of uV)
    d4 = _copy_export("changed_units")
    meta4 = json.loads((d4 / "metadata.json").read_text(encoding="utf-8"))
    meta4["output_units"] = "V"
    (d4 / "metadata.json").write_text(json.dumps(meta4, indent=2), encoding="utf-8")
    c4 = verify_recording_independent(d4, source_path=rec_path)
    assert any(c["status"] == "FAIL" for c in c4), "Verifier failed to catch changed units!"


def test_p63_optional_scaling_no_leakage_and_session3_rejected(tmp_path: Path):
    rng = np.random.default_rng(7)
    x = rng.normal(loc=[5.0, -3.0][0], scale=10.0, size=(6, 2, 1000)).astype(np.float64)
    x[:, 1, :] = rng.normal(loc=-3.0, scale=20.0, size=(6, 1000))
    uids = np.array([f"sub01|ses1|reaching|realMove|r|T{i}" for i in range(6)])
    valid = np.array([True, True, True, True, True, False])
    x[5] = np.nan

    train_ids = uids[:3].tolist()
    held_ids = uids[3:5].tolist()

    p1 = fit_robust(x, uids, valid, train_ids, held_out_uids=held_ids)
    t1 = transform(x, valid, p1)

    # Check training medians near 0 and IQRs near 1 within 1e-5
    for c in range(2):
        flat_tr = t1[:3, c, :].ravel()
        assert abs(float(np.median(flat_tr))) < 1e-5
        iqr_tr = float(np.percentile(flat_tr, 75) - np.percentile(flat_tr, 25))
        assert abs(iqr_tr - 1.0) < 1e-5

    # Multiply held-out values by 100x -> fitted stats and transformed training data IDENTICAL
    x_mut = x.copy()
    x_mut[3:5] *= 100.0
    p2 = fit_robust(x_mut, uids, valid, train_ids, held_out_uids=held_ids)
    t2 = transform(x_mut, valid, p2)
    assert p1["median_uv"] == p2["median_uv"]
    assert p1["iqr_uv"] == p2["iqr_uv"]
    np.testing.assert_array_equal(t1[:3], t2[:3])
    assert np.all(np.isnan(t1[5]))

    # Session 3 training ID MUST be rejected
    ses3_uids = np.array(["sub01|ses3|reaching|realMove|r|T0"])
    with pytest.raises(ScalingError, match="Session 3"):
        fit_robust(x[:1], ses3_uids, np.array([True]), ses3_uids.tolist())

    # End-to-end separate output preserves primary checksum
    rec_dir, _ = _make_clean_export(tmp_path)
    primary_sha = file_sha256(rec_dir / "epochs.npz")
    trials = pd.read_csv(rec_dir / "trials.csv", dtype={"trial_uid": str})
    val_ids = trials[trials["valid"].astype(bool)]["trial_uid"].head(3).tolist()
    tman = tmp_path / "train_manifest.csv"
    pd.DataFrame({"trial_uid": val_ids}).to_csv(tman, index=False)
    sc_out = tmp_path / "scaled_copy"
    sc_res = run_scaling_for_recording(rec_dir, tman, sc_out)
    assert sc_res["primary_unchanged"] is True
    assert file_sha256(rec_dir / "epochs.npz") == primary_sha
