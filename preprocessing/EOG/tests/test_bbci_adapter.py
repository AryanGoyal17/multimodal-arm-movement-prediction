"""Unit tests for the BBCI lossless_2500hz_v1 folder input adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exo_eog.io_eog import SourceError, discover, file_sha256, load_recording, resolve_markers
from exo_eog.signal import derive_bipolar


def _make_bbci_folder(root: Path, name: str = "sub99_ses1_reaching_realMove") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    # Raw int16 values: col0=hEOG_L, col1=hEOG_R, col2=vEOG_U, col3=vEOG_D
    sig = np.tile(np.array([[1000, 400, 500, 200]], dtype=np.int16), (30000, 1))
    np.save(d / "signal.npy", sig)
    res = [0.1, 0.2, 0.3, 0.4]
    info = {
        "canonical_id": name,
        "signal": {
            "file": "signal.npy",
            "shape": [30000, 4],
            "dtype": "int16",
            "layout": "time x channel",
            "clab": ["hEOG_L", "hEOG_R", "vEOG_U", "vEOG_D"],
            "resolution": res,
            "physical_units_note": "uV by BBCI convention",
            "fs": 2500,
        },
        "files_sha256": {"signal.npy": file_sha256(d / "signal.npy")},
    }
    (d / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    mk = pd.DataFrame([
        {"source": "mrk", "index_in_source": 0, "pos_orig": 1.0, "toe": 8.0, "class_index": 6, "class_name": "Rest", "y_colsum": 1.0},
        {"source": "mrk", "index_in_source": 1, "pos_orig": 17501.0, "toe": 11.0, "class_index": 0, "class_name": "Forward", "y_colsum": 1.0},
        {"source": "mrk", "index_in_source": 2, "pos_orig": 27501.0, "toe": 8.0, "class_index": 6, "class_name": "Rest", "y_colsum": 1.0},
        {"source": "mrk.misc", "index_in_source": 0, "pos_orig": 1.0, "toe": 13.0, "class_index": 0, "class_name": "Start", "y_colsum": 1.0},
    ])
    mk.to_csv(d / "markers.csv", index=False)
    return d


def test_bbci_discovery_no_double_count_and_calibration(tmp_path: Path):
    d = _make_bbci_folder(tmp_path)
    recs = discover(tmp_path, condition_filter="realMove")
    assert len(recs) == 1
    assert recs[0].status == "ELIGIBLE"
    assert recs[0].format == "bbci_lossless_v1"

    loaded = load_recording(d)
    assert loaded.data_uv.shape == (30000, 4)
    assert loaded.data_uv.dtype == np.float64
    # Expected calibrated columns in [EOG1=hEOG_L, EOG2=vEOG_U, EOG3=vEOG_D, EOG4=hEOG_R]:
    # hEOG_L = 1000*0.1 = 100, vEOG_U = 500*0.3 = 150, vEOG_D = 200*0.4 = 80, hEOG_R = 400*0.2 = 80
    np.testing.assert_allclose(loaded.data_uv[0], [100.0, 150.0, 80.0, 80.0], atol=1e-9)

    bp, inv = derive_bipolar(loaded.data_uv)
    # HEOG = hEOG_L - hEOG_R = 100 - 80 = 20; VEOG = vEOG_U - vEOG_D = 150 - 80 = 70
    np.testing.assert_allclose(bp[0], [20.0, 70.0], atol=1e-9)
    assert not np.any(inv)

    ev = resolve_markers(loaded)
    assert len(ev) == 1
    assert ev.loc[0, "exec_start_s"] == pytest.approx(7.0)  # (17501 - 1) / 2500
    assert ev.loc[0, "rest_start_s"] == pytest.approx(0.0)
    assert ev.loc[0, "cue_start_s"] == pytest.approx(4.0)
    assert ev.loc[0, "exec_end_s"] == pytest.approx(11.0)
    assert ev.loc[0, "task_qualified_label"] == "reaching::Forward"


def test_bbci_sha256_mismatch_blocked(tmp_path: Path):
    d = _make_bbci_folder(tmp_path)
    info_p = d / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    info["files_sha256"]["signal.npy"] = "0" * 64
    info_p.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(SourceError, match="SHA-256 mismatch"):
        load_recording(d)
