"""Numerical unit tests for P2.1 (raw QC & Welch), P2.2 (bipolar), P3.1 (SOS filter), P3.2 (edge guard)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sp_signal

from exo_eog.quality import raw_quality, welch_summary
from exo_eog.signal import (
    derive_bipolar,
    design_sos,
    estimate_guard_length,
    filter_runs,
    resample_runs,
    sos_double_pass_response,
)
from exo_eog.synthetic import generate_clean_synthetic_eog


def test_p21_raw_quality_gap_flatline_blink_and_zero_mad():
    fs = 250.0
    n = int(20 * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 2.0, size=(n, 4))
    # Known gap in ch 0: [100, 150)
    x[100:150, 0] = np.nan
    # Known 1.5 s flatline in ch 1: [500, 875)
    x[500:875, 1] = 12.345
    # Large natural blink in ch 2 (must be review only, NOT hard invalid!)
    x[:, 2] += 180.0 * np.exp(-0.5 * ((t - 8.0) / 0.06) ** 2)
    # Constant zero-MAD channel 3
    x[:, 3] = 7.0

    q = raw_quality(x, fs, ["EOG1", "EOG2", "EOG3", "EOG4"], flat_s=1.0, outlier_k=8.0)
    ivs = q["intervals"]

    gap = ivs[(ivs["channel"] == "EOG1") & (ivs["reason"] == "NONFINITE_GAP")]
    assert len(gap) == 1
    assert int(gap.iloc[0]["start_sample"]) == 100
    assert int(gap.iloc[0]["end_sample_excl"]) == 150
    assert gap.iloc[0]["severity"] == "hard"

    flat = ivs[(ivs["channel"] == "EOG2") & (ivs["reason"] == "FLATLINE")]
    assert len(flat) == 1
    assert int(flat.iloc[0]["start_sample"]) == 500
    assert int(flat.iloc[0]["end_sample_excl"]) == 875
    assert flat.iloc[0]["severity"] == "hard"

    # Blink triggers review only, never hard_invalid_mask
    blink_rev = ivs[(ivs["channel"] == "EOG3") & (ivs["reason"] == "OUTLIER_REVIEW")]
    assert len(blink_rev) >= 1
    assert all(blink_rev["severity"] == "review")
    assert not np.any(q["hard_invalid_mask"][:, 2])

    # Zero MAD explicit diagnostic
    st3 = [s for s in q["channel_stats"] if s["channel"] == "EOG4"][0]
    assert st3["zero_mad"] is True
    assert st3["diagnostic"] == "ZERO_MAD"


def test_p21_welch_10hz_sinusoid_peaks_within_one_bin():
    fs = 250.0
    t = np.arange(int(20 * fs)) / fs
    sig = np.column_stack([10.0 * np.sin(2 * np.pi * 10.0 * t), 5.0 * np.sin(2 * np.pi * 10.0 * t)])
    w = welch_summary(sig, fs, ["HEOG", "VEOG"], window_s=4.0, overlap_fraction=0.5)
    assert w["status"] == "OK"
    df = w["freq_resolution_hz"]
    assert df == pytest.approx(0.25)
    for c in range(2):
        f_peak = float(w["freqs_hz"][np.argmax(w["psd_uv2_per_hz"][:, c])])
        assert abs(f_peak - 10.0) <= df + 1e-12


def test_p22_bipolar_derivation_sign_common_mode_and_mask_propagation():
    # Exact check: [120, 50, 30, 70] -> [50, 20]
    row = np.array([[120.0, 50.0, 30.0, 70.0]])
    bp, inv = derive_bipolar(row)
    np.testing.assert_allclose(bp, np.array([[50.0, 20.0]]), atol=1e-12)
    assert not np.any(inv)

    # Common-mode offset invariance
    bp_off, _ = derive_bipolar(row + 9876.5)
    np.testing.assert_allclose(bp_off, bp, atol=1e-9)

    # Invalid propagation from either parent
    inv4 = np.array([[True, False, False, False], [False, False, True, False]])
    data = np.array([[10.0, 20.0, 30.0, 40.0], [10.0, 20.0, 30.0, 40.0]])
    bp2, inv2 = derive_bipolar(data, inv4)
    assert inv2[0, 0] and not inv2[0, 1]
    assert not inv2[1, 0] and inv2[1, 1]
    assert np.isnan(bp2[0, 0]) and np.isfinite(bp2[0, 1])
    assert np.isfinite(bp2[1, 0]) and np.isnan(bp2[1, 1])

    # Recover H and V from clean synthetic fixture within 1e-9 uV
    fix = generate_clean_synthetic_eog(fs=250.0, duration_s=185.0, seed=5)
    bp_f, inv_f = derive_bipolar(fix["data_uv"])
    valid = ~np.any(inv_f, axis=1)
    np.testing.assert_allclose(bp_f[valid, 0], fix["true_H"][valid], atol=1e-9)
    np.testing.assert_allclose(bp_f[valid, 1], fix["true_V"][valid], atol=1e-9)


@pytest.mark.parametrize("fs", [2500.0, 250.0])
def test_p31_sos_butterworth_double_pass_response_and_phase(fs: float):
    sos = design_sos(fs, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
    freqs = np.array([0.02, 0.1, 1.0, 10.0, 30.0, 60.0])
    gains = sos_double_pass_response(sos, freqs, fs)
    # 0.02 Hz & 60 Hz < 0.01
    assert gains[0] < 0.01
    assert gains[5] < 0.01
    # Cutoffs 0.1 Hz & 30 Hz = 0.50 +/- 0.02 (squared -3 dB)
    assert 0.48 <= gains[1] <= 0.52
    assert 0.48 <= gains[4] <= 0.52
    # Passband 1 Hz & 10 Hz in [0.98, 1.02]
    assert 0.98 <= gains[2] <= 1.02
    assert 0.98 <= gains[3] <= 1.02

    # Zero-phase & <2% amplitude error on a long 60 s 10 Hz fixture well outside the ~12.08 s step guard
    t = np.arange(int(60 * fs)) / fs
    x = np.column_stack([10.0 * np.sin(2 * np.pi * 10.0 * t), 5.0 * np.cos(2 * np.pi * 10.0 * t)])
    ginfo = estimate_guard_length(sos, fs, padtype="odd")
    y, _, _ = filter_runs(x, fs, sos, padtype="odd", guard_samples=ginfo["guard_samples"])
    sl = slice(int(20 * fs), int(40 * fs))
    for c, expected_amp in enumerate([10.0, 5.0]):
        amp_err = abs(np.max(np.abs(y[sl, c])) - expected_amp) / expected_amp
        assert amp_err < 0.02
        # Cross-correlation lag peak within 1 sample of zero lag
        cc = sp_signal.correlate(y[sl, c], x[sl, c], mode="full")
        lag = int(np.argmax(cc) - (len(x[sl, c]) - 1))
        assert abs(lag) <= 1


def test_p32_gap_isolation_guard_length_and_short_block():
    fs = 250.0
    sos = design_sos(fs, order=4, low_hz=0.1, high_hz=30.0, target_hz=250.0)
    ginfo = estimate_guard_length(sos, fs, padtype="odd")
    assert ginfo["guard_samples"] > 0
    assert ginfo["guard_s"] > 0

    rng = np.random.default_rng(99)
    n = int(60 * fs)
    x1 = rng.normal(0.0, 10.0, size=(n, 2))
    gap_s, gap_e = int(30 * fs), int(32 * fs)
    x1[gap_s:gap_e, :] = np.nan
    x2 = x1.copy()
    x2[gap_e:, :] = x2[gap_e:, :] * 50.0 + 999.0  # Dramatically alter block 2

    y1, g1, info1 = filter_runs(x1, fs, sos, guard_samples=ginfo["guard_samples"])
    y2, _, _ = filter_runs(x2, fs, sos, guard_samples=ginfo["guard_samples"])
    # Block 1 MUST remain bit-for-bit identical
    np.testing.assert_array_equal(y1[:gap_s, :], y2[:gap_s, :])
    assert np.all(np.isnan(y1[gap_s:gap_e, :]))
    assert np.all(g1[gap_s:gap_e])

    # Short block test (length < padlen)
    x_short = np.zeros((10, 2), dtype=np.float64)
    ys, gs, infos = filter_runs(x_short, fs, sos, guard_samples=50)
    assert infos["short_blocks_no_filter"] == 1
    assert np.all(np.isnan(ys))
    assert np.all(gs)


def test_p51_polyphase_resampling_length_amplitude_alias_and_offgrid_gap():
    fs_in = 2500.0
    fs_out = 250.0
    # 10 uninterrupted seconds -> exactly 2500 samples
    t = np.arange(int(10 * fs_in)) / fs_in
    # Centred pulse at 2.0 s
    pulse = np.exp(-0.5 * ((t - 2.0) / 0.02) ** 2)
    tone10 = 10.0 * np.sin(2 * np.pi * 10.0 * t)
    tone200 = 10.0 * np.sin(2 * np.pi * 200.0 * t)

    bp_p, _, _ = resample_runs(np.column_stack([pulse, tone10]), fs_in, fs_out)
    assert bp_p.shape == (2500, 2)
    assert int(np.argmax(bp_p[:, 0])) == 500  # 2.0 s * 250 Hz == index 500
    # 10 Hz amplitude retained within 1% away from edges
    amp10 = np.max(np.abs(bp_p[250:2250, 1]))
    assert abs(amp10 - 10.0) / 10.0 < 0.01

    # 200 Hz alias suppression < 1% of input RMS
    in_rms = float(np.sqrt(np.mean(tone200 ** 2)))
    rs_200, _, _ = resample_runs(np.column_stack([tone200, tone200]), fs_in, fs_out)
    out_rms = float(np.sqrt(np.mean(rs_200[250:2250, 0] ** 2)))
    assert out_rms / in_rms < 0.01

    # Identity at 250 Hz
    x250 = np.column_stack([np.sin(np.linspace(0, 10, 500)), np.cos(np.linspace(0, 10, 500))])
    id_out, _, id_info = resample_runs(x250, 250.0, 250.0)
    assert id_info["mode"] == "identity"
    np.testing.assert_array_equal(id_out, x250)

    # Off-grid gap start (sample 1003, not divisible by 10)
    xg = np.ones((2500, 2), dtype=np.float64)
    xg[900:1003, :] = np.nan
    og_out, og_inv, og_info = resample_runs(xg, 2500.0, 250.0)
    assert og_out.shape == (250, 2)
    blk2 = og_info["blocks"][1]
    assert blk2["trim_head_samples"] == 7  # 1003 -> 1010
    assert og_inv[100]  # gap preserved on global grid
    assert not og_inv[101]  # aligned start at 1010 / 10 = 101
