# VERIFICATION_REPORT.md — Measured Automated & Synthetic Verification Results

> **Important scope note:** All passing numerical checks below were executed on deterministic **synthetic fixtures** and automated unit tests (`31 passed in 22.74s`). **Real-data checks for Jeong et al. (2020) GigaDB 100788 are `BLOCKED`** because no real EOG recordings exist in this workspace.

- **Environment:** Python 3.14.6, NumPy 2.4.6, SciPy 1.18.0, pandas 3.0.3, Matplotlib 3.11.0, PyYAML 6.0.3, pytest 9.0.3, h5py 3.16.0
- **Config hash:** `4427f1a0e8feb6755152ee064868325006757076dcd9f629545c9defc150f66e`
- **Pytest result:** `31 passed in 22.74s`

## Phase 0 · Workspace & Input Discovery

| Verification check | Expected result | Actual result | Status | Evidence |
|---|---|---|---|---|
| Editable install & config schema validation | Rejects unknown keys, invalid cutoffs, reversed windows, imagery, missing scaling manifest | 9/9 tests passed; canonical hash changes on cutoff change | **PASS** | `tests/test_config.py` |
| Symlink-aware output path guard | Blocks outputs equal to or inside source directory or symlink alias | Raises `PathGuardError` on direct and symlink aliases | **PASS** | `tests/test_config.py` |
| Source discovery & deduplication (synthetic) | Classifies valid, EEG-only, `motorImagery`, duplicate, `epoch_only`, MAT v7.3 HDF5 | 16 discovered; 3 eligible (2500 Hz); all exclusions properly tagged | **PASS** | `reports/inventory.csv` |
| Real GigaDB 100788 EOG source discovery | Locate ≥1 continuous 4-channel EOG recording | No real dataset files present in workspace | **BLOCKED** | `reports/inventory.csv` |

## Phase 1 · Reading, Calibration & Event Alignment

| Verification check | Expected result | Actual result | Status | Evidence |
|---|---|---|---|---|
| Unit conversion, permutation & transpose | `0.0001 V` → `100 µV`; permuted/transposed array matches truth; duplicate map & unknown units blocked | Exact match within `1e-9 µV`; BrainVision 1-based header/marker group parsed | **PASS** | `tests/test_io_and_synthetic.py` |
| Canonical marker conversion & EEG audit | 1-based, 0-based, ms, s match; `Left` task-qualified; ≤4 ms passes, 12 ms fails | Exact `[2.0, 10.0, 20.0]` s; `reaching::Left` distinct; audit PASS/FAIL verified | **PASS** | `tests/test_io_and_synthetic.py` |
| Reproducible synthetic suite | ≥180 s clean & fault fixtures at 2500/250 Hz for all 3 tasks | Bit-identical repeat runs; independent ground truth saved separately | **PASS** | `synthetic_fixtures/` |
| Real electrode mapping, units & EEG clock audit | Verified `channel_map.csv` and ≤4 ms offset vs EEG ledger | No real recordings or EEG trial tables available | **BLOCKED** | N/A |

## Phase 2 · Raw Signal Quality & Bipolar Derivation

| Verification check | Expected result | Actual result | Status | Evidence |
|---|---|---|---|---|
| Gap, flatline, blink review, zero-MAD diagnostics | Exact `[100,150)` gap, `[500,875)` flatline, zero-MAD flagged, blink review-only | Exact sample bounds; blink did not enter `hard_invalid_mask`; `ZERO_MAD` emitted | **PASS** | `tests/test_signal_and_quality.py` |
| Welch PSD (4 s Hann, 50% overlap) | 10 Hz sinusoid peaks within 1 bin (`0.25 Hz`) | Exact peak within `0.25 Hz` on both channels | **PASS** | `tests/test_signal_and_quality.py` |
| Bipolar derivation (`EOG1−EOG4`, `EOG2−EOG3`) | `[120,50,30,70]`→`[50,20]`; offset-invariant; error `<1e-9 µV`; masks propagated | Exact match within `1e-9 µV`; parent invalid masks propagated | **PASS** | `tests/test_signal_and_quality.py` |

## Phase 3 · Continuous Zero-Phase SOS Filtering & Edge Guards

| Verification check | Expected result | Actual result | Status | Evidence |
|---|---|---|---|---|
| Double-pass frequency response (2500 & 250 Hz) | `0.50±0.02` at 0.1/30 Hz; `0.98–1.02` at 1/10 Hz; `<0.01` at 0.02/60 Hz | 2500 Hz: `2.50e-6`, `0.5000`, `1.0000`, `0.9999`, `0.5000`, `3.77e-3` | **PASS** | `04_filter_frequency_response.png` |
| Zero-phase & passband amplitude (steady state) | `<2%` amplitude error and cross-correlation lag ≤1 sample | Interior `[20,40] s`: sin error `0.08%`, cos error `0.43%`, lag `0` | **PASS** | `tests/test_signal_and_quality.py` |
| Edge guard quantification & gap isolation | Guard = `max(impulse 99.9%, step 1%)`; block 1 unchanged when block 2 altered; short block flagged | Guard = **12.081 s** (30,202 samp @ 2500 Hz; impulse = 1.755 s); block 1 bit-identical | **PASS** | `tests/test_signal_and_quality.py` |

## Phase 4 · Pre-Cue Baseline & Adaptive Blink Masking

| Verification check | Expected result | Actual result | Status | Evidence |
|---|---|---|---|---|
| Pre-cue resting baseline `[cue−1, cue)` | Rest `20` / exec `35` → `15 µV`; instruction edit leaves baseline identical; overlaps flagged | Exact `15.0 µV`; missing rest & prior-movement overlap flagged | **PASS** | `tests/test_events_and_epochs.py` |
| Adaptive MAD blink-candidate detection | Detect ±0.15 s pulses within 30 ms; reject 5 ms spike & 1.2 s plateau; flat → unavailable | 2/2 fixture blinks matched; 7/7 pilot blinks detected (0 FP); flat trace unavailable | **PASS** | `07_blink_detection_mask.png` |
| Blink-masked baseline & 80% coverage | Clean median within `1e-9 µV` of 0; 80% valid, 79.6% invalid; masked spike immune | Exact threshold boundary verified; residual `<1e-9 µV` | **PASS** | `tests/test_events_and_epochs.py` |

## Phase 5 · Resampling, Epoch Segmentation & QC Flags

| Verification check | Expected result | Actual result | Status | Evidence |
|---|---|---|---|---|
| Polyphase resampling 2500→250 Hz (Kaiser β=5) | 10 s→2500 samp; pulse@2 s→idx 500; 10 Hz `<1%` err; 200 Hz `<1%` RMS; off-grid gap aligned | All checks passed; identity mode verified at 250 Hz; 1-samp blink survives | **PASS** | `08_before_after_downsampling.png` |
| 4 s epochs & baseline subtraction | 7 s → `[1750, 2750)`; ramp endpoints exact; negative/truncated → NaN placeholder | Exact endpoints verified; no padding/wraparound | **PASS** | `tests/test_events_and_epochs.py` |
| QC flagging & reconciliation | `valid + invalid = N`; blink alone stays valid; union flagged | 15 = 10 valid + 5 invalid (guard zones); blink alone kept valid | **PASS** | `10_qc_statistics.png` |

## Phase 6 · Export, Independent Verifier & Optional Scaling

| Verification check | Expected result | Actual result | Status | Evidence |
|---|---|---|---|---|
| Atomic export & deterministic reload | `allow_pickle=False`; exact dtypes/shapes; identical SHA-256 on repeat run | `epochs_sha256` identical across pilot & batch runs (`7cea58ec...`) | **PASS** | `outputs/synthetic_batch_run/manifest.csv` |
| Standalone independent verifier | `max_abs_err <= 1e-4 µV`; catches swapped pair, missing row, 1-samp shift, changed units | `21/21` checks PASS (`max_abs_err = 0.000e+00 µV`); all 4 corruptions caught | **PASS** | `reports/verification.csv` |
| Optional training-only robust scaling | Median≈0, IQR≈1; 100× held-out mutation leaves train unchanged; Session 3 rejected | All leakage & immutability tests passed (kept disabled by default) | **SKIPPED (optional)** | `tests/test_export_verify_scale.py` |
