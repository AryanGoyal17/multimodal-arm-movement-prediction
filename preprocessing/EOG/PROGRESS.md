# PROGRESS.md — EOG Preprocessing Pipeline

Last updated: 2026-12-24  
Package root: `preprocessing/eog/` (`exo_eog` v0.1.0)  
Config hash (`configs/eog.yaml`): `4427f1a0e8feb6755152ee064868325006757076dcd9f629545c9defc150f66e`

| Step | Description | Synthetic Status | Real Data Status (4 ME recordings) | Evidence |
|---|---|---|---|---|
| P0.1 | Safe workspace, `exo_eog` package, config validation, path guards | **PASS** | N/A | `tests/test_config.py` (9/9 passed) |
| P0.2 | Source discovery, BBCI adapter, `inventory.csv` | **PASS** | **PASS (4/4 eligible)** | `reports/real/inventory.csv`, `tests/test_bbci_adapter.py` |
| P1.1 | Per-channel `int16 -> float64 * resolution[k]`, BBCI labels | **PASS** | **PASS (units BBCI conv., verified physiologically)** | `outputs/real_batch_run/*/metadata.json` |
| P1.2 | 1-based `pos_orig` -> 0-based, `MOVE` = execution onset | **PASS** | **PARTIAL (no EEG table for cross-modal check; no explicit cue marker)** | `reports/real/qc_summary.md` |
| P1.3 | Deterministic clean & faulty synthetic fixtures (2500 & 250 Hz) | **PASS** | N/A | `synthetic_fixtures/` |
| P2.1 | Raw QC (MAD, flatline, gap, zero-MAD) & Welch PSD | **PASS** | **PASS (0 flatlines, raw ~40 Hz LP + 50 Hz notch detected)** | `reports/figures/real_pilot/05_psd_comparison.png` |
| P2.2 | Bipolar HEOG (`hEOG_L−hEOG_R`) & VEOG (`vEOG_U−vEOG_D`) | **PASS** | **PASS (10 real rows & anti-correlation verified)** | `reports/figures/real_pilot/01_raw_4ch_eog.png` |
| P3.1 | 4th-order Butterworth SOS zero-phase filter (0.1–30 Hz) | **PASS** | **PASS** | `reports/figures/real_pilot/03_before_after_butterworth.png` |
| P3.2 | Edge guard quantification (12.081 s step settling) & gap isolation | **PASS** | **PASS (only 2/700 trials affected)** | `reports/real/qc_summary.md` |
| P4.1 | Pre-cue rest reference `[cue−1, cue)` (protocol-estimated cue) | **PASS** | **PASS (flagged `CUE_MARKER_ESTIMATED_FROM_PROTOCOL`)** | `reports/figures/real_pilot/06_baseline_correction.png` |
| P4.2 | Adaptive MAD blink-candidate detection & Boolean mask | **PASS** | **PASS (4,035 candidates across 4 recordings)** | `reports/figures/real_pilot/07_blink_detection_mask.png` |
| P4.3 | Blink-masked resting median baseline & 80% coverage rule | **PASS** | **PASS (581/700 valid; 113 blink-masked baseline)** | `reports/real/qc_summary.md` |
| P5.1 | Anti-aliased polyphase resampling (2500→250 Hz, Kaiser β=5) | **PASS** | **PASS** | `reports/figures/real_pilot/08_before_after_downsampling.png` |
| P5.2 | Chronological 4 s baseline-corrected epochs & NaN placeholders | **PASS** | **PASS** | `reports/figures/real_pilot/09_movement_epochs.png` |
| P5.3 | Separate hard (`valid`) vs `review` flags & reconciliation | **PASS** | **PASS (700 = 581 + 119 reconciled)** | `outputs/real_batch_run/manifest.csv` |
| P6.1 | Atomic export (`epochs.npz`, `trials.csv`, `intervals.csv`, `metadata.json`, `manifest.csv`) | **PASS** | **PASS** | `outputs/real_batch_run/manifest.csv` |
| P6.2 | Standalone independent verifier (catches 4 intentional corruptions) | **PASS** | **PASS (28/28 checks, `max_abs_err = 0.000e+00 µV`)** | `reports/real/verification.csv` |
| P6.3 | Optional training-only robust scaling (disabled by default) | **SKIPPED (optional)** | **SKIPPED (optional)** | `tests/test_export_verify_scale.py` |
| P7.1 | Pilot review & 10× 300 DPI diagnostic figures | **PASS** | **PASS (`sub23_ses1_reaching_realMove`)** | `reports/figures/real_pilot/` |
| P7.2 | Batch run across available `realMove` recordings | **PASS (synthetic)** | **PASS (4/4 processed; partial study coverage)** | `reports/real/coverage.csv` |
| P7.3 | Handoff documentation & Definition of Done checklist | **PASS** | **PARTIAL (awaiting remaining subjects/sessions & EEG table)** | `HANDOFF_SUMMARY.md`, `reports/real/qc_summary.md` |

## First Unresolved Step (When Real Data Arrives)

Start at **P0.2 (real)** using `scripts/run_eog_pipeline.sh "<REAL_DATA_DIR>" "outputs/real_run_01"`.
