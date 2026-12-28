# HANDOFF_SUMMARY.md — EOG Preprocessing Handoff

> **Status: IMPLEMENTATION & SYNTHETIC VERIFICATION COMPLETE · REAL-DATA CERTIFICATION `BLOCKED`.**  
> All pipeline code, configuration, 31 automated unit/verifier tests, 10× 300 DPI diagnostic figures, shell wrappers, and documentation are built and verified on deterministic synthetic fixtures. No real Jeong et al. (2020) GigaDB 100788 recordings exist in this workspace, so real-data checks cannot be certified yet.

## How Downstream Multimodal Fusion Will Consume Outputs

Once run on real recordings, each recording produces `outputs/<run_id>/<recording_id>/`:

- Load `epochs.npz` with `np.load("epochs.npz", allow_pickle=False)`.
- Select clean usable trials using `valid == True` (keep `review == True` available for sensitivity checks).
- `X_uv` is **unscaled float32 microvolts**, shape `(N, 2, 1000)` in `[HEOG, VEOG]` order, 250 Hz, `[0, 4.0 s)` relative to execution onset.
- Join chronologically with EEG and EMG tables **strictly on `trial_uid`** (`subject|session|task|condition|recording_id|original_trial_id`), never by row index alone.
- Keep `reaching::Left` distinct from `twist::Left`. Check `blink_mask` (`(N, 1000)` bool) for eye-blink occupancy during movement.

## Definition of Done Checklist (Plan Section H)

| Criterion | Status | Evidence |
|---|---|---|
| Confirmed four real EOG channels, physical units, event semantics, clock and class mappings | **NOT MET (BLOCKED)** | No real GigaDB 100788 recordings present |
| Passed numerical tests for derivation, zero-phase filtering, baseline, blink masks, resampling, epoch timing and QC | **MET** | `python -m pytest -v` → **31 passed in 22.74s** |
| Reviewed a real Session 1 pilot with diagnostic plots; recorded limitations and frozen parameters | **NOT MET (BLOCKED)** | Synthetic pilot complete (`reports/figures/synthetic_pilot/`); real pilot pending |
| Reconciled source rows, exported rows, valid trials and flags for each recording | **MET (synthetic only)** | `reports/coverage.csv`, `outputs/synthetic_batch_run/manifest.csv` |
| Independently reloaded outputs and verified samples, masks, metadata, units and trial alignment | **MET (synthetic only)** | `reports/verification.csv` (21/21 PASS, `max_abs_err = 0.000e+00 µV`, 4/4 corruptions caught) |
| Verified unscaled primary outputs; held-out leakage immunity verified for optional scaler | **MET** | `tests/test_export_verify_scale.py` (`scaled=False` in primary export; scaler disabled by default) |
| Delivered reproducible commands, evidence, decisions, run manifest and handoff summary | **MET** | `README.md`, `PROGRESS.md`, `DECISIONS.md`, `VERIFICATION_REPORT.md`, `RUN_ON_FULL_CACHE.md`, `scripts/` |

## Key Engineering Finding

- For the 4th-order Butterworth `0.1–30.0 Hz` zero-phase bandpass filter (`sosfiltfilt`), the **measured unit-step 1% settling guard is 12.081 s** (vs. 1.755 s impulse energy radius). This is critical for gap/edge handling on real continuous recordings and explains why trials near recording start/end or pauses must be guard-flagged.
