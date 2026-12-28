# Signal Quality & Coverage Summary (`qc_summary.md`)

> **Status: SYNTHETIC VERIFICATION ONLY.** No real Jeong et al. (2020) GigaDB 100788 recordings were available in this workspace. Do **not** interpret synthetic metrics as real study signal quality.

## Synthetic Batch Run (`outputs/synthetic_batch_run`)

- **Discovered files:** 16
- **Eligible (unique, continuous, 2500 Hz `realMove`):** 3 (`reaching`, `multigrasp`, `twist`, 15 trials each)
- **Rejected/excluded dispositions:**
  - `EEG_ONLY_NO_EOG`: 1 (`eeg_250hz.npy`, 60 columns)
  - `EXCLUDED_CONDITION`: 1 (`sub01_ses1_reaching_motorImagery.npz`)
  - `EPOCH_ONLY`: 1 (`epoch_only.npz`, shape `(10, 4, 1000)`)
  - `DUPLICATE`: 6 (SHA-256 exact copies and lower-rate 250 Hz logical duplicates)
  - `MISSING_EOG_CHANNELS`: 4 (independent ground-truth sidecar archives without channel labels)
- **Processed OK:** 3 / 3 eligible recordings (`0` failures)
- **Independent verification (`reports/verification.csv`):** 21 / 21 checks `PASS`, `max_abs_err = 0.000e+00 µV`
- **Per-recording trial reconciliation:** 15 source trials = 10 valid + 5 invalid (trials touching the measured 12.081 s filter edge/pause guard)
- **Review flag note:** All 15 trials carry `POSSIBLE_VISUAL_CUE_SPILLOVER` as an offline zero-phase review flag (not a hard failure). Because 100% > 15% threshold, `recording_flagged_for_review = True`.
- **Blink detector (pilot):** 7 / 7 injected blinks detected (3 pre-pause, 4 post-pause), 0 false positives, detector available on all blocks.
- **Elapsed time:** ~0.214–0.220 s per 185 s × 4 ch @ 2500 Hz recording.

## Real Dataset Coverage (Jeong et al., 2020 — GigaDB 100788)

| Item | Expected (complete study) | Observed | Status |
|---|---|---|---|
| Participants | 25 | 0 | **BLOCKED** |
| Sessions | 3 | 0 | **BLOCKED** |
| Tasks (`reaching` / `multigrasp` / `twist`) | 300 / 150 / 100 per subject-session | 0 / 0 / 0 | **BLOCKED** |
| Total execution trials | 41,250 | 0 | **BLOCKED** |
