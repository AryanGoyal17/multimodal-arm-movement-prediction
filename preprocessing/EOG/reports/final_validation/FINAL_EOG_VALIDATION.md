# FINAL_EOG_VALIDATION.md — Final Signal Quality Validation & Artifact Optimisation

> **Scope:** 4 real Jeong et al. (2020) `ME` recordings (**700 total trials**).  
> **Non-destructive guarantee:** `configs/eog.yaml`, `outputs/real_batch_run/`, `reports/real/`, `reports/optimisation/`, and all raw `real_data/ME/*/signal.npy` files are **100% preserved and SHA-256 verified unchanged**.  
> **Not permanently frozen** pending your review. No feature extraction, normalisation, classification, or fusion performed.

## 1. Final Comparison Table

| Metric | Original Pipeline (`baseline_v1`) | Optimised Pipeline (`bandpass_only`) | Quality-Validated Pipeline (`bandpass_only` + 3-tier QC) |
|---|---:|---:|---:|
| **Total trials** | 700 | 700 | **700** |
| **Clean trials (`PASS`)** | 581 | 698 | **408** |
| **Review trials (`REVIEW`)** | 0 *(unflagged)* | 0 *(unflagged)* | **287** *(preserved, flagged)* |
| **Rejected trials (`FAIL`)** | 119 | 2 | **5** |
| **Clean trial retention (%)** | 83.00% | 99.71% | **58.29% strict `PASS`** *(99.29% technically intact `PASS+REVIEW`)* |
| **Artifact / rejection (%)** | 17.00% | 0.29% | **41.71% (`REVIEW+FAIL`)** / **0.71% hard `FAIL`** |
| **Residual drift (`\|epoch median\|`, µV)** | 44.67 | **30.12** | **30.12** |
| **Residual slope (`\|µV/s\|`)** | 15.54 | 15.54 | 15.54 |
| **Common-set Pearson `r` (HEOG / VEOG)** | 0.9214 / 0.9093 | **1.0000 / 1.0000** | **1.0000 / 1.0000** |
| **PSD ratio (0.1–4 / 4–12 / 12–30 Hz)** | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| **Computational time (4 recordings, s)** | 8.46 s | **8.40 s** | **8.40 s** |

*(For reference, `adaptive_clean_rest_1.0s` retained **671/700 = 95.86%**, mean `|epoch median| = 44.67 µV`, `r = 0.9214 / 0.9093`, `8.47 s`.)*

## 2. Step 1 — Validation of the 117 Recovered Trials

The 117 trials rejected by `baseline_v1` but retained by bandpass-only are **NOT noisier** than the 581 originally accepted trials — their median amplitudes and blink occupancy are slightly **lower** (cleaner):

| Metric (Median) | Originally Accepted (`n = 581`) | Recovered by BP-Only (`n = 117`) |
|---|---:|---:|
| HEOG / VEOG RMS (µV) | `61.62 / 113.13` | **`58.21 / 97.57`** |
| HEOG / VEOG PTP (µV) | `328.06 / 619.76` | **`307.39 / 569.27`** |
| Epoch Max `\|Amp\|` (µV) | `407.39` | **`389.54`** |
| Blink Occupancy | `0.105` | **`0.097`** |
| `\|Epoch Median\|` HEOG / VEOG (µV) | `5.20 / 9.39` | **`4.19 / 5.96`** |
| Derivative-spike / Ringing hits | `4 / 5` | **`1 / 1`** |
| Final QC tier breakdown | — | **`72 PASS`, `44 REVIEW`, `1 FAIL`** |

## 3. Step 2 — Electrode Artifact Detection (`electrode_artifact_analysis.csv`)

- **First-derivative spike detector (native `2500 Hz`, floor `50,000 µV/s` = `500 µV / 10 ms`):**
  - **`sub12_ses1_multigrasp_realMove` `hEOG_L`:** **`1,589` raw hit samples** (`1,076` dilated @ 250 Hz = `0.204%`), propagating `±1.755 s` (99.9% impulse ringing zone) to **`2.708%`** of the recording. All other 3 `sub12` channels = **`0` hits**. Visual inspection of `02_subject12_artifact_overlays.png` also reveals **two brief ~10 s flat-topped `+3,300 µV` ceiling excursions** (`min 17.1–17.2` and `min 18.3–18.4`) flanking the rapid electrode-pop crashes (`min 17.4–18.3`).
  - **`sub23_ses1_multigrasp_realMove` `vEOG_U`:** **`45` raw hit samples** (`0.237%` ringing zone). All other 11 `sub23` channels = **`0` hits**.
- **Adaptive MAD amplitude detector (`k = 8.0`, 250 Hz):** Flags `3.604%` of `sub12 hEOG_L` (threshold `2,292.32 µV`) and `0.22–1.38%` across normal `sub23` channels (sensitive to large natural blinks).
- **Moving-window variance detector (`1.0 s`, `log10(var)` MAD `k = 8.0`):** Over-conservative on heavy-tailed EOG bursts (`threshold_std` = `16,840 µV` on `sub12 hEOG_L`, `0%` flagged). Reported honestly rather than artificially retuned.

## 4. Step 5 — Calibration & Unverifiable Assumptions

- **Verified:** All 4 `signal.npy` SHA-256 hashes match `info.json`; `fs = 2500 Hz`; `int16 × resolution[k]` applied once per channel; `HEOG = hEOG_L − hEOG_R`, `VEOG = vEOG_U − vEOG_D`; 1-based `pos_orig` converted once; `MOVE → Rest = 4.010–4.273 s` confirms movement markers are execution onsets.
- **Unverifiable assumptions documented:** (1) Physical units (`µV`) rely on BBCI convention + physiological magnitude, not an explicit unit string in `.mat`/`info.json`; (2) no explicit visual-cue trigger in `markers.csv`; (3) no manual blink ground truth; (4) no team EEG trial table (`--trial-root`) supplied yet for cross-modal clock verification.

## 5. Step 6 — Final Reproducible 3-Tier QC (`final_trial_quality.csv`)

| Recording | `PASS` | `REVIEW` | `FAIL` | Total |
|---|---:|---:|---:|---:|
| `sub23_ses1_reaching_realMove` | 205 | 95 | 0 | 300 |
| `sub23_ses1_multigrasp_realMove` | 54 | 95 | 1 | 150 |
| `sub23_ses1_twist_realMove` | 69 | 30 | 1 | 100 |
| `sub12_ses1_multigrasp_realMove` | 80 | 67 | 3 | 150 |
| **Total** | **408 (58.29%)** | **287 (41.00%)** | **5 (0.71%)** | **700** |

- **`FAIL` causes (`n = 5`):** `3` `SEVERE_ELECTRODE_POP_EXCURSION` (all in `sub12`, derivative spike + `> 1500 µV`) + `2` `FILTER_GUARD_CONTAMINATED` / `INCOMPLETE_EPOCH` (final trial of `sub23` multigrasp & `sub23` twist).
- **`REVIEW` causes (`n = 287`, overlapping):** `MAD_AMPLITUDE_OUTLIER` (`221`), `EXTREME_AMPLITUDE_GT_500UV` (`136`), `FILTER_RINGING_NEAR_POP` (`3`), `DERIVATIVE_SPIKE_ARTIFACT` (`2`). Note that many `REVIEW` trials simply contain large natural blinks/saccades (>500 µV), not hardware corruption.
- **Protocol metadata separated:** `CUE_MARKER_ESTIMATED_FROM_PROTOCOL` and `OFFLINE_ZERO_PHASE_FILTER` are stored in `protocol_note` so `qc_tier` reflects genuine waveform quality.

## 6. Plain-Language Answers

1. **What signal quality problems were discovered?** (a) `sub12 hEOG_L` has **1,589** fast derivative-spike samples from transient electrode pops (causing 3 severe `FAIL` trials); (b) `sub23 multigrasp vEOG_U` has 1 brief disturbance (`45` raw hits); (c) `2` final trials sit inside the 12.081 s filter edge guard; (d) ~19.5–21.1% of `sub23` blink candidates are negative VEOG deflections (possible downward saccades/rebounds); (e) the raw BBCI source already carries a ~40 Hz low-pass roll-off and 50 Hz notch.
2. **How many of the 698 retained trials are genuinely usable?** **695 / 698 (`99.6%`)** are technically intact (`408` strictly clean **`PASS`**, **`287` `REVIEW`** mostly due to natural large blinks/saccades >500 µV), and **3** `sub12` trials should be excluded as **`FAIL`** (`SEVERE_ELECTRODE_POP_EXCURSION`).
3. **What improvements were achieved?** Eliminated **117 unnecessary blink-baseline rejections** (`|epoch median|` dropped **`44.67 → 30.12 µV`**), replaced blind trial rejection with **objective derivative-spike + ringing-zone artifact masks**, and separated **hard `FAIL` (`0.71%`)** from **inspectable `REVIEW` (`41.00%`)** without modifying raw waveforms or relaxing thresholds.
4. **What is our final quality-controlled retention rate?** **`58.29%` (`408/700`) strictly clean `PASS`**, and **`99.29%` (`695/700`) technically usable (`PASS + REVIEW`)** with only **`0.71%` (`5/700`) hard `FAIL`**.
5. **Is our pipeline ready for the complete dataset?** **Technically YES for EOG preprocessing** — once you approve `recommended_final_eog.yaml`, and with **two pending prerequisites before full-study sign-off**: (1) cross-modal clock alignment against the team's EEG trial tables (`--trial-root`), and (2) manual spot-checking of `REVIEW` trials / `sub12`-style electrode pops across all 25 participants × 3 sessions.

## 7. Deliverables & 300 DPI Figures

- [recovered_trials_analysis.csv](recovered_trials_analysis.csv) · [electrode_artifact_analysis.csv](electrode_artifact_analysis.csv) · [blink_validation_report.md](blink_validation_report.md) · [final_trial_quality.csv](final_trial_quality.csv) · [final_configuration_comparison.csv](final_configuration_comparison.csv) · [calibration_audit.csv](calibration_audit.csv) · [recommended_final_eog.yaml](recommended_final_eog.yaml)
- Figures: [01_recovered_vs_accepted.png](../figures/final_validation/01_recovered_vs_accepted.png) · [02_subject12_artifact_overlays.png](../figures/final_validation/02_subject12_artifact_overlays.png) · [03_blink_representative_waveforms.png](../figures/final_validation/03_blink_representative_waveforms.png) · [04_final_qc_per_recording.png](../figures/final_validation/04_final_qc_per_recording.png) · [05_final_qc_per_class.png](../figures/final_validation/05_final_qc_per_class.png)
