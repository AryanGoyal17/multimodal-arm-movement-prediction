# FINAL_EOG_PREPROCESSING_REPORT.md — `EOG_PREPROCESSING_V1.0`

**Project:** Upper-limb movement decoding for exoskeleton control (EOG preprocessing module ONLY)  
**Dataset:** Jeong et al. (2020), GigaDB 100788 (4 available real motor execution recordings)  
**Version:** `EOG_PREPROCESSING_V1.0` (frozen for the 4 available recordings)  
**Config:** `configs/eog_final_v1.yaml` (`config_hash` recorded in `reports/final_eog_v1/version_manifest.json`)

## 1. Research Objective

Design, verify, optimise, and freeze a reproducible, non-destructive EOG preprocessing pipeline converting continuous 4-electrode recordings into unnormalised, chronological `(N, 2, 1000)` `float32` microvolt epochs (`[HEOG, VEOG]`, 250 Hz, 4 s motor execution) with explicit blink masks, electrode artifact masks, and reproducible 3-tier (`PASS` / `REVIEW` / `FAIL`) quality control flags.

## 2. Dataset Description

Jeong et al. (2020) records multimodal EEG (60 ch), EMG (7 ch), and EOG (4 ch) at 2500 Hz across 25 participants, 3 sessions, and 11 intuitive upper-limb execution classes (`reaching`: 6 classes × 50, `multigrasp`: 3 × 50, `twist`: 2 × 50 = 550 trials/subject-session). This module operates exclusively on the 4 EOG electrodes for motor execution (`realMove`).

## 3. Actual Recordings Available (Partial Study: 4 / 225 Task-Sessions)

| Recording | Shape (`int16`, 2500 Hz) | Duration (s) | Channels (`clab`) | Resolution (`µV/cnt`) | Trials |
|---|---|---:|---|---|---:|
| `sub23_ses1_reaching_realMove` | `(8,414,100, 4)` | 3365.64 | `hEOG_L, hEOG_R, vEOG_U, vEOG_D` | `[0.03616, 0.03670, 0.04404, 0.02207]` | 300 |
| `sub23_ses1_multigrasp_realMove` | `(3,833,100, 4)` | 1533.24 | `hEOG_L, hEOG_R, vEOG_U, vEOG_D` | `[0.03400, 0.06243, 0.05767, 0.02028]` | 150 |
| `sub23_ses1_twist_realMove` | `(2,641,600, 4)` | 1056.64 | `hEOG_L, hEOG_R, vEOG_U, vEOG_D` | `[0.02164, 0.05190, 0.03356, 0.01108]` | 100 |
| `sub12_ses1_multigrasp_realMove` | `(5,273,200, 4)` | 2109.28 | `hEOG_L, hEOG_R, vEOG_U, vEOG_D` | `[0.11198, 0.02170, 0.04802, 0.01758]` | 150 |
| **Total** | — | **8064.80** | — | — | **700** |

## 4. Original Signal Characteristics

- **Pre-filtering observed in source PSD (`figures/05_psd_comparison.png`):** Steep roll-off around ~40 Hz and a deep 50 Hz notch (`~10⁻⁶ µV²/Hz`) already exist in the raw `int16` recordings.
- **Physical units:** `info.json` states µV by BBCI convention (unstated in file header). After `int16 × resolution[k]`, `sub23` bipolar robust σ = `27.2–27.7 µV` (HEOG) and `51.5–63.7 µV` (VEOG), consistent with human EOG in µV.
- **Quantization:** `int16` reaches `±32767` only 1–3 times per channel, confirming lossless max-range quantization rather than amplifier clipping.
- **Marker timing:** `MOVE → Rest` spans `4.010–4.273 s` across all 700 trials, proving movement markers denote **execution onset** (no +3 s offset added). No explicit visual-cue trigger exists in `markers.csv`. `pos_orig` is 1-based MATLAB sample index (converted to 0-based Python index once).
- **Subject 12 specifics:** Transient `hEOG_L` electrode pops (`1,589` raw hits `≥ 50,000 µV/s`) and **10 flat-topped `+3,277 µV` ceiling plateau runs** (including minutes 17.1–18.7), plus 50 legitimate 4th-class `Rest → Rest` slots spaced `10.07–10.66 s` apart.

## 5. Complete Final Preprocessing Pipeline (`EOG_PREPROCESSING_V1.0`)

| Technique | Purpose | Complexity | Research Priority | Selected Parameters | Justification |
|---|---|---|---|---|---|
| 1. Integrity & loading | SHA-256 check, read `info.json` & `markers.csv` | O(N) | Mandatory | `bbci_lossless_v1`, 1-based→0-based once | Prevents silent corruption or index drift |
| 2. Physical calibration | Convert `int16` counts to `float64` µV | O(N) | Mandatory | `x_k = int16_k * resolution[k]` | Restores true per-channel scale before subtraction |
| 3. Raw QC & Welch PSD | Inspect gaps, flatlines, MAD, PSD | O(N log N) | Mandatory | 4 s Hann, 50% overlap, `flat_s=1.0 s` | Detects pre-filtering, drift, and dead channels |
| 4. Bipolar derivation | Cancel common-mode noise | O(N) | Mandatory | `HEOG=hEOG_L−hEOG_R`, `VEOG=vEOG_U−vEOG_D` | Uses verified physical labels & anti-correlated pairs |
| 5. Butterworth SOS bandpass | Remove DC drift & >30 Hz EMG/noise | O(N) | Mandatory | Order 4, `0.1–30.0 Hz`, `sosfiltfilt`, `padtype="odd"` | Zero-phase double-pass; gain `0.50` at cutoffs, `<0.004` at 60 Hz |
| 6. Baseline subtraction | Compare extra pre-cue offset removal | O(T) | Optional | **`none`** (bandpass-only) | `0.1 Hz` HP removes DC; extra median added offset noise (`30.12→44.67 µV`) |
| 7. Blink detection & mask | Flag blink candidates without altering signal | O(N) | High | Adaptive MAD `k=4.0`, width `0.06–0.60 s`, margin `0.05 s` | Captures positive/negative blinks; no interpolation |
| 8. Derivative pop detector | Catch sudden electrode discontinuities | O(N) | High | Native `2500 Hz`, `max(10×MAD, 50k µV/s)`, dil `0.05 s` | 100% specificity on `sub12` pops (`0` false alarms in `sub23`) |
| 9. Ringing contamination mask | Propagate zero-phase filter impulse spread | O(N) | High | `±1.755 s` (99.9% impulse energy radius) | Flags epochs affected by nearby pop ringing |
| 10. Linear moving-RMS MAD | Catch sustained noisy amplitude bursts | O(N) | High | `1.0 s` window, linear RMS MAD `k=8.0` | Superior to `log10(var)`; caught 19 missed `PASS` trials |
| 11. Local ceiling plateau | Catch flat-topped high-amplitude saturation | O(N) | High | `≥0.25 s`, `|x|≥2000 µV`, `|dx/dt|≤500 µV/s`, `std≤25 µV` | Above 1 LSB (`280 µV/s`); caught all 10 `sub12` plateaus |
| 12. Polyphase resampling | Anti-aliased downsampling to 250 Hz | O(N) | Mandatory | `up=1, down=10`, Kaiser `β=5.0` | `<1%` 10 Hz error, `<1%` 200 Hz alias RMS |
| 13. Epoch segmentation | Extract chronological 4 s execution windows | O(T) | Mandatory | `[0.0, 4.0) s` → `(2, 1000)` `float32` µV | Aligned to `floor(t*250+0.5)`; no silent drops |
| 14. 3-tier QC (`PASS`/`REVIEW`/`FAIL`) | Separate clean, ambiguous, and corrupted | O(T) | Mandatory | Objective morphology + technical masks | Zero forced promotions; all 700 rows preserved |

## 6. Mathematical Formulas

- **Calibration:** $x_{k}(t) = q_{k}(t) \cdot r_k$ (`int16` → `float64` µV).
- **Bipolar:** $\text{HEOG} = x_{\text{hEOG\_L}} - x_{\text{hEOG\_R}}$, $\text{VEOG} = x_{\text{vEOG\_U}} - x_{\text{vEOG\_D}}$.
- **Robust scale:** $\sigma_{\text{MAD}} = 1.4826 \cdot \text{median}(|x - \text{median}(x)|)$.
- **Zero-phase SOS:** $y = \text{sosfiltfilt}(\text{SOS}_4, x)$, double-pass magnitude $|H(f)|^2$.
- **Blink threshold:** $|V - \text{median}(V)| > 4 \cdot \sigma_{\text{MAD}}$.
- **Local plateau:** $|x| \ge 2000\text{ µV}$, $|dx/dt| \le 500\text{ µV/s}$, duration $\ge 0.25\text{ s}$, window $\text{std} \le 25\text{ µV}$.
- **Onset mapping:** $n_{250} = \lfloor t_{\text{exec}} \cdot 250 + 0.5 \rfloor$, where $t_{\text{exec}} = (\text{pos\_orig} - 1) / 2500$.

## 7. Parameter Selection, 8. Alternatives Investigated & 9–10. Experimental Evolution

*(Note: **Trial retention**, **strict `PASS` rate**, **`REVIEW` %**, and **hard `FAIL` %** are data-quality metrics — NOT classification accuracy.)*

| Pipeline Stage | Total | `PASS` / Accepted | `REVIEW` | `FAIL` / Rejected | Strict `PASS` % | Non-Rejected % | Hard Reject % | Mean `\|Epoch Median\|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original `baseline_v1` (`med_1.0s`, `k=4`, 80%) | 700 | 581 | 0 *(unflagged)* | 119 | 83.00% | 83.00% | 17.00% | 44.67 µV |
| Adaptive clean-rest (`1.0 s`, `k=4`, 80%) | 700 | 671 | 0 *(unflagged)* | 29 | 95.86% | 95.86% | 4.14% | 44.67 µV |
| Bandpass-only optimisation (`none`) | 700 | 698 | 0 *(unflagged)* | 2 | 99.71% | 99.71% | 0.29% | **30.12 µV** |
| Initial 3-tier QC (`fixed 500 µV` + unipolar MAD) | 700 | 408 | 287 | 5 | 58.29% | 99.29% | 0.71% | 30.12 µV |
| Refined QC (morphology + linear RMS + pop/ringing) | 700 | 550 | 145 | 5 | 78.57% | 99.29% | 0.71% | 30.12 µV |
| **Final `EOG_PREPROCESSING_V1.0` (plateau-aware)** | **700** | **549** | **142** | **9** | **78.43%** | **98.71%** | **1.29%** | **30.12 µV** |

- **Baseline optimisation:** Fixed 1 s pre-cue median rejected 113 clean trials due to normal blinks inside `[-4, -3) s`. Adaptive clean-rest recovered +90 trials (`95.86%`). Bandpass-only achieved the lowest residual `|epoch median|` (`30.12 µV` vs. `44.67 µV`) with identical AC PSD (`ratio = 1.000`).
- **Blink methodology (`k = 4.0`):** `k = 3→6` sweeps showed raising `k` to 6 cuts blink occupancy `12.98% → 5.62%` (missing >50% of real blinks). `sub23` candidates are `78.9–80.5%` positive (median width `0.111–0.117 s`); `sub12` is `99.7%` positive (`threshold = 644.5 µV`). Waveforms remain untouched.
- **Artifact detection:** Fixing `plateau_max_deriv_uv_s` from `200 → 500 µV/s` (above 1 `int16` LSB at 2500 Hz = `280 µV/s`) detected **all 10** flat-topped `+3,277 µV` ceiling runs in `sub12 hEOG_L` (catching **6** plateau-affected trials, moving **4 additional** trials to `FAIL` with `0` false positives in `sub23`).

## 11–13. Quality Control Criteria

- **`FAIL` (`9/700 = 1.29%`):** Incomplete epoch, touches `12.081 s` filter edge guard (`2`), non-finite/flatline, **`CEILING_PLATEAU_ARTIFACT` (`6`)**, or **`SEVERE_ELECTRODE_POP` (`3`)** (2 `sub12` trials carry both plateau + pop).
- **`REVIEW` (`142/700 = 20.29%`):** Non-catastrophic derivative spike (`2`), `±1.755 s` ringing (`3`), linear moving-RMS burst (`89`), ambiguous `>500 µV` non-blink event (`85`), `>1000 µV` (`3`), baseline instability `>100 µV/s` (`25`), or HF noise `>5%` (`2`).
- **`PASS` (`549/700 = 78.43%`):** Meets every technical integrity check; `46` smooth physiological `>500 µV` blinks/saccades are transparently marked `promoted_physiological_pass=True`.

## 14. Final Numerical Results (`reports/final_eog_v1/final_recording_summary.csv`)

| Recording | Total | `PASS` | `REVIEW` | `FAIL` | Strict `PASS` % | Non-Rejected % | Plateau Runs | Deriv Hits | Runtime | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sub23_ses1_reaching_realMove` | 300 | 249 | 51 | 0 | 83.00% | 100.00% | 0 | 0 | 5.23 s | PASS (`0.0 µV`) |
| `sub23_ses1_multigrasp_realMove` | 150 | 123 | 26 | 1 | 82.00% | 99.33% | 0 | 0 | 2.55 s | PASS (`0.0 µV`) |
| `sub23_ses1_twist_realMove` | 100 | 92 | 7 | 1 | 92.00% | 99.00% | 0 | 0 | 1.75 s | PASS (`0.0 µV`) |
| `sub12_ses1_multigrasp_realMove` | 150 | 85 | 58 | 7 | 56.67% | 95.33% | **10** | **5 trials** | 3.35 s | PASS (`0.0 µV`) |
| **Total** | **700** | **549** | **142** | **9** | **78.43%** | **98.71%** | **10** | **5 trials** | **15.33 s** | **4/4 PASS** |

## 15. Computational Performance & 16. Verification

- **End-to-end runtime:** **15.33 s** across all 4 recordings (1.75–5.23 s each, incl. artifact scanning & 300 DPI plotting).
- **Automated tests:** `python -m pytest -q` → **`43 passed in 19.74s`**.
- **Standalone raw reconstruction:** **`max_abs_err = 0.0 µV`** across all 4 recordings (`PASS`).

## 17. Final Output Dimensions & Structure

Under `outputs/final_eog_v1/<recording_id>/`: `epochs.npz` (`X_uv` float32 `(N, 2, 1000)`, `blink_mask`, `artifact_mask`, `plateau_mask`, `ringing_mask`, `valid`, `is_pass`, `review`, `qc_tier`, `trial_uid`, `task_qualified_label`, `onset_250`, `exec_start_s`, `fs_hz`), `trials.csv`, and `metadata.json`. All 700 trial records preserved.

## 18. Limitations

1. Physical units (`µV`) rely on BBCI convention + physiological amplitude corroboration (no explicit unit string in `.mat`/`info.json`).
2. No manual ground-truth blink or artifact annotations exist; detection precision/recall/accuracy are not claimed.
3. No explicit visual-cue trigger exists in `markers.csv`.
4. Offline zero-phase filtering (`sosfiltfilt`) uses future samples (not causal real-time).
5. Partial study coverage (4 / 225 subject-session-task recordings) and no EEG/EMG trial table yet for cross-modal alignment.

## 19. Conclusion

**`EOG_PREPROCESSING_V1.0` is finalised, verified, and frozen** for the four available real motor execution recordings. Every original waveform and trial identifier is preserved, all 10 `sub12` flat-topped `+3,277 µV` ceiling plateaus and 5 electrode-pop trials are detected with zero false alarms on `sub23`, and all 43 automated tests plus independent raw-to-export checks pass (`max_abs_err = 0.0 µV`).
