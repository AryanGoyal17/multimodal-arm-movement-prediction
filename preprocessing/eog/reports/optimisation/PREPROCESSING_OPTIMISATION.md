# PREPROCESSING_OPTIMISATION.md — Baseline & Blink Sensitivity Analysis

> **Status:** Experimental study completed on all 4 real `ME` recordings (**700 total trials**).  
> **`baseline_v1` (`configs/eog.yaml`, `outputs/real_batch_run/`, `reports/real/`) is preserved 100% untouched** (`config_hash = 4427f1a0e8feb6755152ee064868325006757076dcd9f629545c9defc150f66e`).  
> All raw `signal.npy` SHA-256 checksums verified **identical** after experiments.

## 1. Baseline Correction Comparison (Fixed `k = 4.0`, `min_clean_fraction = 0.80`)

Evaluated on a **common set of evaluable trials** (`258` reaching, `95` sub23 multigrasp, `49` sub23 twist, `125` sub12 multigrasp = **527 common trials**):

| Baseline Strategy | Valid / 700 | Retention (%) | Blink-Base Rejects | Mean Offset STD H/V (µV) | Mean `\|Epoch Median\|` (µV) | Mean RMS Shift vs `none` (µV) | PSD Ratio (0.1–30 Hz) | Compute (s) | Overall Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none` (0.1–30 Hz bandpass only)** | **698** | **99.71%** | **0** | `0.00 / 0.00` | **`30.37`** | `0.00` | `1.000` | `1.81` | **#1 (Signal Quality & Retention)** |
| **`adaptive_clean_rest_1.0s`** | **671** | **95.86%** | **23** | `59.66 / 48.64` | `43.50` | `57.59` | `1.000` | `1.77` | **#2 (#1 if explicit rest baseline required)** |
| `med_0.5s` | 635 | 90.71% | 59 | `82.72 / 49.08` | `46.75` | `70.50` | `1.000` | `1.75` | #3 (noisier offset variance) |
| `med_1.0s_v1` *(current `baseline_v1`)* | 581 | 83.00% | 113 | `59.66 / 48.64` | `43.50` | `57.59` | `1.000` | `1.88` | #4 |
| `med_1.5s` | 576 | 82.29% | 118 | `49.31 / 43.75` | `41.14` | `48.63` | `1.000` | `1.78` | #5 (lowest retention) |

*Note:* `residual_slope_uv_s` is strictly identical across all 5 strategies per recording (`4.876` reaching, `3.828` sub23 multigrasp, `3.877` twist, `50.315` sub12) because subtracting a constant offset never alters slope or AC Welch PSD.

## 2. Per-Recording Retention: `baseline_v1` vs `adaptive_clean_rest_1.0s` vs `none`

| Recording | `med_1.0s_v1` (`baseline_v1`) | `adaptive_clean_rest_1.0s` (`k=4, 80%`) | Gain vs `v1` | `none` (BP only) |
|---|---:|---:|---:|---:|
| `sub23_ses1_reaching_realMove` (300) | 273 (91.0%) | **297 (99.0%)** | **+24** | **300 (100.0%)** |
| `sub23_ses1_multigrasp_realMove` (150) | 118 (78.7%) | **133 (88.7%)** | **+15** | **149 (99.3%)** |
| **`sub23_ses1_twist_realMove` (100)** | 60 (60.0%) | **93 (93.0%)** | **+33** | **99 (99.0%)** |
| `sub12_ses1_multigrasp_realMove` (150) | 130 (86.7%) | **148 (98.7%)** | **+18** | **150 (100.0%)** |
| **Total (700)** | **581 (83.00%)** | **671 (95.86%)** | **+90 (+12.86 pp)** | **698 (99.71%)** |

## 3. Blink Detection Threshold (`k`) × Clean Fraction Grid

| `k` | Mean Blink Occ. (%) | `med_1.0s_v1` (`60% / 70% / 80%`) | `adaptive_clean_rest_1.0s` (`60% / 70% / 80%`) |
|---:|---:|---:|---:|
| `3.0` | `17.67%` | `652 / 632 / 548` | `692 / 683 / 650` |
| **`4.0`** | **`12.98%`** | `675 / 658 / 581` | **`694 / 693 / 671`** |
| `5.0` | `9.14%` | `680 / 671 / 612` | `694 / 694 / 683` |
| `6.0` | `5.62%` | `685 / 679 / 632` | `694 / 694 / 689` |

- **Do NOT raise `k` to 5 or 6:** Increasing `k` from `4.0 → 6.0` slashes detected blink occupancy from **`12.98% → 5.62%`** — missing **more than half of real blinks** just to inflate retention.
- **Vertical eye-movement check (`sub23_ses1_reaching_realMove`, `k = 4.0`):** Overall `2,044` candidates are **`80.5%` positive** (`n=1,646`, blink-like) and **`19.5%` negative** (`n=398`, possible downward saccade or blink rebound undershoot). Positive/negative ratio is nearly identical between **`reaching::Up` (`88 / 31`)** and **`reaching::Down` (`92 / 27`)**, showing most candidates are genuine unipolar positive blinks rather than direction-locked vertical saccades.

## 4. Recommended Final Preprocessing Configuration (Pending Your Approval)

Saved separately as [recommended_eog_config.yaml](recommended_eog_config.yaml) — `configs/eog.yaml` is **not** overwritten.

- **If your supervisor requires an explicit resting baseline reference:** Use **`adaptive_clean_rest_1.0s`** with **`k = 4.0`** and **`min_clean_fraction = 0.80`** (**`671/700 = 95.86%`**, **+90 recovered trials**, **identical offset variance/quality on common trials**, zero threshold relaxation, never touches instruction/movement).
- **If pure signal quality after 0.1–30 Hz high-pass filtering is preferred:** Use **`none`** (**`698/700 = 99.71%`**, **lowest residual `|epoch median|` = `30.37 µV`**, zero injected pre-cue offset variance, only 2 guard-edge trials rejected).

## 5. Plain-Language Answers

1. **What caused excessive trial rejection?** Almost entirely **113 blink-contaminated fixed 1-second pre-cue windows** (especially in `sub23 twist`: 38/100 trials), where a normal blink happened to land inside the rigid `[-4, -3) s` slot — **not** because the 4-second movement epoch itself was bad! Only 2/700 trials hit the 12.081 s filter guard, and 4/700 (trial 0 of each file) lacked a preceding `Rest` marker.
2. **Which technique performed best and why?** **`adaptive_clean_rest_1.0s` (`k=4.0`, `clean ≥ 80%`)** recovers **+90 trials** without weakening blink detection or touching instruction/movement intervals. Meanwhile, **`none` (bandpass-only)** actually achieved the **lowest residual epoch offset (`30.37 µV` vs `43.50 µV`)** because the `0.1 Hz` high-pass filter already removes DC drift, whereas subtracting a 1-second resting median adds that window's random fluctuation to the entire 4-second epoch.
3. **How many additional usable trials were recovered?** **`+90`** trials with `adaptive_clean_rest_1.0s` (`581 → 671 / 700`, including **`+33`** on `sub23 twist`, raising it from `60% → 93%`), or **`+117`** trials with `none` (`581 → 698 / 700`).
4. **Did signal quality improve or deteriorate?** Between `baseline_v1` and `adaptive_clean_rest_1.0s`, signal quality on common evaluable trials is **identical** (`r = 0.977/0.982` reaching, PSD ratio = `1.000`). Switching to `none` **improves** residual offset (`43.50 → 30.37 µV`).
5. **What problems remain unresolved?** (a) No explicit visual-cue trigger exists in `markers.csv` (provisional `exec − 3.0 s` remains an assumption, particularly for `multigrasp`/`twist` where `Rest → MOVE ≈ 6.04 s`); (b) ~19.5% of blink candidates are negative VEOG peaks (possibly downward saccades/rebounds); (c) `sub12` has a transient `hEOG_L` electrode-pop artifact (58 jumps > 500 µV/10 ms, peaking at min 15–20); (d) no EEG trial table (`--trial-root`) is available yet for cross-modal clock verification.

## 6. Comparative 300 DPI Figures

- [01_baseline_retention_comparison.png](../figures/optimisation/01_baseline_retention_comparison.png)
- [02_baseline_signal_quality_common_set.png](../figures/optimisation/02_baseline_signal_quality_common_set.png)
- [03_blink_threshold_heatmap.png](../figures/optimisation/03_blink_threshold_heatmap.png)
- [04_blink_morphology_up_vs_down.png](../figures/optimisation/04_blink_morphology_up_vs_down.png)
- [05_subject12_forensics.png](../figures/optimisation/05_subject12_forensics.png)
- [06_baseline_v1_vs_recommended.png](../figures/optimisation/06_baseline_v1_vs_recommended.png)
