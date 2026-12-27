# EOG_QUALITY_OPTIMISATION.md — Refined QC Comparison & Final Assessment

**Working directory:** `/Users/shreyakhosla/Desktop/study stuff/exo/EOG_Project/preprocessing/eog`  
**Scope:** 4 real Jeong et al. (2020) `ME` recordings (**700 total trials**). All previous outputs preserved untouched.  
**Automated tests:** `python -m pytest -q` → **`43 passed in 21.52s`** (40 existing + 3 new in `tests/test_qc_refinement.py`).  
**Raw integrity:** All 4 `signal.npy` SHA-256 checksums verified matching `info.json`.

## 1. Previous QC vs Refined QC Comparison Table

| Metric | Previous QC (`final_validation`) | Refined QC (`review_refinement`) |
|---|---:|---:|
| **Total trials** | 700 | **700** |
| **`PASS` count (%)** | 408 (58.29%) | **550 (78.57%)** |
| **`REVIEW` count (%)** | 287 (41.00%) | **145 (20.71%)** |
| **`FAIL` count (%)** | 5 (0.71%) | **5 (0.71%)** |
| **Promoted `REVIEW → PASS`** | — | **161** *(115 unipolar-MAD-only + 46 smooth physiological `>500 µV`)* |
| **Demoted `PASS → REVIEW` (newly caught!)** | — | **19** *(moving-RMS burst / slope / HF noise)* |
| **Moved `REVIEW → FAIL`** | — | **0** |
| **Electrode-pop / discontinuity trials (`2500 Hz`)** | 5 (`sub12`: 5) | **5 (`sub12`: 5)** |
| **Waveform modification / interpolation** | None (unscaled µV) | **None (unscaled µV preserved 100%)** |
| **Total compute time (4 recordings)** | 8.40 s | **14.77 s** *(incl. native 2500 Hz derivative & morphology scans)* |

## 2. Complete QC Transition Matrix (`qc_transition_matrix.csv`)

| Previous \ Refined | `FAIL` | `PASS` | `REVIEW` | Total |
|---|---:|---:|---:|---:|
| **`FAIL`** | **5** | 0 | 0 | 5 |
| **`PASS`** | 0 | **389** | **19** | 408 |
| **`REVIEW`** | 0 | **161** | **126** | 287 |
| **Total** | **5** | **550** | **145** | **700** |

## 3. Adaptive Artifact Detection Comparison (`adaptive_threshold_comparison.csv`)

| Detector | Scope | Threshold | Flagged (`/ 700`) | `sub23` (`n=550`) | `sub12` (`n=150`) |
|---|---|---:|---:|---:|---:|
| **`deriv_spike_50k`** | Native 2500 Hz discontinuity | `50,000 µV/s` | **5 (0.71%)** | **0** | **5** |
| **`moving_rms_mad_k8`** | Per-channel linear 1 s RMS | per-channel | **95 (13.57%)** | 57 | 38 |
| `fixed_500uv` | Global fixed | `500 µV` | 139 (19.86%) | 72 | 67 |
| `global_mad_k8` | Global robust | `627.5 µV` | 204 (29.14%) | 119 | 85 |
| `channel_adaptive_mad_k8` | Per-channel unipolar | per-channel | 223 (31.86%) | 213 | 10 |
| `global_iqr_3x` | Global IQR fence | `440.0 µV` | 381 (54.43%) | 271 | 110 |
| `subject_adaptive_mad_k6` | Per-subject robust | `346.5 µV` (`sub23`) | 454 (64.86%) | 436 | 18 |
| `moving_logvar_mad_k8` | Per-channel log var | per-channel | 0 (0.00%) | 0 | 0 |
| `ceiling_plateau` | Near-global-max `≥0.25 s` | `2000 µV` *(±1% of max)* | 0 (0.00%) | 0 | 0 |

## 4. Per-Recording & Per-Class Refined QC

| Recording | `PASS` | `REVIEW` | `FAIL` | Total |
|---|---:|---:|---:|---:|
| `sub23_ses1_reaching_realMove` | **249 (83.0%)** | 51 | 0 | 300 |
| `sub23_ses1_multigrasp_realMove` | **123 (82.0%)** | 26 | 1 | 150 |
| `sub23_ses1_twist_realMove` | **92 (92.0%)** | 7 | 1 | 100 |
| `sub12_ses1_multigrasp_realMove` | **86 (57.3%)** | 61 | 3 | 150 |
| **Total** | **550 (78.57%)** | **145 (20.71%)** | **5 (0.71%)** | **700** |

**Refined `REVIEW` reasons (`n = 145`, overlapping):** `MOVING_RMS_BURST` (`92`), `AMBIGUOUS_LARGE_OCULAR_EVENT` (`85`), `BASELINE_INSTABILITY` (`28`), `EXCESSIVE_AMP_GT_1000UV` (`5`), `FILTER_RINGING_NEAR_POP` (`3`), `HIGH_FREQUENCY_NOISE` (`2`), `DERIVATIVE_SPIKE_ARTIFACT` (`2`).

## 5. Plain-Language Answers

1. **Why were 287 trials originally flagged?** Mostly because normal blinks (`180/287`) and smooth physiological eye movements (`126/287`) crossed the unipolar channel MAD (`223` flags) or the fixed `500 µV` threshold (`139` flags). Only `3` had true electrode-pop/ringing hits.
2. **How many appear to contain normal ocular activity?** **`161` of the `287` (`56.1%`)** passed every technical discontinuity, ringing, noise, and slope check and were objectively promoted to `PASS` (`46` of them smooth physiological `>500 µV` blinks/saccades tracked via `promoted_physiological_pass=True`). The remaining **`126`** are kept honestly in `REVIEW`.
3. **How many contain genuine recording artifacts?** **`5` severe `FAIL` trials** (`3` `sub12` severe electrode pops + `2` `12.081 s` filter-guard edge trials), plus **`2` `REVIEW` trials** with non-catastrophic derivative spikes, **`3`** within `±1.755 s` ringing proximity, and **`2`** with elevated `20–30 Hz` noise.
4. **What is the revised strict `PASS` percentage?** **`78.57%` (`550 / 700`)**, with **`20.71%` (`145 / 700`) `REVIEW`** and **`0.71%` (`5 / 700`) `FAIL`** (`99.29%` technically intact `PASS + REVIEW`).
5. **Which quality control technique performed best?** Combining **native-2500 Hz first-derivative spike detection (`50,000 µV/s`) + `±1.755 s` impulse-ringing mask + linear 1 s moving-RMS MAD (`k=8`) + objective physiological morphology** (best specificity for electrode pops while catching `19` previously missed `PASS` trials!).
6. **What limitations remain?** (a) `ceiling_plateau` should switch from global-peak tolerance to local near-zero derivative (`|dx/dt| < ε` at `|x| > 2000 µV`) to automatically flag `sub12`'s `+3,300 µV` flat-topped plateaus; (b) no manual blink/artifact ground truth exists; (c) no explicit visual-cue trigger in `markers.csv`; (d) no EEG trial tables (`--trial-root`) yet for cross-modal clock verification.
7. **Is the EOG preprocessing pipeline ready to be finalised?** **Yes for EOG preprocessing** on the full GigaDB 100788 dataset once you approve `recommended_refined_eog.yaml` and we fix the local-flatness rule in `detect_ceiling_plateaus` before batch execution across all 25 subjects × 3 sessions.

## 6. Deliverables & 300 DPI Figures

- [EOG_REVIEW_TRIAL_ANALYSIS.md](EOG_REVIEW_TRIAL_ANALYSIS.md) · [review_reason_breakdown.csv](review_reason_breakdown.csv) · [review_trials_detailed.csv](review_trials_detailed.csv) · [adaptive_threshold_comparison.csv](adaptive_threshold_comparison.csv) · [refined_trial_quality.csv](refined_trial_quality.csv) · [qc_transition_matrix.csv](qc_transition_matrix.csv) · [recommended_refined_eog.yaml](recommended_refined_eog.yaml)
- Figures: [01_review_reason_breakdown.png](../figures/review_refinement/01_review_reason_breakdown.png) · [02_adaptive_threshold_comparison.png](../figures/review_refinement/02_adaptive_threshold_comparison.png) · [03_before_after_qc_distribution.png](../figures/review_refinement/03_before_after_qc_distribution.png) · [04_representative_qc_waveforms.png](../figures/review_refinement/04_representative_qc_waveforms.png)
