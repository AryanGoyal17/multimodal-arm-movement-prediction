# Why 142 Trials Were Marked `REVIEW` in V1.0

## 1. Exact Reconciliation with V1.0 `final_trial_quality.csv`
- **Total trials in V1.0:** 700 (`PASS`: 549, `REVIEW`: 142, `FAIL`: 9)
- **Unique `REVIEW` trials:** **142**
- **Trials with exactly 1 reason:** **90**
- **Trials with multiple overlapping reasons:** **52**

### Individual Reason Counts (Overlapping)
| Reason Code | V1.0 Trial Count |
| :--- | ---: |
| `MOVING_RMS_BURST` | 89 |
| `AMBIGUOUS_LARGE_OCULAR_EVENT` | 85 |
| `BASELINE_INSTABILITY` | 25 |
| `EXCESSIVE_AMP_GT_1000UV` | 3 |
| `FILTER_RINGING_NEAR_POP` | 3 |
| `DERIVATIVE_SPIKE_ARTIFACT` | 2 |
| `HIGH_FREQUENCY_NOISE` | 2 |

### Exact Overlapping Reason Combinations
- `MOVING_RMS_BURST`: 46
- `AMBIGUOUS_LARGE_OCULAR_EVENT`: 38
- `AMBIGUOUS_LARGE_OCULAR_EVENT;MOVING_RMS_BURST`: 28
- `AMBIGUOUS_LARGE_OCULAR_EVENT;BASELINE_INSTABILITY`: 9
- `AMBIGUOUS_LARGE_OCULAR_EVENT;BASELINE_INSTABILITY;MOVING_RMS_BURST`: 8
- `BASELINE_INSTABILITY`: 4
- `BASELINE_INSTABILITY;MOVING_RMS_BURST`: 2
- `HIGH_FREQUENCY_NOISE`: 2
- `BASELINE_INSTABILITY;EXCESSIVE_AMP_GT_1000UV;MOVING_RMS_BURST`: 1
- `EXCESSIVE_AMP_GT_1000UV;MOVING_RMS_BURST`: 1
- `AMBIGUOUS_LARGE_OCULAR_EVENT;FILTER_RINGING_NEAR_POP;MOVING_RMS_BURST`: 1
- `AMBIGUOUS_LARGE_OCULAR_EVENT;BASELINE_INSTABILITY;DERIVATIVE_SPIKE_ARTIFACT;FILTER_RINGING_NEAR_POP;MOVING_RMS_BURST`: 1
- `DERIVATIVE_SPIKE_ARTIFACT;EXCESSIVE_AMP_GT_1000UV;FILTER_RINGING_NEAR_POP;MOVING_RMS_BURST`: 1

### Per-Subject & Per-Movement Breakdown
- **By Subject:** `sub23`: 84, `sub12`: 58
- **By Task:** `multigrasp`: 84, `reaching`: 51, `twist`: 7

## 2. Why `REVIEW` Does Not Mean Corrupted Data
In V1.0, `REVIEW` is a **non-destructive caution flag**, not a rejection:
- 90 of 142 `REVIEW` trials were flagged for a single statistical threshold crossing—most commonly `MOVING_RMS_BURST` (46) or `AMBIGUOUS_LARGE_OCULAR_EVENT` (38), which often reflect **large physiological eye movements or blinks (`>500 µV`)** rather than electrode failure.
- Only 3 trials had `FILTER_RINGING_NEAR_POP` and 2 had `DERIVATIVE_SPIKE_ARTIFACT`.
- Therefore, `REVIEW` trials should **never be deleted**; downstream training can include them with awareness of ocular activity.

## 3. V1.0 vs V2.0 Quality-Label Transition Matrix (n = 700)
| V1.0 \ V2.0 | FAIL | PASS | REVIEW | Total |
| :--- | ---: | ---: | ---: | ---: |
| **FAIL** | 7 | 2 | 0 | **9** |
| **PASS** | 1 | 508 | 40 | **549** |
| **REVIEW** | 5 | 71 | 66 | **142** |
| **Total** | **13** | **581** | **106** | **700** |

In V2.0, `REVIEW` drops from 142 to **106** trials, while 71 previously `REVIEW` trials become `PASS` under causal filtering and participant-specific thresholds.
