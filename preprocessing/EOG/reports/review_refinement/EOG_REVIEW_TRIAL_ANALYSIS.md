# EOG_REVIEW_TRIAL_ANALYSIS.md — Deep Analysis of All 287 Previously Flagged `REVIEW` Trials

**Dataset:** 4 real Jeong et al. (2020) `ME` recordings (`700` total trials; **previous QC:** `408 PASS`, `287 REVIEW`, `5 FAIL`).  
**Honesty note:** No manual ground-truth blink/artifact annotations exist, so physiological detection accuracy (precision/recall) is **not** claimed. All categories below are objective, reproducible morphological and technical metrics.

## 1. Overlapping Breakdown of All 287 Previous `REVIEW` Trials (`review_reason_breakdown.csv`)

| Category | Count (`/ 287`) | % of `REVIEW` | `sub23` (3 recs) | `sub12` (multigrasp) |
|---|---:|---:|---:|---:|
| **`normal_blinks`** (positive VEOG peak in blink mask, 0.06–0.45 s, no pop) | **180** | **62.72%** | 152 | 28 |
| **`excessive_amplitude`** (`max\|X_uv\| > 500 µV`) | **136** | **47.39%** | 72 | 64 |
| **`large_physiological_eye_movements`** (`>500 µV`, smooth deriv `<30k µV/s`, low HF, no pop/ringing) | **126** | **43.90%** | 69 | 57 |
| **`possible_saccades`** (HEOG or negative VEOG `>200 µV`, continuous deriv) | **86** | **29.97%** | 66 | 20 |
| **`baseline_instability`** (`\|slope\| > 50 µV/s`) | **57** | **19.86%** | 4 | **53** |
| **`electrode_pops`** (native 2500 Hz deriv spike or `±1.755 s` ringing) | **3** | **1.05%** | 1 | 2 |
| **`signal_discontinuities`** (raw `\|dx/dt\| ≥ 50,000 µV/s` at 2500 Hz) | **2** | **0.70%** | 0 | 2 |
| `high_frequency_noise` (`20–30 Hz / 0.1–30 Hz > 0.05`) | 0 | 0.00% | 0 | 0 |
| `other_unidentified` | 0 | 0.00% | 0 | 0 |

*Note:* Categories overlap (e.g., a large smooth positive blink counts in both `normal_blinks`, `excessive_amplitude`, and `large_physiological_eye_movements`). **100% (287/287)** of previously flagged trials are now accounted for (`0` unidentified).

## 2. Key Insight: Why Were 287 Trials Flagged Originally?

1. **Majority were normal ocular physiology, NOT corruption:**
   - **180 / 287 (62.72%)** contain classic positive blinks (`width 0.06–0.45 s`) with completely continuous waveforms.
   - **126 / 136 (92.6%)** of the `> 500 µV` trials have smooth physiological derivatives (`< 30,000 µV/s`), low `20–30 Hz` noise (`≤ 5%`), and zero electrode pops.
   - **86 / 287 (29.97%)** resemble horizontal or downward saccades rather than hardware noise.
2. **True recording disturbances are rare and strongly concentrated in Subject 12:**
   - Only **3 / 287** previous `REVIEW` trials intersect a derivative-spike electrode pop or its `±1.755 s` ringing zone (`2` in `sub12`, `1` in `sub23` multigrasp `vEOG_U`).
   - **53 / 57 (93.0%)** baseline-instability (`|slope| > 50 µV/s`) trials belong to **`sub12`**, reflecting its loose `hEOG_L` electrode drift.
3. **Why the fixed `500 µV` threshold is imperfect:** It catches `139` trials (`19.86%` of 700), including **46** smooth physiological positive blinks/saccades (`500–1000 µV`) that pass every single technical continuity, spectral, and slope check. Conversely, `sub12`'s elevated variance causes **per-subject / per-channel** MAD thresholds (`644–2,292 µV`) to **under-flag** `sub12` (`10–18` trials) while **over-flagging** clean `sub23` recordings (`213–436` trials!).

## 3. Adaptive Detector Notes & Honest Limitations

- **`deriv_spike_50k` (native `2500 Hz`):** Best **specificity** for genuine discontinuities — flagged **`5` trials total (`0.71%`)**, all **`5` in `sub12`**, **`0` false alarms on `sub23`**.
- **`moving_rms_mad_k8` (linear 1 s RMS):** Vastly superior to `log10(var)` (`95` flagged vs `0` flagged), catching **19** previously missed `PASS` trials with localized RMS bursts.
- **`ceiling_plateau` limitation:** Returned `0` flagged trials because it compared amplitude against `np.max(x)` (`3,669 µV`) within `1%`, whereas `sub12 hEOG_L`'s two flat-topped plateaus at `min 17.1–17.2` and `min 18.3–18.4` sat around `+3,300 µV`. Future revisions should detect local near-zero derivative (`|dx/dt| < ε` at `|x| > 2000 µV`) rather than proximity to global peak.
