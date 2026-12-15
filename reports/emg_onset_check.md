# E3-B: EMG movement onset, late_end vs normal trials (ME recordings)

Report only. Nothing in data\cache\eeg_250hz is changed. No flag is set or cleared.

## Method (fixed before computing; written 2026-12-14, before any E3 computation)

**Recordings**
- Every realMove recording that contains at least one late_end trial (late_end = cue→8 > 4.2 s, from trials.csv). The trial-table summary lists 11 such recordings.
- All their trials are used and split into late_end vs normal. The comparison is within recordings.

**Band limitation**
- The converted EMG is low-passed at about 45 Hz by the authors' causal Chebyshev II conversion filter (reports\gigadb_docs_summary.md), so only the 20–45 Hz part of the EMG is available.
- That filter is causal, so the converted EMG is already delayed relative to the markers. The delay is frequency dependent: about 18 ms at 20 Hz, 27 ms at 30 Hz, 42 ms at 35 Hz and 60–73 ms at 40–42 Hz.
- Absolute onset latencies are therefore biased late by a few tens of ms. The late_end vs normal comparison is not affected, because both groups go through identical processing.

**Signal and envelope**
- Same scaling, positions and 20–45 Hz zero-phase Butterworth band-pass as E3-A: `butter(4, [20, 45], bandpass, fs=2500)` with `sosfiltfilt`, applied to the whole recording.
- Envelope e(t) = sqrt(centred moving mean of y² over 125 samples (50 ms)), computed with `scipy.ndimage.uniform_filter1d` (mode 'nearest').
- The envelope adds no delay, but its smoothing can move a detected onset up to about 25 ms earlier.

**Baseline (per trial and channel)**
- μ and σ (population SD) of e over [c0 − 2500, c0), i.e. cue − 1.0 to 0 s, where c0 = cue_sample_orig − 1.
- The baseline must lie inside the trial's KEPT segment; otherwise the trial is NA.
- The baseline is independent of the code-8 timing, which is the variable under study.

**Onset rule**
- Threshold θ = μ + 3σ.
- Onset is the first sample t in [c0, c0 + 10000) (cue to cue + 4.0 s) such that e > θ for **all** of [t, t + 250), i.e. sustained for 100 ms.
- Onset latency = (t − c0)/2500 s. If no such t exists, the trial has no detected onset; it is counted, never imputed.

**Channel**
- **Primary:** the recording's dominant channel, which is the one of EMG_1..EMG_6 with the largest per-recording median LR in E3-A (over all valid trials of the recording).
- **Secondary:** the earliest onset over EMG_1..EMG_6.
- EMG_ref is not used for onset, for the same reason as in E3-A (treated as a reference electrode).

**Offset (secondary, descriptive)**
- On the primary channel, the first sample after the onset at which e ≤ θ for all of the next 1250 samples (500 ms), searched up to code 8 + 3.0 s.
- Reported as offset − code-8 time in s, to show whether movement ends with the code 8.

**Comparison**
- Per recording: n, detection rate and median onset for late_end and for normal trials, and the difference (late − normal).
- A two-sided Mann–Whitney U test (`scipy.stats.mannwhitneyu`) is run when both groups have at least 3 detected onsets.
- Pooled: median onset of each group and the Mann–Whitney U test over all detected trials, plus the median of the per-recording differences.
- The same is given for the offset relative to code 8.

**Quality indicator**
- The fraction of detected onsets < 0.10 s after the cue is reported: these are implausibly early, i.e. anticipation or noise. It is reported only; the rule is not changed.

**Interpretation rule (fixed beforehand)**
- If late_end onsets, measured from the cue, match normal ones (difference within ±0.1 s), the cue marker is a valid movement anchor for late_end trials, and only the code 8 is late.
- A clearly later onset (> 0.1 s) would suggest that the cue display lagged its marker in those trials.

**Outputs**
- reports\emg_onset_check.csv: one row per trial of these recordings.
- This .md: the results section below is written by tools\emg_e3_checks.py, which leaves the method text above unchanged and records its SHA-256.

<!-- RESULTS BELOW: written by tools/emg_e3_checks.py; everything above this line is the pre-registered method -->

## Results (run 20261214_195628; method text above unchanged, sha256 73bd0489b5bd508223ff6cb8af35cbd4e5e089eb5dfc1a93056e1a5c59f2592e)

- Recordings: 11; trials 1850 (late_end 196, normal 1654); baseline NA 0.

| recording | dominant ch | late n / detected | normal n / detected | median onset late (s) | median onset normal (s) | late - normal (s) | MWU p | median offset-8 late (s) | median offset-8 normal (s) |
|---|---|---|---|---|---|---|---|---|---|
| sub01_ses2_multigrasp_realMove | EMG_4 | 1 / 1 | 149 / 118 | 2.773 | 0.553 | +2.220 | nan | 2.090 | -0.209 |
| sub02_ses3_multigrasp_realMove | EMG_1 | 19 / 13 | 131 / 123 | 0.992 | 0.540 | +0.452 | 0.0011 | 0.580 | 1.254 |
| sub02_ses3_reaching_realMove | EMG_4 | 5 / 3 | 295 / 277 | 0.408 | 0.799 | -0.392 | 0.181 | 1.926 | 1.374 |
| sub02_ses3_twist_realMove | EMG_6 | 30 / 25 | 70 / 59 | 0.433 | 0.357 | +0.076 | 0.422 | 0.922 | 1.128 |
| sub03_ses1_multigrasp_realMove | EMG_1 | 3 / 3 | 147 / 107 | 2.314 | 1.894 | +0.420 | 0.331 | -0.794 | 1.200 |
| sub03_ses2_multigrasp_realMove | EMG_1 | 38 / 36 | 112 / 105 | 1.096 | 0.748 | +0.347 | 2.2e-05 | 0.092 | 1.041 |
| sub08_ses1_reaching_realMove | EMG_3 | 59 / 58 | 241 / 227 | 0.659 | 0.731 | -0.072 | 0.511 | 1.822 | 1.753 |
| sub08_ses3_twist_realMove | EMG_4 | 12 / 5 | 88 / 35 | 2.317 | 1.599 | +0.718 | 0.0269 | -0.981 | -1.042 |
| sub12_ses1_multigrasp_realMove | EMG_6 | 6 / 5 | 144 / 141 | 0.709 | 0.496 | +0.213 | 0.237 | -0.019 | 0.124 |
| sub16_ses1_multigrasp_realMove | EMG_1 | 2 / 2 | 148 / 139 | 0.984 | 0.511 | +0.473 | nan | -0.658 | -0.202 |
| sub20_ses1_multigrasp_realMove | EMG_5 | 21 / 16 | 129 / 109 | 0.621 | 0.493 | +0.128 | 0.00424 | -3.086 | -1.697 |

### Pooled

- Primary (dominant channel) onset: late_end median 0.810 s (detected 167/196), normal median 0.649 s (detected 1440/1654); Mann-Whitney p = 0.00127; median of per-recording differences +0.347 s over 11 recordings.
- Percentiles 5/25/50/75/95 onset: late 0.313 / 0.523 / 0.810 / 1.245 / 2.296; normal 0.249 / 0.423 / 0.649 / 1.087 / 2.235.
- Secondary (earliest over EMG_1..6): late median 0.628 s, normal 0.443 s.
- Offset relative to code 8 (primary channel): late median 0.920 s (n 147), normal 0.849 s (n 1346); Mann-Whitney p = 0.322.
- Quality: detected onsets < 0.10 s after the cue: late 2/167, normal 11/1440.

Per-trial values: reports/emg_onset_check.csv.
