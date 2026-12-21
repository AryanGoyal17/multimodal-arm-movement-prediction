# E3-A: EMG check of ME vs MI labels (all 450 recordings)

Report only. Nothing in data\cache\eeg_250hz (trials.csv, segments.csv, flags, condition_check) is changed. No flag is set or cleared.

## Method (fixed before computing; written 2026-12-14, before any E3 computation)

**Data**
- data\cache\emg_2500hz\subNN\<id>\signal.npy (int16, verified lossless in E2) × info.json `resolution[k]` gives µV, as float64.
- Trials come from data\cache\eeg_250hz\trials.csv: all 82,500 trials, each in its own KEPT segment.
- `cue_sample_orig` is 1-based, so the 0-based cue index is c0 = cue_sample_orig − 1.
- The trial's code 8 is the next `mrk` marker after the cue. It must have toe = 8 and lie at cue + cue_to_end_s·2500 (±1 sample); otherwise the run stops with an error.
- e0 = its pos_orig − 1.

**Band limitation (stated up front)**
- The converted EMG is already low-passed at about 45 Hz by the authors' conversion: a causal Chebyshev II filter, order 10, edges 42/49 Hz, −6 / −22 / −53 dB at 40–42 / 44–46 / 48–50 Hz; see reports\gigadb_docs_summary.md.
- So the check uses **only the 20–45 Hz part of the EMG** (in practice 20 to ~43 Hz). Most surface-EMG power (50–150 Hz) is not in these files. All amplitudes below refer to this band.
- The raw EMG was digitised at 10 µV/LSB. Assuming white quantization noise, that leaves about 0.4 µV rms in 20–45 Hz, which is a floor for rest RMS.

**Filter**
- `scipy.signal.butter(4, [20, 45], btype='bandpass', fs=2500, output='sos')`, applied with `scipy.signal.sosfiltfilt` (default odd padding) to each channel's whole continuous recording, in float64.
- The result is zero-phase, with magnitude |H|² (−6 dB at 20 and 45 Hz).

**Channels**
- EMG_1..EMG_6 are the muscle channels.
- **EMG_ref: decision.** The docs show it as a separately recorded electrode named "reference": its own amplifier channel and impedance, not subtracted from the others, no placement documented. I treat it as a reference electrode. It is **excluded from max-over-channels**, and its log-ratio and activation fraction are **reported separately**. If EMG_ref turns out to be modulated by movement, that is reported, not acted on.

**Windows** (0-based sample indices, end exclusive, fs = 2500)
- Action: [c0 + 1250, c0 + 8750), i.e. cue + 0.5 to + 3.5 s (7500 samples).
- Rest: [e0 + 1250, e0 + 7500), i.e. code 8 + 0.5 to + 3.0 s (6250 samples).
- A window must lie wholly inside the trial's KEPT segment [start_s, end_s] from segments.csv. If it does not, the trial's value is NA: never clipped, never substituted. The last trial of a segment usually loses its rest window, because End comes about 2 s after the last code 8.

**Per trial and channel**
- RMS = sqrt(mean(y²)) over the window of the band-passed signal y.
- LR_ch = log10(RMS_action / RMS_rest).
- LR_max = max of LR_ch over EMG_1..EMG_6. LR_ref = LR of EMG_ref.

**Clear activation (trial)**
- LR_max ≥ log10(2) = 0.301, i.e. action RMS at least twice rest RMS in at least one of EMG_1..EMG_6.
- The same threshold applied to LR_ref alone is reported separately.

**Per recording**
- n_trials, n_valid, median LR_max, median LR per channel (all 7), and frac_act (fraction of valid trials with clear activation).
- Median action and rest RMS (µV) per channel.

**EMG verdict per recording (fixed rule)**
- frac_act ≥ 0.5 means "movement"; frac_act < 0.5 means "no movement".
- Mismatch: a realMove recording with "no movement", or an MI recording with "movement".
- Ambiguous: 0.25 ≤ frac_act ≤ 0.75, listed whatever the label.

**Separation**
- ME and MI distributions of the per-recording median LR_max and frac_act: percentiles and a binned count table.
- AUC = P(ME value > MI value), with ties counted as ½.
- Gap = min over ME − max over MI.
- A trial-level AUC on LR_max is also given.

**Shared files**
- The EMG signals of the pairs are byte-identical (same signal_sha256):
  - sub17_ses1_twist_MI / _realMove
  - sub14_ses1_multigrasp_MI / sub14_ses1_twist_realMove
  - sub16_ses1_multigrasp_MI / sub16_ses1_twist_realMove
- Each file's trials lie in its own KEPT segment, so each file's result *is* the result for that segment.
- For sub17 ses1 twist, the two segments are reported side by side: 9.3–2032.7 s, assigned to realMove, and 2680.5–4719.3 s, assigned to MI. The report states which segment looks like movement by the fixed rule.

**MI recordings:** frac_act is listed per recording.

**Outputs**
- reports\emg_condition_check.csv: one row per recording.
- reports\emg_condition_check_trials.csv: one row per trial with the LRs.
- This .md: the results section below is written by tools\emg_e3_checks.py, which leaves the method text above unchanged and records its SHA-256.

<!-- RESULTS BELOW: written by tools/emg_e3_checks.py; everything above this line is the pre-registered method -->

## Results (run 20261214_195628, 7.7 min; method text above unchanged, sha256 29cea0cc1900e2562fe5c43349dfd56a6e7cefdfaae0750f6f66ddd0a7fdce87)

- Recordings 450 (realMove 225, MI 225); trials 82500, valid 82067; action-window NA 0, rest-window NA 433 (outside the KEPT segment); zero-RMS cases 0.

### Separation

| measure | ME percentiles 0/5/25/50/75/95/100 | MI percentiles 0/5/25/50/75/95/100 | AUC (ME>MI) | gap min(ME)-max(MI) |
|---|---|---|---|---|
| per-recording median LR_max | -0.015 / 0.030 / 0.136 / 0.221 / 0.388 / 0.697 / 0.932 | -0.034 / -0.008 / 0.012 / 0.023 / 0.036 / 0.074 / 0.413 | 0.9441 (p=1e-59) | -0.428 |
| per-recording frac_act | 0.000 / 0.000 / 0.074 / 0.303 / 0.679 / 0.966 / 1.000 | 0.000 / 0.000 / 0.000 / 0.000 / 0.013 / 0.089 / 0.747 | 0.8990 (p=8.6e-50) | -0.747 |
| trial LR_max (pooled) | -0.907 / -0.023 / 0.121 / 0.268 / 0.478 / 0.805 / 3.620 | -1.221 / -0.120 / -0.017 / 0.025 / 0.066 / 0.185 / 1.262 | 0.8690 | |

Binned per-recording median LR_max (log10 RMS ratio; 0.301 = 2x):

| bin | ME | MI |
|---|---|---|
| [-inf, 0) | 1 | 26 |
| [0, 0.1) | 37 | 190 |
| [0.1, 0.2) | 63 | 6 |
| [0.2, 0.301) | 41 | 2 |
| [0.301, 0.5) | 46 | 1 |
| [0.5, 0.75) | 31 | 0 |
| [0.75, 1) | 6 | 0 |
| [1, 1.5) | 0 | 0 |
| [1.5, inf) | 0 | 0 |

Binned per-recording frac_act:

| bin | ME | MI |
|---|---|---|
| [0.00, 0.10) | 60 | 215 |
| [0.10, 0.25) | 40 | 4 |
| [0.25, 0.50) | 42 | 5 |
| [0.50, 0.75) | 39 | 1 |
| [0.75, 0.90) | 17 | 0 |
| [0.90, 1.00] | 27 | 0 |

Per-channel median of per-recording median LR (EMG_ref reported separately, not in LR_max):

| channel | ME | MI | AUC (ME>MI) |
|---|---|---|---|
| EMG_1 | 0.152 | 0.001 | 0.9335 |
| EMG_2 | 0.135 | 0.000 | 0.9229 |
| EMG_3 | 0.148 | 0.002 | 0.9343 |
| EMG_4 | 0.132 | 0.001 | 0.9271 |
| EMG_5 | 0.099 | 0.001 | 0.8543 |
| EMG_6 | 0.098 | -0.001 | 0.8002 |
| EMG_ref | 0.137 | 0.003 | 0.9274 |

EMG_ref alone (LR_ref >= 0.301): fraction of trials, percentiles over recordings: ME 0.000 / 0.000 / 0.010 / 0.100 / 0.384 / 0.865 / 0.983; MI 0.000 / 0.000 / 0.000 / 0.000 / 0.007 / 0.023 / 0.154.
Dominant channel counts (ME): {'EMG_6': 61, 'EMG_1': 51, 'EMG_3': 40, 'EMG_4': 34, 'EMG_5': 23, 'EMG_2': 16}.
Median rest RMS (µV, 20-45 Hz) over recordings, EMG_1..6 / EMG_ref: EMG_1 15.19, EMG_2 14.42, EMG_3 14.75, EMG_4 14.62, EMG_5 15.86, EMG_6 12.27, EMG_ref 17.11.

### Recordings whose EMG does not match the label (fixed rule: frac_act >= 0.5 = movement)

| recording_id | condition | median_LR_max | frac_act | median_LR_EMG_ref | n_valid | shared_recording |
|---|---|---|---|---|---|---|
| sub01_ses1_multigrasp_realMove | realMove | 0.121 | 0.034 | 0.043 | 149 | nan |
| sub01_ses1_reaching_realMove | realMove | 0.123 | 0.124 | 0.089 | 299 | nan |
| sub01_ses1_twist_realMove | realMove | 0.076 | 0.010 | -0.000 | 99 | nan |
| sub01_ses2_multigrasp_realMove | realMove | 0.195 | 0.195 | 0.052 | 149 | nan |
| sub01_ses2_twist_realMove | realMove | 0.153 | 0.263 | 0.079 | 99 | nan |
| sub01_ses3_multigrasp_realMove | realMove | 0.221 | 0.322 | 0.106 | 149 | nan |
| sub01_ses3_twist_realMove | realMove | 0.087 | 0.051 | 0.035 | 99 | nan |
| sub02_ses1_multigrasp_realMove | realMove | 0.223 | 0.275 | 0.161 | 149 | nan |
| sub02_ses1_reaching_realMove | realMove | 0.231 | 0.358 | 0.154 | 299 | nan |
| sub02_ses1_twist_realMove | realMove | 0.224 | 0.414 | 0.097 | 99 | nan |
| sub02_ses2_multigrasp_realMove | realMove | 0.187 | 0.154 | 0.142 | 149 | nan |
| sub02_ses2_reaching_realMove | realMove | 0.232 | 0.271 | 0.205 | 299 | nan |
| sub02_ses3_multigrasp_realMove | realMove | 0.153 | 0.047 | 0.090 | 149 | nan |
| sub02_ses3_reaching_realMove | realMove | 0.171 | 0.151 | 0.137 | 299 | nan |
| sub03_ses1_multigrasp_realMove | realMove | 0.231 | 0.403 | 0.053 | 149 | nan |
| sub03_ses1_reaching_realMove | realMove | 0.106 | 0.040 | 0.074 | 299 | nan |
| sub03_ses1_twist_realMove | realMove | 0.166 | 0.111 | 0.146 | 99 | nan |
| sub03_ses2_multigrasp_realMove | realMove | 0.164 | 0.148 | 0.077 | 149 | nan |
| sub03_ses2_reaching_realMove | realMove | 0.180 | 0.154 | 0.128 | 299 | nan |
| sub03_ses2_twist_realMove | realMove | 0.113 | 0.040 | 0.079 | 99 | nan |
| sub03_ses3_multigrasp_realMove | realMove | 0.155 | 0.121 | 0.105 | 149 | nan |
| sub03_ses3_reaching_realMove | realMove | 0.199 | 0.181 | 0.151 | 299 | nan |
| sub03_ses3_twist_realMove | realMove | 0.077 | 0.061 | 0.027 | 99 | nan |
| sub04_ses1_multigrasp_realMove | realMove | 0.117 | 0.040 | 0.070 | 149 | nan |
| sub04_ses1_reaching_realMove | realMove | 0.197 | 0.181 | 0.140 | 299 | nan |
| sub04_ses1_twist_realMove | realMove | 0.015 | 0.020 | -0.066 | 99 | nan |
| sub04_ses2_multigrasp_realMove | realMove | 0.141 | 0.047 | 0.113 | 149 | nan |
| sub04_ses2_reaching_realMove | realMove | 0.170 | 0.154 | 0.140 | 299 | nan |
| sub04_ses2_twist_realMove | realMove | 0.002 | 0.000 | -0.043 | 99 | nan |
| sub04_ses3_multigrasp_realMove | realMove | 0.187 | 0.087 | 0.033 | 149 | nan |
| sub04_ses3_reaching_realMove | realMove | 0.209 | 0.201 | 0.080 | 299 | nan |
| sub04_ses3_twist_realMove | realMove | -0.015 | 0.000 | -0.032 | 99 | nan |
| sub05_ses1_multigrasp_realMove | realMove | 0.091 | 0.034 | 0.063 | 149 | nan |
| sub05_ses1_reaching_realMove | realMove | 0.063 | 0.104 | 0.023 | 299 | nan |
| sub05_ses1_twist_realMove | realMove | 0.065 | 0.051 | 0.051 | 99 | nan |
| sub05_ses2_multigrasp_realMove | realMove | 0.136 | 0.013 | 0.073 | 149 | nan |
| sub05_ses2_reaching_realMove | realMove | 0.159 | 0.207 | 0.094 | 299 | nan |
| sub05_ses2_twist_realMove | realMove | 0.119 | 0.172 | 0.119 | 99 | nan |
| sub05_ses3_multigrasp_realMove | realMove | 0.139 | 0.060 | 0.098 | 149 | nan |
| sub05_ses3_reaching_realMove | realMove | 0.108 | 0.097 | 0.079 | 299 | nan |
| sub05_ses3_twist_realMove | realMove | 0.192 | 0.384 | 0.170 | 99 | nan |
| sub06_ses1_multigrasp_realMove | realMove | 0.188 | 0.121 | 0.062 | 149 | nan |
| sub06_ses1_twist_realMove | realMove | 0.091 | 0.111 | -0.012 | 99 | nan |
| sub06_ses2_multigrasp_realMove | realMove | 0.153 | 0.107 | 0.059 | 149 | nan |
| sub06_ses2_twist_MI | MI | 0.413 | 0.747 | 0.080 | 99 | nan |
| sub06_ses3_multigrasp_realMove | realMove | 0.193 | 0.141 | 0.216 | 149 | nan |
| sub06_ses3_twist_realMove | realMove | 0.053 | 0.040 | -0.034 | 99 | nan |
| sub07_ses1_multigrasp_realMove | realMove | 0.204 | 0.087 | 0.168 | 149 | nan |
| sub07_ses1_reaching_realMove | realMove | 0.204 | 0.268 | 0.154 | 299 | nan |
| sub07_ses1_twist_realMove | realMove | 0.051 | 0.000 | 0.026 | 99 | nan |
| sub07_ses2_multigrasp_realMove | realMove | 0.150 | 0.027 | 0.115 | 149 | nan |
| sub07_ses2_reaching_realMove | realMove | 0.131 | 0.154 | 0.091 | 299 | nan |
| sub07_ses2_twist_realMove | realMove | 0.018 | 0.000 | 0.023 | 99 | nan |
| sub07_ses3_multigrasp_realMove | realMove | 0.164 | 0.114 | 0.106 | 149 | nan |
| sub07_ses3_reaching_realMove | realMove | 0.210 | 0.261 | 0.152 | 299 | nan |
| sub07_ses3_twist_realMove | realMove | 0.047 | 0.000 | 0.029 | 99 | nan |
| sub08_ses1_multigrasp_realMove | realMove | 0.104 | 0.027 | 0.074 | 149 | nan |
| sub08_ses1_reaching_realMove | realMove | 0.153 | 0.137 | 0.079 | 299 | nan |
| sub08_ses1_twist_realMove | realMove | 0.081 | 0.010 | 0.058 | 99 | nan |
| sub08_ses2_multigrasp_realMove | realMove | 0.163 | 0.054 | 0.186 | 149 | nan |
| sub08_ses2_reaching_realMove | realMove | 0.183 | 0.221 | 0.156 | 299 | nan |
| sub08_ses2_twist_realMove | realMove | 0.146 | 0.051 | 0.134 | 99 | nan |
| sub08_ses3_multigrasp_realMove | realMove | 0.106 | 0.013 | 0.081 | 149 | nan |
| sub08_ses3_reaching_realMove | realMove | 0.222 | 0.298 | 0.178 | 299 | nan |
| sub08_ses3_twist_realMove | realMove | 0.110 | 0.030 | 0.062 | 99 | nan |
| sub09_ses1_multigrasp_realMove | realMove | 0.231 | 0.322 | 0.122 | 149 | nan |
| sub09_ses1_reaching_realMove | realMove | 0.020 | 0.007 | -0.003 | 299 | nan |
| sub09_ses1_twist_realMove | realMove | 0.055 | 0.010 | 0.016 | 99 | nan |
| sub09_ses2_reaching_realMove | realMove | 0.225 | 0.391 | 0.042 | 299 | nan |
| sub09_ses3_multigrasp_realMove | realMove | 0.289 | 0.463 | 0.177 | 149 | nan |
| sub09_ses3_reaching_realMove | realMove | 0.221 | 0.401 | 0.154 | 299 | nan |
| sub09_ses3_twist_realMove | realMove | 0.297 | 0.485 | 0.328 | 99 | nan |
| sub10_ses1_twist_realMove | realMove | 0.175 | 0.330 | 0.094 | 100 | nan |
| sub11_ses1_multigrasp_realMove | realMove | 0.159 | 0.027 | 0.108 | 149 | nan |
| sub11_ses1_twist_realMove | realMove | 0.154 | 0.030 | 0.029 | 99 | nan |
| sub11_ses2_multigrasp_realMove | realMove | 0.176 | 0.074 | 0.131 | 149 | nan |
| sub11_ses2_twist_realMove | realMove | 0.206 | 0.141 | 0.084 | 99 | nan |
| sub11_ses3_multigrasp_realMove | realMove | 0.140 | 0.000 | 0.137 | 149 | nan |
| sub11_ses3_twist_realMove | realMove | 0.219 | 0.283 | 0.110 | 99 | nan |
| sub12_ses1_twist_realMove | realMove | 0.030 | 0.000 | 0.010 | 100 | nan |
| sub12_ses2_twist_realMove | realMove | 0.015 | 0.000 | 0.034 | 99 | nan |
| sub12_ses3_twist_realMove | realMove | 0.115 | 0.051 | 0.009 | 99 | nan |
| sub13_ses1_multigrasp_realMove | realMove | 0.279 | 0.409 | 0.109 | 149 | nan |
| sub14_ses1_twist_realMove | realMove | 0.094 | 0.190 | 0.068 | 100 | sub14_ses1_multigrasp_MI |
| sub14_ses2_multigrasp_realMove | realMove | 0.218 | 0.356 | 0.045 | 149 | nan |
| sub14_ses2_twist_realMove | realMove | 0.104 | 0.010 | 0.060 | 99 | nan |
| sub14_ses3_reaching_realMove | realMove | 0.287 | 0.441 | 0.066 | 299 | nan |
| sub14_ses3_twist_realMove | realMove | 0.044 | 0.000 | 0.031 | 99 | nan |
| sub15_ses1_multigrasp_realMove | realMove | 0.114 | 0.007 | 0.060 | 149 | nan |
| sub15_ses1_reaching_realMove | realMove | 0.271 | 0.418 | 0.143 | 299 | nan |
| sub15_ses1_twist_realMove | realMove | 0.017 | 0.000 | 0.013 | 99 | nan |
| sub15_ses2_multigrasp_realMove | realMove | 0.075 | 0.013 | -0.001 | 149 | nan |
| sub15_ses2_reaching_realMove | realMove | 0.278 | 0.391 | 0.012 | 299 | nan |
| sub15_ses2_twist_realMove | realMove | 0.024 | 0.000 | -0.018 | 99 | nan |
| sub15_ses3_multigrasp_realMove | realMove | 0.198 | 0.315 | 0.055 | 149 | nan |
| sub15_ses3_twist_realMove | realMove | 0.038 | 0.000 | 0.022 | 99 | nan |
| sub16_ses1_twist_realMove | realMove | 0.183 | 0.190 | 0.124 | 100 | sub16_ses1_multigrasp_MI |
| sub16_ses2_twist_realMove | realMove | 0.178 | 0.222 | 0.146 | 99 | nan |
| sub16_ses3_twist_realMove | realMove | 0.205 | 0.273 | 0.228 | 99 | nan |
| sub17_ses1_multigrasp_realMove | realMove | 0.155 | 0.173 | 0.040 | 150 | nan |
| sub17_ses1_reaching_realMove | realMove | 0.182 | 0.281 | -0.018 | 299 | nan |
| sub17_ses2_multigrasp_realMove | realMove | 0.213 | 0.201 | 0.132 | 149 | nan |
| sub17_ses2_reaching_realMove | realMove | 0.227 | 0.318 | 0.164 | 299 | nan |
| sub17_ses3_multigrasp_realMove | realMove | 0.257 | 0.302 | 0.128 | 149 | nan |
| sub17_ses3_reaching_realMove | realMove | 0.175 | 0.221 | 0.047 | 299 | nan |
| sub18_ses1_twist_realMove | realMove | 0.073 | 0.020 | 0.045 | 100 | nan |
| sub18_ses2_twist_realMove | realMove | 0.070 | 0.020 | 0.051 | 99 | nan |
| sub18_ses3_multigrasp_realMove | realMove | 0.192 | 0.148 | 0.089 | 149 | nan |
| sub18_ses3_twist_realMove | realMove | 0.110 | 0.061 | 0.098 | 99 | nan |
| sub19_ses1_multigrasp_realMove | realMove | 0.214 | 0.248 | 0.145 | 149 | nan |
| sub19_ses1_twist_realMove | realMove | 0.088 | 0.000 | 0.055 | 99 | nan |
| sub19_ses2_reaching_realMove | realMove | 0.276 | 0.462 | 0.094 | 299 | nan |
| sub19_ses2_twist_realMove | realMove | 0.099 | 0.010 | 0.085 | 99 | nan |
| sub19_ses3_twist_realMove | realMove | 0.170 | 0.030 | 0.127 | 99 | nan |
| sub20_ses1_multigrasp_realMove | realMove | 0.167 | 0.121 | 0.092 | 149 | nan |
| sub20_ses1_twist_realMove | realMove | 0.092 | 0.101 | 0.003 | 99 | nan |
| sub20_ses2_multigrasp_realMove | realMove | 0.176 | 0.128 | 0.086 | 149 | nan |
| sub20_ses2_reaching_realMove | realMove | 0.246 | 0.368 | 0.210 | 299 | nan |
| sub20_ses2_twist_realMove | realMove | 0.031 | 0.040 | 0.010 | 99 | nan |
| sub20_ses3_multigrasp_realMove | realMove | 0.160 | 0.101 | 0.147 | 149 | nan |
| sub20_ses3_reaching_realMove | realMove | 0.279 | 0.438 | 0.230 | 299 | nan |
| sub20_ses3_twist_realMove | realMove | 0.046 | 0.000 | 0.064 | 99 | nan |
| sub21_ses1_twist_realMove | realMove | 0.018 | 0.000 | 0.006 | 99 | nan |
| sub21_ses2_twist_realMove | realMove | 0.009 | 0.000 | -0.022 | 99 | nan |
| sub21_ses3_twist_realMove | realMove | 0.063 | 0.010 | 0.048 | 99 | nan |
| sub22_ses1_multigrasp_realMove | realMove | 0.253 | 0.396 | 0.193 | 149 | nan |
| sub22_ses1_reaching_realMove | realMove | 0.298 | 0.495 | 0.257 | 299 | nan |
| sub22_ses1_twist_realMove | realMove | 0.001 | 0.000 | -0.005 | 99 | nan |
| sub22_ses2_twist_realMove | realMove | 0.062 | 0.000 | 0.056 | 99 | nan |
| sub22_ses3_twist_realMove | realMove | 0.039 | 0.000 | 0.023 | 99 | nan |
| sub23_ses1_multigrasp_realMove | realMove | 0.100 | 0.134 | 0.275 | 149 | nan |
| sub23_ses1_reaching_realMove | realMove | 0.235 | 0.395 | 0.244 | 299 | nan |
| sub23_ses1_twist_realMove | realMove | 0.110 | 0.141 | 0.145 | 99 | nan |
| sub23_ses2_multigrasp_realMove | realMove | 0.175 | 0.168 | 0.147 | 149 | nan |
| sub23_ses2_reaching_realMove | realMove | 0.267 | 0.425 | 0.200 | 299 | nan |
| sub23_ses2_twist_realMove | realMove | 0.111 | 0.101 | 0.054 | 99 | nan |
| sub23_ses3_multigrasp_realMove | realMove | 0.216 | 0.322 | 0.139 | 149 | nan |
| sub23_ses3_reaching_realMove | realMove | 0.290 | 0.465 | 0.242 | 299 | nan |
| sub23_ses3_twist_realMove | realMove | 0.229 | 0.273 | 0.078 | 99 | nan |
| sub24_ses1_twist_realMove | realMove | 0.231 | 0.273 | 0.171 | 99 | nan |
| sub25_ses1_twist_realMove | realMove | 0.191 | 0.303 | 0.127 | 99 | nan |
| sub25_ses2_twist_realMove | realMove | 0.289 | 0.485 | 0.144 | 99 | nan |
| sub25_ses3_twist_realMove | realMove | 0.262 | 0.465 | 0.164 | 99 | nan |

### Ambiguous recordings (0.25 <= frac_act <= 0.75)

| recording_id | condition | median_LR_max | frac_act | median_LR_EMG_ref | n_valid | shared_recording |
|---|---|---|---|---|---|---|
| sub01_ses2_reaching_realMove | realMove | 0.307 | 0.515 | 0.244 | 299 | nan |
| sub01_ses2_twist_realMove | realMove | 0.153 | 0.263 | 0.079 | 99 | nan |
| sub01_ses3_multigrasp_realMove | realMove | 0.221 | 0.322 | 0.106 | 149 | nan |
| sub01_ses3_reaching_realMove | realMove | 0.371 | 0.682 | 0.320 | 299 | nan |
| sub02_ses1_multigrasp_realMove | realMove | 0.223 | 0.275 | 0.161 | 149 | nan |
| sub02_ses1_reaching_realMove | realMove | 0.231 | 0.358 | 0.154 | 299 | nan |
| sub02_ses1_twist_realMove | realMove | 0.224 | 0.414 | 0.097 | 99 | nan |
| sub02_ses2_reaching_realMove | realMove | 0.232 | 0.271 | 0.205 | 299 | nan |
| sub02_ses2_twist_realMove | realMove | 0.341 | 0.576 | 0.157 | 99 | nan |
| sub02_ses3_twist_realMove | realMove | 0.311 | 0.545 | 0.177 | 99 | nan |
| sub03_ses1_multigrasp_realMove | realMove | 0.231 | 0.403 | 0.053 | 149 | nan |
| sub05_ses3_twist_realMove | realMove | 0.192 | 0.384 | 0.170 | 99 | nan |
| sub06_ses1_multigrasp_MI | MI | 0.167 | 0.295 | 0.010 | 149 | nan |
| sub06_ses1_reaching_realMove | realMove | 0.362 | 0.635 | 0.261 | 299 | nan |
| sub06_ses1_twist_MI | MI | 0.120 | 0.273 | 0.031 | 99 | nan |
| sub06_ses2_multigrasp_MI | MI | 0.173 | 0.275 | 0.064 | 149 | nan |
| sub06_ses2_reaching_realMove | realMove | 0.391 | 0.679 | 0.229 | 299 | nan |
| sub06_ses2_twist_MI | MI | 0.413 | 0.747 | 0.080 | 99 | nan |
| sub06_ses2_twist_realMove | realMove | 0.311 | 0.515 | 0.022 | 99 | nan |
| sub06_ses3_multigrasp_MI | MI | 0.234 | 0.295 | 0.175 | 149 | nan |
| sub06_ses3_reaching_MI | MI | 0.207 | 0.288 | 0.063 | 299 | nan |
| sub06_ses3_reaching_realMove | realMove | 0.436 | 0.739 | 0.309 | 299 | nan |
| sub07_ses1_reaching_realMove | realMove | 0.204 | 0.268 | 0.154 | 299 | nan |
| sub07_ses3_reaching_realMove | realMove | 0.210 | 0.261 | 0.152 | 299 | nan |
| sub08_ses3_reaching_realMove | realMove | 0.222 | 0.298 | 0.178 | 299 | nan |
| sub09_ses1_multigrasp_realMove | realMove | 0.231 | 0.322 | 0.122 | 149 | nan |
| sub09_ses2_reaching_realMove | realMove | 0.225 | 0.391 | 0.042 | 299 | nan |
| sub09_ses2_twist_realMove | realMove | 0.373 | 0.636 | 0.364 | 99 | nan |
| sub09_ses3_multigrasp_realMove | realMove | 0.289 | 0.463 | 0.177 | 149 | nan |
| sub09_ses3_reaching_realMove | realMove | 0.221 | 0.401 | 0.154 | 299 | nan |
| sub09_ses3_twist_realMove | realMove | 0.297 | 0.485 | 0.328 | 99 | nan |
| sub10_ses1_multigrasp_realMove | realMove | 0.482 | 0.720 | 0.386 | 150 | nan |
| sub10_ses1_twist_realMove | realMove | 0.175 | 0.330 | 0.094 | 100 | nan |
| sub11_ses2_reaching_realMove | realMove | 0.404 | 0.719 | 0.419 | 299 | nan |
| sub11_ses3_reaching_realMove | realMove | 0.409 | 0.679 | 0.363 | 299 | nan |
| sub11_ses3_twist_realMove | realMove | 0.219 | 0.283 | 0.110 | 99 | nan |
| sub13_ses1_multigrasp_realMove | realMove | 0.279 | 0.409 | 0.109 | 149 | nan |
| sub13_ses1_reaching_realMove | realMove | 0.382 | 0.659 | 0.322 | 299 | nan |
| sub13_ses1_twist_realMove | realMove | 0.328 | 0.616 | 0.270 | 99 | nan |
| sub13_ses2_multigrasp_realMove | realMove | 0.360 | 0.617 | 0.213 | 149 | nan |
| sub13_ses2_reaching_realMove | realMove | 0.449 | 0.709 | 0.520 | 299 | nan |
| sub13_ses3_multigrasp_realMove | realMove | 0.320 | 0.537 | 0.112 | 149 | nan |
| sub14_ses1_multigrasp_realMove | realMove | 0.350 | 0.720 | 0.238 | 150 | nan |
| sub14_ses1_reaching_realMove | realMove | 0.302 | 0.502 | 0.098 | 299 | nan |
| sub14_ses2_multigrasp_realMove | realMove | 0.218 | 0.356 | 0.045 | 149 | nan |
| sub14_ses2_reaching_realMove | realMove | 0.315 | 0.565 | 0.141 | 299 | nan |
| sub14_ses3_multigrasp_realMove | realMove | 0.320 | 0.564 | 0.046 | 149 | nan |
| sub14_ses3_reaching_realMove | realMove | 0.287 | 0.441 | 0.066 | 299 | nan |
| sub15_ses1_reaching_realMove | realMove | 0.271 | 0.418 | 0.143 | 299 | nan |
| sub15_ses2_reaching_realMove | realMove | 0.278 | 0.391 | 0.012 | 299 | nan |
| sub15_ses3_multigrasp_realMove | realMove | 0.198 | 0.315 | 0.055 | 149 | nan |
| sub16_ses2_multigrasp_realMove | realMove | 0.455 | 0.738 | -0.049 | 149 | nan |
| sub16_ses3_multigrasp_realMove | realMove | 0.415 | 0.718 | 0.177 | 149 | nan |
| sub16_ses3_twist_realMove | realMove | 0.205 | 0.273 | 0.228 | 99 | nan |
| sub17_ses1_reaching_realMove | realMove | 0.182 | 0.281 | -0.018 | 299 | nan |
| sub17_ses1_twist_realMove | realMove | 0.359 | 0.590 | 0.168 | 100 | sub17_ses1_twist_MI |
| sub17_ses2_reaching_realMove | realMove | 0.227 | 0.318 | 0.164 | 299 | nan |
| sub17_ses2_twist_realMove | realMove | 0.396 | 0.677 | 0.313 | 99 | nan |
| sub17_ses3_multigrasp_realMove | realMove | 0.257 | 0.302 | 0.128 | 149 | nan |
| sub17_ses3_twist_realMove | realMove | 0.399 | 0.657 | 0.385 | 99 | nan |
| sub18_ses1_multigrasp_realMove | realMove | 0.324 | 0.533 | 0.109 | 150 | nan |
| sub18_ses2_multigrasp_realMove | realMove | 0.388 | 0.658 | 0.118 | 149 | nan |
| sub19_ses2_multigrasp_realMove | realMove | 0.332 | 0.584 | 0.102 | 149 | nan |
| sub19_ses2_reaching_realMove | realMove | 0.276 | 0.462 | 0.094 | 299 | nan |
| sub19_ses3_reaching_realMove | realMove | 0.348 | 0.585 | 0.181 | 299 | nan |
| sub20_ses1_reaching_realMove | realMove | 0.329 | 0.562 | 0.275 | 299 | nan |
| sub20_ses2_reaching_realMove | realMove | 0.246 | 0.368 | 0.210 | 299 | nan |
| sub20_ses3_reaching_realMove | realMove | 0.279 | 0.438 | 0.230 | 299 | nan |
| sub22_ses1_multigrasp_realMove | realMove | 0.253 | 0.396 | 0.193 | 149 | nan |
| sub22_ses1_reaching_realMove | realMove | 0.298 | 0.495 | 0.257 | 299 | nan |
| sub22_ses2_multigrasp_realMove | realMove | 0.348 | 0.564 | 0.141 | 149 | nan |
| sub22_ses3_multigrasp_realMove | realMove | 0.348 | 0.678 | 0.197 | 149 | nan |
| sub23_ses1_reaching_realMove | realMove | 0.235 | 0.395 | 0.244 | 299 | nan |
| sub23_ses2_reaching_realMove | realMove | 0.267 | 0.425 | 0.200 | 299 | nan |
| sub23_ses3_multigrasp_realMove | realMove | 0.216 | 0.322 | 0.139 | 149 | nan |
| sub23_ses3_reaching_realMove | realMove | 0.290 | 0.465 | 0.242 | 299 | nan |
| sub23_ses3_twist_realMove | realMove | 0.229 | 0.273 | 0.078 | 99 | nan |
| sub24_ses1_multigrasp_realMove | realMove | 0.328 | 0.624 | 0.203 | 149 | nan |
| sub24_ses1_twist_realMove | realMove | 0.231 | 0.273 | 0.171 | 99 | nan |
| sub24_ses2_multigrasp_realMove | realMove | 0.379 | 0.725 | 0.273 | 149 | nan |
| sub24_ses2_twist_realMove | realMove | 0.415 | 0.636 | 0.217 | 99 | nan |
| sub24_ses3_multigrasp_realMove | realMove | 0.360 | 0.711 | 0.246 | 149 | nan |
| sub25_ses1_twist_realMove | realMove | 0.191 | 0.303 | 0.127 | 99 | nan |
| sub25_ses2_multigrasp_realMove | realMove | 0.547 | 0.711 | 0.179 | 149 | nan |
| sub25_ses2_twist_realMove | realMove | 0.289 | 0.485 | 0.144 | 99 | nan |
| sub25_ses3_multigrasp_realMove | realMove | 0.386 | 0.617 | 0.162 | 149 | nan |
| sub25_ses3_twist_realMove | realMove | 0.262 | 0.465 | 0.164 | 99 | nan |

### Shared files (EMG signals byte-identical within each pair; each file's trials lie in its own segment)

| recording_id | condition | segment_start_s | segment_end_s | n_valid | median_LR_max | frac_act | median_LR_EMG_ref | emg_verdict | label_match |
|---|---|---|---|---|---|---|---|---|---|
| sub14_ses1_multigrasp_MI | MI | 13.425 | 2153.633 | 150 | 0.039 | 0.007 | -0.000 | no movement | True |
| sub14_ses1_twist_realMove | realMove | 2416.911 | 4456.477 | 100 | 0.094 | 0.190 | 0.068 | no movement | False |
| sub16_ses1_multigrasp_MI | MI | 12.582 | 2130.725 | 150 | 0.043 | 0.080 | 0.026 | no movement | True |
| sub16_ses1_twist_realMove | realMove | 2308.368 | 4334.706 | 100 | 0.183 | 0.190 | 0.124 | no movement | False |
| sub17_ses1_twist_MI | MI | 2680.480 | 4719.316 | 100 | 0.055 | 0.030 | -0.004 | no movement | True |
| sub17_ses1_twist_realMove | realMove | 9.345 | 2032.693 | 100 | 0.359 | 0.590 | 0.168 | movement | True |

**sub17 ses1 twist:** segment(s) that look like movement by the fixed rule: 9.3-2032.7 s (assigned realMove). Authors' assignment confirmed by EMG.

### MI recordings: fraction of trials with clear EMG activation

Percentiles 0/5/25/50/75/95/100: 0.000 / 0.000 / 0.000 / 0.000 / 0.013 / 0.089 / 0.747; recordings with frac_act > 0: 111/225; > 0.1: 10; > 0.25: 6.

MI recordings with frac_act > 0.10:

| recording_id | frac_act | median_LR_max | n_valid |
|---|---|---|---|
| sub06_ses2_twist_MI | 0.747 | 0.413 | 99 |
| sub06_ses1_multigrasp_MI | 0.295 | 0.167 | 149 |
| sub06_ses3_multigrasp_MI | 0.295 | 0.234 | 149 |
| sub06_ses3_reaching_MI | 0.288 | 0.207 | 299 |
| sub06_ses2_multigrasp_MI | 0.275 | 0.173 | 149 |
| sub06_ses1_twist_MI | 0.273 | 0.120 | 99 |
| sub06_ses2_reaching_MI | 0.211 | 0.185 | 299 |
| sub06_ses1_reaching_MI | 0.144 | 0.137 | 299 |
| sub10_ses3_multigrasp_MI | 0.114 | 0.056 | 149 |
| sub16_ses2_multigrasp_MI | 0.107 | 0.043 | 149 |

### POST-HOC diagnostic (not part of the fixed method)

Added after a 4-recording test run, in which one realMove recording (sub08_ses1_reaching_realMove) fell below the rule. A possible reason is EMG in the post-code-8 rest window (e.g. returning the arm). Same band, same action window and same thresholds, but the reference is the pre-cue window cue - 1.0 .. 0 s (2500 samples, inside the KEPT segment). This window follows the class-specific pre-cue S 9/S 10 (cue - 3 s; see gigadb_docs_summary.md). The pre-registered result above stands as the primary result; this is only a diagnostic.

| measure | ME percentiles 0/5/25/50/75/95/100 | MI percentiles | AUC (ME>MI) | gap min(ME)-max(MI) |
|---|---|---|---|---|
| median LRpre_max | 0.024 / 0.066 / 0.243 / 0.476 / 0.654 / 0.809 / 0.957 | -0.015 / 0.002 / 0.016 / 0.031 / 0.047 / 0.085 / 0.408 | 0.9771 (p=1.2e-68) | -0.384 |
| frac_act_pre | 0.000 / 0.001 / 0.380 / 0.833 / 0.953 / 0.990 / 1.000 | 0.000 / 0.000 / 0.000 / 0.003 / 0.020 / 0.125 / 0.650 | 0.9305 (p=4e-57) | -0.650 |

Median rest-window vs pre-cue RMS (µV) over recordings, per channel (ME | MI): EMG_1 19.61/13.20 | 12.56/12.33, EMG_2 18.91/12.66 | 12.32/12.07, EMG_3 18.76/12.84 | 12.37/12.01, EMG_4 18.99/12.85 | 12.31/11.93, EMG_5 19.31/14.12 | 12.81/12.84, EMG_6 18.32/10.71 | 10.40/10.20, EMG_ref 20.00/14.43 | 13.82/13.71.

Recordings whose label match differs between the primary rule and the post-hoc pre-cue variant, or that mismatch in the post-hoc variant:

| recording_id | condition | frac_act | label_match | posthoc_frac_act_pre | posthoc_label_match_pre | posthoc_median_LRpre_max |
|---|---|---|---|---|---|---|
| sub01_ses1_multigrasp_realMove | realMove | 0.034 | False | 0.967 | True | 0.690 |
| sub01_ses1_reaching_realMove | realMove | 0.124 | False | 0.987 | True | 0.724 |
| sub01_ses1_twist_realMove | realMove | 0.010 | False | 0.010 | False | 0.108 |
| sub01_ses2_multigrasp_realMove | realMove | 0.195 | False | 0.747 | True | 0.476 |
| sub01_ses2_twist_realMove | realMove | 0.263 | False | 0.230 | False | 0.191 |
| sub01_ses3_multigrasp_realMove | realMove | 0.322 | False | 0.913 | True | 0.531 |
| sub01_ses3_twist_realMove | realMove | 0.051 | False | 0.130 | False | 0.184 |
| sub02_ses1_multigrasp_realMove | realMove | 0.275 | False | 0.887 | True | 0.597 |
| sub02_ses1_reaching_realMove | realMove | 0.358 | False | 0.957 | True | 0.796 |
| sub02_ses1_twist_realMove | realMove | 0.414 | False | 0.770 | True | 0.422 |
| sub02_ses2_multigrasp_realMove | realMove | 0.154 | False | 0.827 | True | 0.510 |
| sub02_ses2_reaching_realMove | realMove | 0.271 | False | 0.920 | True | 0.792 |
| sub02_ses3_multigrasp_realMove | realMove | 0.047 | False | 0.907 | True | 0.631 |
| sub02_ses3_reaching_realMove | realMove | 0.151 | False | 0.927 | True | 0.759 |
| sub03_ses1_multigrasp_realMove | realMove | 0.403 | False | 0.793 | True | 0.529 |
| sub03_ses1_reaching_realMove | realMove | 0.040 | False | 0.760 | True | 0.385 |
| sub03_ses1_twist_realMove | realMove | 0.111 | False | 0.140 | False | 0.160 |
| sub03_ses2_multigrasp_realMove | realMove | 0.148 | False | 0.967 | True | 0.521 |
| sub03_ses2_reaching_realMove | realMove | 0.154 | False | 0.933 | True | 0.619 |
| sub03_ses2_twist_realMove | realMove | 0.040 | False | 0.010 | False | 0.057 |
| sub03_ses3_multigrasp_realMove | realMove | 0.121 | False | 0.613 | True | 0.371 |
| sub03_ses3_reaching_realMove | realMove | 0.181 | False | 0.977 | True | 0.570 |
| sub03_ses3_twist_realMove | realMove | 0.061 | False | 0.070 | False | 0.062 |
| sub04_ses1_multigrasp_realMove | realMove | 0.040 | False | 0.960 | True | 0.606 |
| sub04_ses1_reaching_realMove | realMove | 0.181 | False | 0.983 | True | 0.588 |
| sub04_ses1_twist_realMove | realMove | 0.020 | False | 0.020 | False | 0.072 |
| sub04_ses2_multigrasp_realMove | realMove | 0.047 | False | 0.940 | True | 0.483 |
| sub04_ses2_reaching_realMove | realMove | 0.154 | False | 0.987 | True | 0.618 |
| sub04_ses2_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.082 |
| sub04_ses3_multigrasp_realMove | realMove | 0.087 | False | 0.980 | True | 0.549 |
| sub04_ses3_reaching_realMove | realMove | 0.201 | False | 1.000 | True | 0.640 |
| sub04_ses3_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.026 |
| sub05_ses1_multigrasp_realMove | realMove | 0.034 | False | 0.973 | True | 0.661 |
| sub05_ses1_reaching_realMove | realMove | 0.104 | False | 0.983 | True | 0.771 |
| sub05_ses1_twist_realMove | realMove | 0.051 | False | 0.740 | True | 0.411 |
| sub05_ses2_multigrasp_realMove | realMove | 0.013 | False | 0.967 | True | 0.574 |
| sub05_ses2_reaching_realMove | realMove | 0.207 | False | 0.953 | True | 0.870 |
| sub05_ses2_twist_realMove | realMove | 0.172 | False | 0.560 | True | 0.332 |
| sub05_ses3_multigrasp_realMove | realMove | 0.060 | False | 0.953 | True | 0.559 |
| sub05_ses3_reaching_realMove | realMove | 0.097 | False | 0.963 | True | 0.675 |
| sub05_ses3_twist_realMove | realMove | 0.384 | False | 0.580 | True | 0.356 |
| sub06_ses1_multigrasp_realMove | realMove | 0.121 | False | 0.907 | True | 0.545 |
| sub06_ses1_twist_realMove | realMove | 0.111 | False | 0.140 | False | 0.144 |
| sub06_ses2_multigrasp_realMove | realMove | 0.107 | False | 0.727 | True | 0.413 |
| sub06_ses2_twist_MI | MI | 0.747 | False | 0.650 | False | 0.408 |
| sub06_ses3_multigrasp_MI | MI | 0.295 | True | 0.507 | False | 0.303 |
| sub06_ses3_multigrasp_realMove | realMove | 0.141 | False | 0.973 | True | 0.597 |
| sub06_ses3_twist_realMove | realMove | 0.040 | False | 0.070 | False | 0.119 |
| sub07_ses1_multigrasp_realMove | realMove | 0.087 | False | 0.907 | True | 0.392 |
| sub07_ses1_reaching_realMove | realMove | 0.268 | False | 0.950 | True | 0.518 |
| sub07_ses1_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.078 |
| sub07_ses2_multigrasp_realMove | realMove | 0.027 | False | 0.747 | True | 0.345 |
| sub07_ses2_reaching_realMove | realMove | 0.154 | False | 0.717 | True | 0.388 |
| sub07_ses2_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.072 |
| sub07_ses3_multigrasp_realMove | realMove | 0.114 | False | 0.733 | True | 0.380 |
| sub07_ses3_reaching_realMove | realMove | 0.261 | False | 0.830 | True | 0.481 |
| sub07_ses3_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.087 |
| sub08_ses1_multigrasp_realMove | realMove | 0.027 | False | 0.953 | True | 0.573 |
| sub08_ses1_reaching_realMove | realMove | 0.137 | False | 0.950 | True | 0.643 |
| sub08_ses1_twist_realMove | realMove | 0.010 | False | 0.030 | False | 0.131 |
| sub08_ses2_multigrasp_realMove | realMove | 0.054 | False | 0.993 | True | 0.652 |
| sub08_ses2_reaching_realMove | realMove | 0.221 | False | 0.950 | True | 0.586 |
| sub08_ses2_twist_realMove | realMove | 0.051 | False | 0.230 | False | 0.191 |
| sub08_ses3_multigrasp_realMove | realMove | 0.013 | False | 0.860 | True | 0.465 |
| sub08_ses3_reaching_realMove | realMove | 0.298 | False | 0.977 | True | 0.668 |
| sub08_ses3_twist_realMove | realMove | 0.030 | False | 0.070 | False | 0.168 |
| sub09_ses1_multigrasp_realMove | realMove | 0.322 | False | 0.980 | True | 0.689 |
| sub09_ses1_reaching_realMove | realMove | 0.007 | False | 0.007 | False | 0.024 |
| sub09_ses1_twist_realMove | realMove | 0.010 | False | 0.030 | False | 0.100 |
| sub09_ses2_reaching_realMove | realMove | 0.391 | False | 0.943 | True | 0.736 |
| sub09_ses3_multigrasp_realMove | realMove | 0.463 | False | 0.860 | True | 0.538 |
| sub09_ses3_reaching_realMove | realMove | 0.401 | False | 0.817 | True | 0.676 |
| sub09_ses3_twist_realMove | realMove | 0.485 | False | 0.900 | True | 0.469 |
| sub10_ses1_twist_realMove | realMove | 0.330 | False | 0.360 | False | 0.230 |
| sub11_ses1_multigrasp_realMove | realMove | 0.027 | False | 0.953 | True | 0.427 |
| sub11_ses1_twist_realMove | realMove | 0.030 | False | 0.150 | False | 0.202 |
| sub11_ses2_multigrasp_realMove | realMove | 0.074 | False | 0.967 | True | 0.594 |
| sub11_ses2_twist_realMove | realMove | 0.141 | False | 0.220 | False | 0.225 |
| sub11_ses3_multigrasp_realMove | realMove | 0.000 | False | 0.807 | True | 0.382 |
| sub11_ses3_twist_realMove | realMove | 0.283 | False | 0.410 | False | 0.281 |
| sub12_ses1_twist_realMove | realMove | 0.000 | False | 0.040 | False | 0.089 |
| sub12_ses2_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.092 |
| sub12_ses3_twist_realMove | realMove | 0.051 | False | 0.110 | False | 0.169 |
| sub13_ses1_multigrasp_realMove | realMove | 0.409 | False | 0.947 | True | 0.751 |
| sub14_ses1_twist_realMove | realMove | 0.190 | False | 0.170 | False | 0.090 |
| sub14_ses2_multigrasp_realMove | realMove | 0.356 | False | 0.373 | False | 0.228 |
| sub14_ses2_twist_realMove | realMove | 0.010 | False | 0.020 | False | 0.116 |
| sub14_ses3_reaching_realMove | realMove | 0.441 | False | 0.410 | False | 0.271 |
| sub14_ses3_twist_realMove | realMove | 0.000 | False | 0.010 | False | 0.057 |
| sub15_ses1_multigrasp_realMove | realMove | 0.007 | False | 0.047 | False | 0.153 |
| sub15_ses1_reaching_realMove | realMove | 0.418 | False | 0.630 | True | 0.331 |
| sub15_ses1_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.043 |
| sub15_ses2_multigrasp_realMove | realMove | 0.013 | False | 0.007 | False | 0.080 |
| sub15_ses2_reaching_realMove | realMove | 0.391 | False | 0.433 | False | 0.284 |
| sub15_ses2_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.038 |
| sub15_ses3_multigrasp_realMove | realMove | 0.315 | False | 0.227 | False | 0.153 |
| sub15_ses3_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.054 |
| sub16_ses1_twist_realMove | realMove | 0.190 | False | 0.210 | False | 0.220 |
| sub16_ses2_twist_realMove | realMove | 0.222 | False | 0.240 | False | 0.164 |
| sub16_ses3_twist_realMove | realMove | 0.273 | False | 0.380 | False | 0.243 |
| sub17_ses1_multigrasp_realMove | realMove | 0.173 | False | 0.453 | False | 0.253 |
| sub17_ses1_reaching_realMove | realMove | 0.281 | False | 0.913 | True | 0.670 |
| sub17_ses2_multigrasp_realMove | realMove | 0.201 | False | 0.973 | True | 0.692 |
| sub17_ses2_reaching_realMove | realMove | 0.318 | False | 0.907 | True | 0.649 |
| sub17_ses3_multigrasp_realMove | realMove | 0.302 | False | 0.973 | True | 0.664 |
| sub17_ses3_reaching_realMove | realMove | 0.221 | False | 0.970 | True | 0.644 |
| sub18_ses1_twist_realMove | realMove | 0.020 | False | 0.040 | False | 0.115 |
| sub18_ses2_twist_realMove | realMove | 0.020 | False | 0.070 | False | 0.095 |
| sub18_ses3_multigrasp_realMove | realMove | 0.148 | False | 0.273 | False | 0.214 |
| sub18_ses3_twist_realMove | realMove | 0.061 | False | 0.100 | False | 0.134 |
| sub19_ses1_multigrasp_realMove | realMove | 0.248 | False | 0.913 | True | 0.657 |
| sub19_ses1_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.104 |
| sub19_ses2_reaching_realMove | realMove | 0.462 | False | 0.990 | True | 0.863 |
| sub19_ses2_twist_realMove | realMove | 0.010 | False | 0.180 | False | 0.198 |
| sub19_ses3_twist_realMove | realMove | 0.030 | False | 0.100 | False | 0.199 |
| sub20_ses1_multigrasp_realMove | realMove | 0.121 | False | 0.847 | True | 0.441 |
| sub20_ses1_twist_realMove | realMove | 0.101 | False | 0.140 | False | 0.144 |
| sub20_ses2_multigrasp_realMove | realMove | 0.128 | False | 0.833 | True | 0.421 |
| sub20_ses2_reaching_realMove | realMove | 0.368 | False | 0.967 | True | 0.614 |
| sub20_ses2_twist_realMove | realMove | 0.040 | False | 0.050 | False | 0.066 |
| sub20_ses3_multigrasp_realMove | realMove | 0.101 | False | 0.920 | True | 0.461 |
| sub20_ses3_reaching_realMove | realMove | 0.438 | False | 0.977 | True | 0.666 |
| sub20_ses3_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.049 |
| sub21_ses1_twist_realMove | realMove | 0.000 | False | 0.000 | False | 0.072 |
| sub21_ses2_twist_realMove | realMove | 0.000 | False | 0.010 | False | 0.052 |
| sub21_ses3_twist_realMove | realMove | 0.010 | False | 0.020 | False | 0.065 |
| sub22_ses1_multigrasp_realMove | realMove | 0.396 | False | 0.527 | True | 0.315 |
| sub22_ses1_reaching_realMove | realMove | 0.495 | False | 0.753 | True | 0.406 |
| sub22_ses1_twist_realMove | realMove | 0.000 | False | 0.010 | False | 0.045 |
| sub22_ses2_twist_realMove | realMove | 0.000 | False | 0.010 | False | 0.097 |
| sub22_ses3_twist_realMove | realMove | 0.000 | False | 0.040 | False | 0.085 |
| sub23_ses1_multigrasp_realMove | realMove | 0.134 | False | 0.720 | True | 0.405 |
| sub23_ses1_reaching_realMove | realMove | 0.395 | False | 0.943 | True | 0.511 |
| sub23_ses1_twist_realMove | realMove | 0.141 | False | 0.260 | False | 0.196 |
| sub23_ses2_multigrasp_realMove | realMove | 0.168 | False | 0.493 | False | 0.298 |
| sub23_ses2_reaching_realMove | realMove | 0.425 | False | 0.863 | True | 0.520 |
| sub23_ses2_twist_realMove | realMove | 0.101 | False | 0.210 | False | 0.159 |
| sub23_ses3_multigrasp_realMove | realMove | 0.322 | False | 0.467 | False | 0.287 |
| sub23_ses3_reaching_realMove | realMove | 0.465 | False | 0.867 | True | 0.476 |
| sub23_ses3_twist_realMove | realMove | 0.273 | False | 0.430 | False | 0.270 |
| sub24_ses1_twist_realMove | realMove | 0.273 | False | 0.310 | False | 0.220 |
| sub25_ses1_twist_realMove | realMove | 0.303 | False | 0.520 | True | 0.302 |
| sub25_ses2_twist_realMove | realMove | 0.485 | False | 0.590 | True | 0.331 |
| sub25_ses3_twist_realMove | realMove | 0.465 | False | 0.590 | True | 0.333 |

Per-recording values for all 450: reports/emg_condition_check.csv; per trial: reports/emg_condition_check_trials.csv (posthoc_* columns are the diagnostic).

## Note (2026-12-21)

The EMG electrode placement is documented in the paper, Jeong et al. 2020 (GigaScience 9(10), giaa098, section "EMG signals"): six electrodes over extensor carpi ulnaris, extensor digitorum, flexor carpi radialis, flexor carpi ulnaris, biceps brachii and triceps brachii, and a seventh on the elbow, over no muscle. The statement above that no placement is documented refers to the GigaDB files and Readme only. See README.md:173-177 and reports/gigadb_docs_summary.md:42. The text above is unchanged.
