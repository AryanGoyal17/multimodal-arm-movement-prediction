# Real-Data Signal Quality & Coverage Summary (`reports/real/qc_summary.md`)

**Dataset:** Jeong et al. (2020), GigaDB 100788 — BBCI `lossless_2500hz_v1` folders  
**Source root (read-only):** `../../real_data/ME/` (at `/Users/shreyakhosla/Desktop/study stuff/exo/EOG_Project/real_data/ME/`; historical `baseline_v1` run recorded prior to relocation)  
**Output root:** `outputs/real_batch_run/` (pilot separately in `outputs/real_pilot_run/`)  
**Config hash (`configs/eog.yaml`):** `4427f1a0e8feb6755152ee064868325006757076dcd9f629545c9defc150f66e`  
**Kept strictly separate from synthetic fixtures.**

## Summary Across 4 Available Real Recordings

| Recording | Shape (`int16`) | Dur (s) | Blinks (occ %) | Total | Valid | Invalid | Guard-invalid | `MISSING_CUE` | `BLINK_BASE` | Verifier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sub23_ses1_reaching_realMove` *(pilot)* | `(8414100, 4)` | 3365.64 | 2044 (15.56%) | 300 | 273 (91.0%) | 27 (9.0%) | **0** | 1 | 26 | **7/7 PASS** (`0.000e+00 µV`) |
| `sub23_ses1_multigrasp_realMove` | `(3833100, 4)` | 1533.24 | 969 (16.11%) | 150 | 118 (78.7%) | 32 (21.3%) | **1** | 1 | 30 | **7/7 PASS** (`0.000e+00 µV`) |
| `sub23_ses1_twist_realMove` | `(2641600, 4)` | 1056.64 | 629 (15.11%) | 100 | 60 (60.0%) | 40 (40.0%) | **1** | 1 | 38 | **7/7 PASS** (`0.000e+00 µV`) |
| `sub12_ses1_multigrasp_realMove` | `(5273200, 4)` | 2109.28 | 393 (5.15%) | 150 | 130 (86.7%) | 20 (13.3%) | **0** | 1 | 19 | **7/7 PASS** (`0.000e+00 µV`) |
| **TOTAL (partial study: 4 / 225 task-sessions)** | — | **8064.80** | **4035** | **700** | **581 (83.0%)** | **119 (17.0%)** | **2 (0.29%)** | **4** | **113** | **28/28 PASS** |

## Key Scientific & Quality Findings

1. **Pre-filtering detected in raw source PSD:** `05_psd_comparison.png` shows a steep roll-off around ~40 Hz and a deep notch at 50 Hz (`~10⁻⁶ µV²/Hz`) already present in the raw `int16` BBCI recording. Our 0.1–30.0 Hz Butterworth SOS filter cleanly attenuates 30–40 Hz without disturbing the 0.1–15 Hz ocular band.
2. **Physical units:** `info.json` states µV by BBCI convention (unstated in file header). After `int16 × resolution[k]`, `sub23` bipolar robust σ = 27.2–27.7 µV (HEOG) and 51.5–63.7 µV (VEOG), matching human ocular physiology in **µV**. `int16` hitting `32767` only 1–2 times per channel confirms lossless max-range quantization rather than amplifier clipping.
3. **Movement markers = execution onset:** `MOVE → Rest` is 4.010–4.070 s (reaching/multigrasp/twist `sub23`) and 4.017–4.273 s (`sub12`). Therefore **no +3 s offset** is added.
4. **No explicit visual-cue marker exists:** `cue_start_s = exec_start_s - 3.0 s` is provisional (`CUE_MARKER_ESTIMATED_FROM_PROTOCOL` review flag on all 700 trials). In `sub23_ses1_reaching_realMove` (`Rest → MOVE = 7.034 s`), `[-4, -3) s` is physiologically corroborated as the quietest window (`HEOG RMS = 39.81 µV`, `VEOG RMS = 67.84 µV`, jumping `+71%` at `t = -3.0 s`). In `multigrasp`/`twist` (`Rest → MOVE = 6.029–6.055 s`), `[-4, -3) s` still contains residual return-to-center eye movement and blinking, which contributes to the higher `BASELINE_INSUFFICIENT_AFTER_BLINKS` rate (30/150 multigrasp, 38/100 twist vs. 26/300 reaching).
5. **12.081 s filter guard impact is minimal:** Only **2 / 700 trials (0.29%)** are invalidated by the trailing 12.081 s guard (final trial of `sub23_ses1_multigrasp` and `sub23_ses1_twist`). Zero trials in `sub23_ses1_reaching` or `sub12_ses1_multigrasp` are touched.
6. **Subject heterogeneity:** `sub12_ses1_multigrasp_realMove` has ~5× larger baseline amplitude spread (valid `X_uv` range `[-4271.60, +2606.92] µV`, blink threshold `644.54 µV`) and 50 extra `Rest → Rest` markers (`10.09 s` apart) compared to `sub23` (`204.73–253.86 µV` threshold).
7. **Trial 0 missing Rest marker:** In all 4 recordings, `mrk` starts at the first movement marker (preceded by `mrk.misc.Start` by 6.0–7.0 s). Trial 0 is conservatively marked `MISSING_CUE_MARKER` rather than fabricating a `Rest` marker.
