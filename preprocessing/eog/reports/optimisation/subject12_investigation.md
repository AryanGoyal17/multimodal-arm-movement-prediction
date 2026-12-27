# Subject 12 Forensic Investigation (`subject12_investigation.md`)

**Recording:** `sub12_ses1_multigrasp_realMove`  
**Shape:** `(5,273,200, 4)`, `int16`, `2500 Hz` (`2109.28 s` ≈ 35.15 min)  
**SHA-256 verified unchanged:** `ed700d20f5f0b9a9b23a4c55d6631af132189ee57dc09182c64d58968c834c00`

## Executive Verdict

- **Calibration / units are NOT corrupted.** Physical units are **µV** by BBCI convention, and per-channel `resolution[k]` scaling is mathematically consistent (`filt_sigma` = 56.9–94.5 µV across all 4 electrodes).
- **The huge HEOG amplitude range (`[-4271.60, +2606.92] µV`) is caused by a transient loose/popping `hEOG_L` electrode during minutes 0–20 (peaking at minutes 15–20), NOT a hardware clipping or unit-scaling error.**
- **The 50 extra `Rest → Rest` markers are NOT duplicates or errors.** They are legitimate 4th-class `Rest` trial slots spaced exactly `10.07–10.66 s` apart (the full 6.04 s rest+cue + 4.03 s execution cycle).

## Evidence Summary

### 1. Per-Channel Amplitude, Resolution & Fast Jumps

| Channel | `resolution` (µV/cnt) | Raw `min / max` (`int16`) | `==32767` / `<=-32767` | Raw STD (µV) | Filtered STD (µV) | Filtered σ (`1.4826×MAD`, µV) | Jumps `>500 µV / 10 ms` |
|---|---:|---|---:|---:|---:|---:|---:|
| **`hEOG_L`** | **`0.111975`** | `-32240 / 32767` | `1 / 0` | **`799.31`** | **`205.11`** | `66.80` | **`58`** |
| `hEOG_R` | `0.021697` | `-24143 / 32767` | `1 / 0` | `103.18` | `78.50` | `56.94` | `0` |
| `vEOG_U` | `0.048023` | `-9253 / 32767` | `3 / 0` | `192.38` | `157.71` | `94.49` | `0` |
| `vEOG_D` | `0.017585` | `-32767 / 27789` | `0 / 1` | `114.53` | `87.40` | `68.30` | `0` |

- `hEOG_L`'s `resolution` is **5.16× larger** than `hEOG_R`'s solely because **58 transient electrode-pop spikes** (up to `+3,669 µV`) stretched `max(|hEOG_L|)` before BBCI `int16` max-range quantization.
- **No amplifier saturation:** `int16` hits `32767` / `-32767` only `1–3` times per channel (identical lossless quantization signature as `sub23`).

### 2. Temporal Evolution (5-Minute Filtered RMS, µV)

| Time Window | `hEOG_L` | `hEOG_R` | `vEOG_U` | `vEOG_D` |
|---|---:|---:|---:|---:|
| 0–5 min | 175.6 | 77.5 | 140.6 | 82.2 |
| 5–10 min | 164.1 | 66.0 | 145.7 | 76.2 |
| 10–15 min | 206.4 | 77.6 | 142.6 | 83.4 |
| **15–20 min** | **393.5** | 79.6 | 137.8 | 86.2 |
| **20–25 min** | **53.9** | 67.7 | 148.0 | 83.0 |
| 25–30 min | 92.2 | 75.6 | 177.8 | 90.0 |
| 30–35 min | 169.9 | 96.8 | 199.0 | 105.0 |
| 35–40 min | 105.7 | 174.7 | 217.3 | 157.6 |

See visual proof: [05_subject12_forensics.png](../figures/optimisation/05_subject12_forensics.png).

### 3. Additional Forensic Findings

- **Non-zero raw DC offsets:** `sub12` raw channel means are `[-32.12, +23.40, +34.14, +62.71] µV` vs `sub23` `[0.00, 0.00, 0.00, 0.00] µV` (removed cleanly by our `0.1 Hz` high-pass filter).
- **Channel correlations (0.1–30 Hz):** `corr(vEOG_U, vEOG_D) = -0.772` (even stronger than `sub23`'s `-0.611`, confirming excellent vertical EOG quality). `corr(hEOG_L, hEOG_R) = -0.167` vs `+0.167` in `sub23`, consistent with `hEOG_L` electrode pops dominating horizontal variance.
- **50 extra `Rest → Rest` markers:** Inter-marker spacing is `10.07–10.66 s` (`6.04 s` rest+cue + `4.03 s` trial slot), accounting for `150 movement + 150 post-move Rest + 50 extra Rest = 350` `mrk` entries.
- **Recommendation for Subject 12:** Keep all trials in the export (never delete silently), retain the `HEOG_EXTREME_AMP_REVIEW` / `HEOG_MAD_OUTLIER_REVIEW` review flags for `hEOG_L` pop trials (especially minutes 15–20), and run sensitivity analyses both with and without those flagged trials during downstream decoding.
