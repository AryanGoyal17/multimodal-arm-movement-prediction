# Decimation filter (2500 Hz -> 250 Hz)

Design: linear-phase FIR, Parks-McClellan equiripple (`scipy.signal.remez`), 441 taps (odd, symmetric,
type I), bands [0, 100] Hz pass / [125, 1250] Hz stop, weights (1.0, 60.0), normalised to DC gain 1.
Applied as `scipy.signal.resample_poly(x, 1, 10, axis=0, window=h, padtype='line')` on physical-unit
float64 data, one channel at a time. Coefficients and response: `decimation_filter.npz`
(h, freq_hz, mag_db). sha256 of h (little-endian float64): `b520e7b04da6bf5eb65e6f4e19634d68a0e93394cdedb43e9110ed7d1f7722c3`.

| quantity | spec | measured (2^20-point freqz) |
|---|---|---|
| passband ripple 0-100 Hz, peak-to-peak | <= 0.1 dB | 0.0200 dB (max abs dev 0.0199 dB) |
| stopband attenuation >= 125 Hz | >= 80 dB | 94.29 dB |
| -3 dB / -6 dB frequency | - | 107.81 / 110.31 Hz |
| group delay | - | 220 samples at 2500 Hz (compensated by resample_poly) |

## Alignment
All indices are **0-based**: cache sample k corresponds to original sample 10k (MATLAB 1-based: cache
k+1 <-> original 10k+1). The cache has ceil(T/10) samples. resample_poly compensates the filter's group
delay exactly (odd symmetric h). Checked numerically: an impulse at original sample 10m peaks at cache
sample m (True); output length ceil(n/10) (True);
unit tones at 7.3/45/90 Hz satisfy max|y[k] - x[10k]| = 2.27e-03.
A one-sample misalignment at 90 Hz would give an error of about 0.23.

Edges: padtype='line' extends the signal linearly; the first/last 220 original
samples (~88 ms) are affected by the extension.

## Quantization
Cache value = rint(y / resolution_cache) as int16, resolution_cache = 2 x nfo.resolution (per channel).
Max error <= resolution_cache/2 = nfo.resolution. If any value of a recording falls outside [-32768, 32767],
that recording is stored as float32 physical values instead (flagged FLOAT32 in the index). Values are never clipped.
