# V1.0 vs V2.0 Comparison

| Aspect | EOG_PREPROCESSING_V1.0 | EOG_PREPROCESSING_V2.0 |
| :--- | :--- | :--- |
| **Filtering** | Zero-phase `sosfiltfilt()` (future-dependent) | Causal forward-only `sosfilt()` (zero future leakage) |
| **Filter Guard** | Symmetric `12.081 s` guard, `1.755 s` ringing | Causal startup transient & forward-only ringing |
| **Moving RMS** | Centered/non-causal window, recording-wide MAD | Strictly trailing 1.0 s window, subject-frozen threshold |
| **Thresholds** | Per-recording MAD | Participant-specific from Sessions 1 & 2 only (Ses 3 held out) |
| **Saccade Detection** | Not separated | Dedicated causal HEOG detector preserving `+1` / `-1` |
| **Output Format** | Sliced 4 s epochs `(N_trials, 2, 1000)` | Continuous 250 Hz recording `(N_samples, 2)` `[HEOG, VEOG]` |
| **Shared Utilities** | Standalone BBCI loader & resampler | Hooks for `tools/load_data.py` & `preprocessing/to_250hz.py` |
| **ME/MI Support** | `realMove` (ME) only | Both ME (`realMove`) and MI (`motorImagery`) |
| **QC Counts (700 trials)** | PASS: 549, REVIEW: 142, FAIL: 9 | PASS: 581, REVIEW: 106, FAIL: 13 |
