# FINAL_EOG_PIPELINE.md — `EOG_PREPROCESSING_V1.0` Architecture & Spec

**Config:** `configs/eog_final_v1.yaml` · **Entry point:** `python scripts/run_final_eog.py`

1. Load BBCI folder (`signal.npy`, `info.json`, `markers.csv`); verify SHA-256 checksum.
2. Convert `int16 → float64 × resolution[k]` (µV by BBCI convention).
3. Raw QC (MAD, flatlines ≥1 s, gaps) & Welch PSD (4 s Hann, 50% overlap).
4. Bipolar derivation: `HEOG = hEOG_L − hEOG_R`, `VEOG = vEOG_U − vEOG_D`.
5. 4th-order Butterworth bandpass (`0.1–30.0 Hz`), double-pass SOS (`padtype="odd"`), measured guard (`12.081 s`, 99.9% impulse radius `1.755 s`).
6. No additional baseline subtraction after bandpass filtering.
7. Adaptive MAD blink detection on VEOG (`k = 4.0`, width `0.06–0.60 s`, distance `0.20 s`, margin `0.05 s`) → mask only.
8. Native 2500 Hz first-derivative spike detector (`max(10×MAD, 50,000 µV/s)`, dilation `0.05 s`).
9. `±1.755 s` filter impulse-ringing contamination mask around detected pops.
10. Linear 1.0 s moving-RMS MAD detector (`k = 8.0`).
11. Local ceiling plateau detector (`≥0.25 s`, `|x|≥2000 µV`, `|dx/dt|≤500 µV/s`, `std≤25 µV`).
12. Anti-aliased polyphase resampling (`2500 → 250 Hz`, `up=1, down=10`, Kaiser `β=5.0`).
13. Event-based 4 s segmentation (`[0, 4.0) s`, `onset_250 = floor(t * 250 + 0.5)`, `(2, 1000)` `float32`).
14. Reproducible 3-tier QC: `PASS` / `REVIEW` / `FAIL` (all 700 rows preserved, unnormalised µV).
15. Export `epochs.npz`, `trials.csv`, `metadata.json`, `version_manifest.json`, and 12× 300 DPI figures.
