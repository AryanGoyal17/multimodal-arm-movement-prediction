# EOG_PREPROCESSING_V2.0 — Architecture & Specification

**Config:** `configs/eog_v2.yaml` · **Entry point:** `python3 scripts/run_eog_v2.py`

## Pipeline Summary
1. **Shared Loader Hook (`load_recording_v2`)**: Attempts `tools/load_data.py`; if unavailable, falls back to lossless BBCI loader (`exo_eog.io_eog.load_recording`) with status `BLOCKED_BY_MISSING_SHARED_UTILITY`. Never applies duplicate resolution scaling or whole-recording mean subtraction. Verifies and orders channels to `[hEOG_L, hEOG_R, vEOG_U, vEOG_D]`.
2. **Pre-Filter 4-Channel Artifact Inspection (`inspect_raw_artifacts_v2`)**: Runs on unfiltered calibrated channels before bipolar derivation: nonfinite gaps, 1 s flatlines, Welch PSD, ceiling plateaus (`|x|>=2000 uV`, `|dx/dt|<=500 uV/s`, `std<=25 uV`), electrode jumps (`>=400 uV`), and first-derivative spikes (`max(10*MAD, 50000 uV/s)`). Marks artifacts without deleting or interpolating samples.
3. **Bipolar Derivation (`derive_bipolar_v2`)**: `HEOG = hEOG_L - hEOG_R`, `VEOG = vEOG_U - vEOG_D`. Propagates invalid parent masks to derived bipolar channels.
4. **Causal Butterworth Bandpass Filtering (`causal_filter_runs`)**: 4th-order `0.1–30.0 Hz` SOS using forward-only `scipy.signal.sosfilt()` with steady-step initial state (`sosfilt_zi * seg[0]`). Resets filter state only at recording boundaries and missing-data gaps, marking causal startup transients after each reset.
5. **Person-Specific Threshold Calibration (`fit_subject_thresholds_v2`)**: Fits robust MAD thresholds separately per participant using **Sessions 1 and 2 only** (Session 3 strictly excluded). When Session 2 is unavailable, marks thresholds as `PROVISIONAL_SES1_ONLY`.
6. **Causal Ocular Event Detection**:
   - **Blinks (`detect_blinks_causal_v2`)**: Causal threshold-crossing detector on VEOG (`k=4.0`), recording onset, peak, confirmation sample, and detection latency separately.
   - **Horizontal Saccades (`detect_horizontal_saccades_causal_v2`)**: Causal first-derivative + amplitude excursion detector on HEOG preserving `+1` and `-1` directions.
7. **Causal Trailing Moving RMS & Ringing (`detect_causal_rms_bursts`, `causal_ringing_mask`)**: Strictly trailing 1.0 s window (`RMS[t] = sqrt(mean(x[t-W+1:t+1]^2))`), never crossing missing-data gaps.
8. **Shared Downsampling Hook (`downsample_to_250hz_v2`)**: Attempts `preprocessing/to_250hz.py`; if unavailable, falls back to anti-aliased polyphase resampling (`2500 -> 250 Hz`, Kaiser `beta=5.0`).
9. **Continuous 250 Hz Export**: Preserves full continuous recording `(number_of_samples, 2)` `[HEOG, VEOG]` without 4 s or 7 s epoch slicing, alongside event markers and all boolean masks.
10. **Non-Destructive 3-Tier QC (`evaluate_trial_qc_v2`)**: Evaluates `PASS`, `REVIEW`, and `FAIL` labels over marker-defined `[0, 4.0) s` windows as metadata labels only—preserving all 700 trials.
