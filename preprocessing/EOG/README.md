# README.md — `EOG_PREPROCESSING_V1.0` (`exo_eog`)

Frozen, verified EOG preprocessing pipeline for **Jeong et al. (2020), GigaDB 100788** (motor execution `realMove` only). Outputs unnormalised `float32` µV epochs `(N, 2, 1000)` in `[HEOG, VEOG]` order at `250 Hz`.

## Key Locations

- **Final implementation:** `src/exo_eog/` (`io_eog.py`, `signal.py`, `events.py`, `quality.py`, `validation.py`, `qc_refinement.py`, `optimisation.py`, `export.py`, `config.py`, `cli.py`)
- **Final frozen configuration:** `configs/eog_final_v1.yaml` *(earlier `configs/eog.yaml` preserved untouched)*
- **Single-command runner:** `scripts/run_final_eog.py`
- **Final preprocessed data:** `outputs/final_eog_v1/<recording_id>/` (`epochs.npz`, `trials.csv`, `metadata.json`, `../version_manifest.json`)
- **Final research figures (12 × 300 DPI):** `reports/final_eog_v1/figures/`
- **Final reports & summaries:** `FINAL_EOG_PREPROCESSING_REPORT.md`, `FINAL_EOG_PIPELINE.md`, `FINAL_VERIFICATION_REPORT.md`, `FINAL_HANDOFF.md`, `reports/final_eog_v1/final_trial_quality.csv`, `reports/final_eog_v1/final_recording_summary.csv`

## Execute Final Pipeline

```bash
cd "/Users/shreyakhosla/Desktop/study stuff/exo/EOG_Project/preprocessing/eog"
python -m pip install --no-build-isolation --no-deps -e .
python -m pytest -q
python scripts/run_final_eog.py
```

## Interpreting Quality Flags

- `PASS` (`is_pass=True`): Clean waveform meeting all technical and morphological criteria (`549/700`, `78.43%`).
- `REVIEW` (`review=True`): Technically intact with ambiguous/elevated ocular or local-burst flags (`142/700`, `20.29%`). Kept distinguishable for sensitivity analysis.
- `FAIL` (`valid=False`): Severe corruption — plateau saturation, severe electrode pop, or 12.081 s edge guard (`9/700`, `1.29%`). Preserved as explicit records; never silently deleted.

## Loading Final Exported Arrays

```python
import numpy as np
with np.load("outputs/final_eog_v1/sub23_ses1_reaching_realMove/epochs.npz", allow_pickle=False) as z:
    X_uv = z["X_uv"]            # (300, 2, 1000) float32 unnormalised uV
    qc_tier = z["qc_tier"]      # 'PASS' | 'REVIEW' | 'FAIL'
    blink_mask = z["blink_mask"]
    artifact_mask = z["artifact_mask"]
    plateau_mask = z["plateau_mask"]
    trial_uid = z["trial_uid"]
```
