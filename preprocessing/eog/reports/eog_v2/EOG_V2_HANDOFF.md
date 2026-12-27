# EOG_PREPROCESSING_V2.0 Handoff

## One-Command Reproduction
```bash
cd "/Users/shreyakhosla/Desktop/study stuff/exo/EOG_Project/preprocessing/eog" && python3 scripts/run_eog_v2.py
```

## Outputs & Reports
- **Config:** `configs/eog_v2.yaml`
- **Continuous 250 Hz Outputs:** `outputs/eog_v2/<recording_id>/continuous_250hz.npz` (shape `(N, 2)` `[HEOG, VEOG]`), `events.csv`, `metadata.json`
- **Summaries:** `reports/eog_v2/recording_summary.csv`, `trial_quality.csv`, `subject_thresholds.csv`, `artifact_summary.csv`
- **Figures (300 DPI):** `reports/eog_v2/figures/` (`01_causal_filter_response.png` through `05_v1_vs_v2_qc_comparison.png`)

## Remaining Integration Steps
1. Place the team's `tools/load_data.py` and `preprocessing/to_250hz.py` at the project root (`EOG_Project/`); `run_eog_v2.py` will automatically invoke them.
2. Add MI recordings under `real_data/MI/` and Subject 03 / Sessions 2–3 recordings under `real_data/ME/` and `real_data/MI/`, then re-run `python3 scripts/run_eog_v2.py`.
3. Downstream model training can segment `[-3.0, +4.0)` s around `event_pos_250hz` directly from `continuous_250hz.npz` without modifying preprocessing.
