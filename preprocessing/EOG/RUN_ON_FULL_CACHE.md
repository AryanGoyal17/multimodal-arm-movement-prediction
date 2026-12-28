# RUN_ON_FULL_CACHE.md — Instructions Once Real GigaDB 100788 EOG Files Are Available

## Exact Files Needed From the Dataset / Team

1. **Continuous 4-electrode EOG recordings** for `realMove` (motor execution), **not** 60-channel EEG-only caches (`eeg_250hz.npy`). Accepted formats:
   - BrainVision groups: `.vhdr` + `.vmrk` + `.eeg`
   - EOG-inclusive NumPy exports (`.npz`/`.npy`) with sidecar `.json` containing `channels`, `native_hz`, `units`, `orientation`, `context: "continuous"`, and `markers`
   - MATLAB `.mat` (v5/v7 or HDF5 v7.3) — once field names and schema are confirmed from the actual files
2. **Channel & calibration metadata** verifying which column corresponds to `EOG1`, `EOG2`, `EOG3`, `EOG4` (per Jeong et al. Figure 4), reference electrode, and physical units (`V`, `mV`, or `µV`).
3. **Marker dictionary** confirming whether event markers denote instruction cue or movement execution onset, time units (`sample`, `ms`, or `s`), and 0-based vs 1-based indexing.
4. **Optional team EEG trial table** (`--trial-root`) with `trial_uid` and `onset_250` (or `exec_start_s`) for cross-modal clock alignment auditing (`≤ 4 ms` tolerance).

## Execution Steps

```bash
cd "/Users/shreyakhosla/Desktop/study stuff/exo/EOG_Project/preprocessing/eog"

# Step 1: Inventory real recordings (strictly read-only on <REAL_DATA_DIR>)
python -m exo_eog.cli inspect --source "<REAL_DATA_DIR>" --config configs/eog.yaml

# Step 2: Update configs/eog.yaml source.{units, electrode_map, marker_schema, time_origin} from verified headers

# Step 3: Run ONE Session 1 pilot recording and visually review all 10 figures in reports/figures/real_pilot/
python -m exo_eog.cli pilot --source "<REAL_DATA_DIR>" --recording "<SES1_PILOT_ID>" --config configs/eog.yaml --out outputs/real_pilot --figures-dir reports/figures/real_pilot --trial-root "<EEG_TRIAL_TABLES>"
python -m exo_eog.cli verify --run outputs/real_pilot --out-csv reports/verification_real_pilot.csv

# Step 4: Freeze config parameters, then run full realMove batch
./scripts/run_eog_pipeline.sh "<REAL_DATA_DIR>" "outputs/real_full_run" configs/eog.yaml
```
