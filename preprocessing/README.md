# preprocessing

Preprocessing of the verified caches (`data/cache/`) into analysis-ready signals. One folder per modality.

| path | content |
|---|---|
| `to_250hz.py` | the shared 2500 Hz -> 250 Hz decimation (the EEG cache's 441-tap FIR and alignment, imported from `tools/convert_eeg.py`; NaN-aware). EMG and EOG must use it. |
| `EEG/` | EEG pipeline (v1): code, `config.yaml`, tests, reports. See `EEG/README.md`. |
| `EMG/` | placeholder (to be filled by a teammate) |
| `EOG/` | placeholder (to be filled by a teammate) |

## Shared rules

- The caches are read-only. Outputs go under `data/processed/<name>/` (git-ignored by the `data/` rule).
- Causal filters only (`scipy.signal.sosfilt`); no `filtfilt` or other zero-phase filtering. The only look-ahead in
  the data is the decimation FIR's 88 ms (220 samples at 2500 Hz), shared by all modalities through `to_250hz.py`.
- Every number lives in the modality's config file; unexpected input stops the run with an error.
- Never drop trials. Carry every existing trial flag through unchanged; add new flags as new columns.
- Missing samples stay missing (NaN), never filled. `tools/load_data.py` is the loader for EMG/EOG and the tables.
- Subject-level settings come only from the sessions allowed at that stage; signals of a held-out session are never
  opened (asserted in code).
- Time base: 0-based 250 Hz sample k = 2500 Hz sample 10k (the cache convention); `trials.csv` `cue_sample_250`.
- Run Python as `.\.venv\Scripts\python.exe -I -u <script>`; the EEG code also needs PyYAML and matplotlib
  (pinned in `requirements.txt`).
