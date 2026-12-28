# FINAL_HANDOFF.md — `EOG_PREPROCESSING_V1.0`

**Status:** **`EOG_PREPROCESSING_V1.0` FINALISED** (partial study: 4 available real `ME` recordings, 700 trials).

## Quick Load Example (Python)

```python
import numpy as np, pandas as pd
d = "outputs/final_eog_v1/sub23_ses1_reaching_realMove"
with np.load(f"{d}/epochs.npz", allow_pickle=False) as z:
    X = z["X_uv"]            # float32 (N, 2, 1000), unnormalised uV, [HEOG, VEOG], 250 Hz
    is_pass = z["is_pass"]   # bool (N,) strict PASS
    valid = z["valid"]       # bool (N,) PASS + REVIEW (non-rejected)
    blink = z["blink_mask"]  # bool (N, 1000)
    art = z["artifact_mask"] # bool (N, 1000) deriv pop | plateau | ringing
    uids = z["trial_uid"]    # Unicode (N,) — join key for future EEG/EMG fusion
trials = pd.read_csv(f"{d}/trials.csv")
```

## Final Counts (`N = 700`)

- **`PASS`:** `549 (78.43%)` · **`REVIEW`:** `142 (20.29%)` · **`FAIL`:** `9 (1.29%)` · **Non-rejected:** `691 (98.71%)`
- **All 700 trial rows preserved** with `trial_uid`, `task_qualified_label`, `exec_start_s`, `onset_250`, `qc_tier`, and `qc_reasons`.
- **Single reproduce command:** `cd "/Users/shreyakhosla/Desktop/study stuff/exo/EOG_Project/preprocessing/eog" && python scripts/run_final_eog.py`
