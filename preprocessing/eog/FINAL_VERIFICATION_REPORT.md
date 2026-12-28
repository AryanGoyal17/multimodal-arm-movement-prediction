# FINAL_VERIFICATION_REPORT.md — `EOG_PREPROCESSING_V1.0`

- **Pytest suite:** `python -m pytest -q` → **`43 passed in 19.74s`** (incl. positive & negative local-plateau controls).
- **Independent raw-to-export reconstruction (`reports/final_eog_v1/final_independent_verification.csv`):**
  - `sub12_ses1_multigrasp_realMove`: **PASS** (`raw_sha256_match=True`, `ids_match=True`, `max_abs_err=0.0 µV`)
  - `sub23_ses1_multigrasp_realMove`: **PASS** (`raw_sha256_match=True`, `ids_match=True`, `max_abs_err=0.0 µV`)
  - `sub23_ses1_reaching_realMove`: **PASS** (`raw_sha256_match=True`, `ids_match=True`, `max_abs_err=0.0 µV`)
  - `sub23_ses1_twist_realMove`: **PASS** (`raw_sha256_match=True`, `ids_match=True`, `max_abs_err=0.0 µV`)
- **Stage checks:** Electrode mapping, per-channel resolution scaling, Butterworth double-pass response (`0.50` at `0.1/30 Hz`, `<0.004` at `60 Hz`), zero-phase lag, blink & artifact mask alignment, downsampling (`2500→250 Hz`), 1-based→0-based marker conversion, epoch boundaries `(2, 1000)`, trial reconciliation (`700 = 549 PASS + 142 REVIEW + 9 FAIL`), raw SHA-256 preservation, and deterministic exports all **PASS**.
- **Not claimed:** 100% blink/artifact detection accuracy, sensitivity, or specificity (no manual ground truth exists).
- **Full cryptographic manifest:** `reports/final_eog_v1/version_manifest.json` & `outputs/final_eog_v1/version_manifest.json`.
