# EOG_PREPROCESSING_V2.0 Verification Report

## Automated Test Suite
- **Command:** `python3 -m pytest -q`
- **Result:** **52 passed** (43 preserved V1.0 regression tests + 9 new V2.0 tests in `tests/test_eog_v2.py`)
- **V1.0 Integrity:** All V1.0 configs, scripts, outputs (`outputs/final_eog_v1/`), and reports (`reports/final_eog_v1/`) remain untouched.

## Real-Data Execution Summary (`scripts/run_eog_v2.py`)
- **ME Recordings Processed:** 4 (`sub12_ses1_multigrasp_realMove`, `sub23_ses1_multigrasp_realMove`, `sub23_ses1_reaching_realMove`, `sub23_ses1_twist_realMove`)
- **MI Recordings Processed:** 0 (`real_data/MI` directory not present on disk)
- **Subject 03:** Not present on disk (synthetic missing-data tests verified)
- **Total Trials Preserved:** 700 (`PASS`: 581, `REVIEW`: 106, `FAIL`: 13)
- **Total Duration:** 8,064.80 s (~2.24 h) at 250 Hz continuous `(number_of_samples, 2)` `[HEOG, VEOG]`
- **Shared Utilities:** `tools/load_data.py` and `preprocessing/to_250hz.py` were not present in the repository; hooks are implemented and verified via unit tests, and real-data execution used the lossless BBCI fallback (`BLOCKED_BY_MISSING_SHARED_UTILITY`).
