# EMG lossless cache verification

- Run: 2026-12-14T19:28:16 (full); elapsed 4.2 min; tools/verify_lossless.py (independent of the converter)
- Archive: gzip OK (gzip CRC32/ISIZE verified at EOF); MD5 09a210a06a6771d58ec0d775c07a8321 vs published 09a210a06a6771d58ec0d775c07a8321: MATCH
- Grid/index: 450 ids, all OK
- Checks per recording: c1_files, c1_hashes, c2_signal, c3_meta, c3_markers, c4_eeg_T, c4_eeg_mrk, c4_trial_cues
  - c1_files: 450/450 pass
  - c1_hashes: 450/450 pass
  - c2_signal: 450/450 pass
  - c3_meta: 450/450 pass
  - c3_markers: 450/450 pass
  - c4_eeg_T: 450/450 pass
  - c4_eeg_mrk: 450/450 pass
  - c4_trial_cues: 450/450 pass
- Same mrk in the other modality's cache (EOG): n/a: 450

## Cross-modal disagreements (EEG vs EMG)

- none

## EMG vs EOG mrk disagreements

- none (or other cache not present)

EMG VERIFY PASSED 450/450
