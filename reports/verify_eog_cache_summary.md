# EOG lossless cache verification

- Run: 2026-12-14T21:33:03 (full); elapsed 8.5 min; tools/verify_lossless.py (independent of the converter)
- Archive: gzip CRC MISMATCH: stored 0x8155fba5 computed 0x138b71c0 (ISIZE OK); MD5 e9f39854a968dbb96723c731fc4ff3ee vs published 5bfeec2eac0ecb66c342318a11d62f11: MISMATCH
- Grid/index: 450 ids, all OK
- Documented exception: EOG-GIGADB-SERVED-2026-12-14: served MD5 True, gzip CRC pair True, documented damaged recordings pass the partial check True, no other damage entries True -> ARCHIVE ACCEPTED UNDER THE DOCUMENTED EXCEPTION
  - sub03_ses1_reaching_MI: ch1: own decode 9277441 samples before the zlib error, stored valid 9276807: prefix equal True, masked part sentinel only True, mask exact True, info True, index True
  - sub03_ses2_reaching_MI: ch3: own decode 1790769 samples before the zlib error, stored valid 34: prefix equal True, masked part sentinel only True, mask exact True, info True, index True
- Checks per recording: c1_files, c1_hashes, c2_signal, c3_meta, c3_markers, c4_eeg_T, c4_eeg_mrk, c4_trial_cues
  - c1_files: 450/450 pass
  - c1_hashes: 450/450 pass
  - c2_signal: 450/450 pass
  - c3_meta: 450/450 pass
  - c3_markers: 450/450 pass
  - c4_eeg_T: 450/450 pass
  - c4_eeg_mrk: 450/450 pass
  - c4_trial_cues: 450/450 pass
- Same mrk in the other modality's cache (EMG): identical: 450

## Cross-modal disagreements (EEG vs EOG)

- none

## EOG vs EMG mrk disagreements

- none (or other cache not present)

EOG VERIFY PASSED 450/450
