# EEG 250 Hz cache verification

- Run: 2026-12-14T10:51:59 (full), elapsed 1358.3 min; log `verify_20261213_121330.log`
- Index rows 450; not OK 0; missing cache dirs 0; grid missing 0, extra 0
- Recordings checked: 450; PASS 450; FAIL 0

## Fixed thresholds
- Welch PSD (Hann, 4 s segments, 50 % overlap), 0.5-95.0 Hz: per-channel median |dB diff| <= 0.2, over bins where the original PSD is >= 20 dB above the cache quantization floor scale^2/(12*125) (user decision 2026-12-13: the original is low-passed at ~45 Hz, so higher bins hold only quantization noise); < 20 usable bins = fail
- PSD bins excluded per channel: median 185, max 212 of 379; highest frequency used: median 48.75 Hz
- Time domain vs FFT band-limit reference (ideal low-pass < 125 Hz after removing the end-to-end line, then x[10k]); same zero-phase 0.5-90.0 Hz band-pass on both; first/last 2 s excluded: r >= 0.9999, rel RMS <= 0.01
- Band-pass: Butterworth order 4 high-pass 0.5 Hz, sosfiltfilt (zero-phase, effective order 8); 201-tap equiripple FIR, pass 0-90 Hz, stop 100-125 Hz, applied centred (zero-phase) (LP ripple 0.0000 dB, stop 138.8 dB; total gain 2-90 Hz >= -0.000 dB)
- Zero-variance rule: zero-RMS reference channel passes only if the cache channel is also zero; zero PSD bins fail.

## Results over all checked channels
- channels: 27000; failing: 0
- PSD median |diff|: max 0.0166 dB, median 0.0112 dB
- correlation: min 0.9999679
- relative RMS error: max 0.00814, median 0.00102

## reference_raw
- EEG_session1_sub14_multigrasp_realMove.mat (595,313,462 bytes): OK 2ca80cb6172ed61d71b18a9bf64df4ffb25cabf7f693627593268f2e1f2d8649
- EEG_session1_sub16_multigrasp_realMove.mat (580,817,944 bytes): OK 87304861fd0f712942b95d4515762d4887ad064b5d1d2c74650e2ccc49113dc3
- EEG_session1_sub1_reaching_MI.mat (1,070,650,796 bytes): OK b4d504e0fed1af58b71cd8e062e257feeb866a86ac42f238a7720234c1b163a7
- EEG_session1_sub1_reaching_realMove.mat (930,266,203 bytes): OK c2bfba368a75508240f6d107d35d7835b5b3da8778ec61c9acae1d8e0cb2bb2b
- EEG_session2_sub2_twist_reaMove.mat (285,342,425 bytes): OK 865091366c9cf9a0e29b557527ea55eaa51474eef9f33186ed2d6cb8c79aa509

## Global issues
- none

## Failing recordings

**VERIFY PASSED 450/450**
