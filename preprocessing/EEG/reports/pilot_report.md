# EEG preprocessing v1: stage 1 pilot report

Subjects [23, 12, 3], sessions [1, 2], 36 recordings. Config hash `e817d29c5b090465`. Step 0: `step0_checks.md`. Tests: `tests.md`.

## Bad channels (sessions 1-2, fixed per subject)

| subject | bad (repaired) | n | > 6? | fail in one session only | channels failing in >= 1 recording (n of 12; rules) |
|---|---|---|---|---|---|
| sub03 | none | 0 | False | none | none |
| sub12 | none | 0 | False | none | Fp2 2 (amplitude 2) |
| sub23 | none | 0 | False | none | none |

Per-recording ranges (all 60 channels): smallest median window SD, neighbour-amplitude ratio range, lowest max-|r| with a neighbour, largest spike-window fraction:

- sub03: min SD 2.09 uV; ratio 0.30-1.75; min max-|r| 0.66; max spike fraction 0.0095
- sub12: min SD 1.69 uV; ratio 0.38-3.06; min max-|r| 0.73; max spike fraction 0.0039
- sub23: min SD 1.77 uV; ratio 0.31-2.37; min max-|r| 0.47; max spike fraction 0.0186

## Spike marking (usable windows of sessions 1-2)

Large V deflection = V window peak-to-peak above the subject's 90th percentile (so 10 % of all windows).

| subject | k | flagged cells % (good ch.) | windows with a flag % | flagged windows | of which large V | large V % | frontal share of flagged cells % |
|---|---|---|---|---|---|---|---|
| sub03 | 5 | 0.138 | 2.61 | 634 | 200 | 35.5 | 0.1 |
| sub03 | 6 | 0.053 | 1.33 | 322 | 119 | 41.2 | 0.0 |
| sub03 | 8 | 0.006 | 0.24 | 58 | 24 | 42.1 | 0.0 |
| sub12 | 5 | 0.058 | 1.32 | 357 | 180 | 50.4 | 0.0 |
| sub12 | 6 | 0.007 | 0.20 | 55 | 17 | 30.9 | 0.0 |
| sub12 | 8 | 0.000 | 0.00 | 0 | 0 | 0.0 | 0.0 |
| sub23 | 5 | 0.171 | 2.32 | 544 | 209 | 38.4 | 0.0 |
| sub23 | 6 | 0.080 | 1.20 | 282 | 123 | 43.6 | 0.0 |
| sub23 | 8 | 0.013 | 0.28 | 66 | 33 | 50.0 | 0.0 |

| subject | V p90 threshold (uV) | trials | spike in prep | spike in action | either | prep inside settling | eye-clean unavailable |
|---|---|---|---|---|---|---|---|
| sub03 | 465 | 2200 | 111 | 78 | 156 | 0 | 327 |
| sub12 | 975 | 2200 | 18 | 10 | 25 | 0 | 0 |
| sub23 | 627 | 2200 | 71 | 69 | 121 | 1 | 0 |

## Eye removal: learn on one session, test on the other

Correlation with V and H at the frontal channels (mean |r| over Fp1, AF7, AF3, AFz, Fp2, AF4, AF8), and % variance removed at C3/Cz/C4 (negative = the subtraction adds variance). Folds learn_sesX_test_sesX are the within-session (in-sample) reference; the cross-session folds are the check.

| subject | fold | mean abs r_V before -> after | mean abs r_H before -> after | var. removed broadband C3/Cz/C4 | below 3 Hz C3/Cz/C4 | 8-30 Hz C3/Cz/C4 |
|---|---|---|---|---|---|---|
| sub03 | learn_ses1_test_ses1 | 0.80 -> 0.00 | 0.30 -> 0.00 | 47.6/20.2/35.8 | 66.8/26.7/56.6 | 1.5/-3.0/1.1 |
| sub03 | learn_ses1_test_ses2 | 0.89 -> 0.16 | 0.12 -> 0.56 | -11.9/25.2/8.1 | -11.3/32.9/14.5 | -10.8/-3.6/-5.6 |
| sub03 | learn_ses2_test_ses1 | 0.80 -> 0.14 | 0.30 -> 0.39 | 32.1/19.7/24.6 | 44.8/25.9/39.0 | 0.0/-3.1/-0.5 |
| sub03 | learn_ses2_test_ses2 | 0.89 -> 0.00 | 0.12 -> 0.00 | 31.0/26.4/36.9 | 42.1/34.4/51.5 | -1.1/-3.5/-0.7 |
| sub12 | learn_ses1_test_ses1 | 0.78 -> 0.00 | 0.23 -> 0.00 | 19.3/11.3/39.2 | 19.1/10.7/41.3 | 1.3/0.3/0.3 |
| sub12 | learn_ses1_test_ses2 | 0.86 -> 0.46 | 0.30 -> 0.19 | 61.8/51.4/68.7 | 70.7/61.2/78.9 | 3.4/0.3/2.6 |
| sub12 | learn_ses2_test_ses1 | 0.78 -> 0.33 | 0.23 -> 0.11 | 13.9/8.7/35.8 | 13.5/7.8/37.6 | -0.4/-0.4/-0.7 |
| sub12 | learn_ses2_test_ses2 | 0.86 -> 0.00 | 0.30 -> 0.00 | 70.4/57.3/72.3 | 80.1/68.1/82.9 | 3.2/-0.5/2.5 |
| sub23 | learn_ses1_test_ses1 | 0.80 -> 0.00 | 0.19 -> 0.00 | 33.4/36.9/58.8 | 46.6/49.5/72.3 | 1.7/-0.7/4.6 |
| sub23 | learn_ses1_test_ses2 | 0.79 -> 0.19 | 0.11 -> 0.16 | 21.8/34.5/28.0 | 25.8/44.2/33.9 | 2.1/-0.6/1.7 |
| sub23 | learn_ses2_test_ses1 | 0.80 -> 0.18 | 0.19 -> 0.14 | 29.8/36.1/51.7 | 41.9/48.6/64.3 | 0.6/-0.4/3.4 |
| sub23 | learn_ses2_test_ses2 | 0.79 -> 0.00 | 0.11 -> 0.00 | 29.0/35.6/39.8 | 37.8/46.3/53.5 | 1.1/-0.3/2.2 |

Per frontal channel (r before -> after):

- sub03 learn_ses1_test_ses1: AF3 V +0.89->+0.00, H +0.19->+0.00; AF4 V +0.82->+0.00, H -0.39->-0.00; AF7 V +0.65->+0.00, H +0.46->+0.00; AF8 V +0.66->+0.00, H -0.60->-0.00; AFz V +0.91->+0.00, H -0.09->-0.00; Fp1 V +0.82->+0.00, H +0.07->-0.00; Fp2 V +0.88->+0.00, H -0.29->-0.00
- sub03 learn_ses1_test_ses2: AF3 V +0.93->-0.37, H +0.09->-0.60; AF4 V +0.89->+0.10, H -0.14->+0.68; AF7 V +0.79->+0.17, H +0.18->-0.64; AF8 V +0.76->-0.00, H -0.23->+0.79; AFz V +0.95->+0.06, H -0.04->+0.21; Fp1 V +0.93->-0.21, H +0.04->-0.31; Fp2 V +0.95->+0.20, H -0.09->+0.66
- sub03 learn_ses2_test_ses1: AF3 V +0.89->+0.30, H +0.19->+0.35; AF4 V +0.82->-0.10, H -0.39->-0.52; AF7 V +0.65->-0.20, H +0.46->+0.50; AF8 V +0.66->+0.03, H -0.60->-0.69; AFz V +0.91->-0.04, H -0.09->-0.11; Fp1 V +0.82->+0.12, H +0.07->+0.12; Fp2 V +0.88->-0.18, H -0.29->-0.45
- sub03 learn_ses2_test_ses2: AF3 V +0.93->+0.00, H +0.09->+0.00; AF4 V +0.89->+0.00, H -0.14->-0.00; AF7 V +0.79->+0.00, H +0.18->+0.00; AF8 V +0.76->+0.00, H -0.23->-0.00; AFz V +0.95->+0.00, H -0.04->-0.00; Fp1 V +0.93->+0.00, H +0.04->+0.00; Fp2 V +0.95->+0.00, H -0.09->-0.00
- sub12 learn_ses1_test_ses1: AF3 V +0.82->+0.00, H +0.23->+0.00; AF4 V +0.80->+0.00, H -0.21->-0.00; AF7 V +0.71->-0.00, H +0.46->+0.00; AF8 V +0.56->+0.00, H -0.50->+0.00; AFz V +0.84->+0.00, H +0.01->+0.00; Fp1 V +0.86->+0.00, H +0.13->-0.00; Fp2 V +0.85->-0.00, H -0.09->-0.00
- sub12 learn_ses1_test_ses2: AF3 V +0.93->+0.58, H +0.37->+0.28; AF4 V +0.86->+0.17, H -0.21->-0.14; AF7 V +0.81->+0.43, H +0.62->+0.38; AF8 V +0.64->+0.40, H -0.57->-0.28; AFz V +0.97->+0.43, H +0.10->+0.09; Fp1 V +0.98->+0.78, H +0.23->+0.15; Fp2 V +0.86->+0.41, H -0.01->+0.02
- sub12 learn_ses2_test_ses1: AF3 V +0.82->-0.37, H +0.23->-0.14; AF4 V +0.80->-0.14, H -0.21->+0.10; AF7 V +0.71->-0.26, H +0.46->-0.21; AF8 V +0.56->-0.32, H -0.50->+0.22; AFz V +0.84->-0.22, H +0.01->-0.03; Fp1 V +0.86->-0.50, H +0.13->-0.05; Fp2 V +0.85->-0.50, H -0.09->+0.01
- sub12 learn_ses2_test_ses2: AF3 V +0.93->-0.00, H +0.37->-0.00; AF4 V +0.86->+0.00, H -0.21->+0.00; AF7 V +0.81->+0.00, H +0.62->+0.00; AF8 V +0.64->+0.00, H -0.57->+0.00; AFz V +0.97->+0.00, H +0.10->+0.00; Fp1 V +0.98->+0.00, H +0.23->-0.00; Fp2 V +0.86->-0.00, H -0.01->+0.00
- sub23 learn_ses1_test_ses1: AF3 V +0.83->+0.00, H +0.32->+0.00; AF4 V +0.77->+0.00, H +0.08->+0.00; AF7 V +0.81->-0.00, H +0.18->-0.00; AF8 V +0.66->-0.00, H -0.25->+0.00; AFz V +0.83->-0.00, H +0.23->+0.00; Fp1 V +0.86->+0.00, H +0.25->-0.00; Fp2 V +0.86->-0.00, H +0.06->+0.00
- sub23 learn_ses1_test_ses2: AF3 V +0.81->-0.27, H +0.16->-0.28; AF4 V +0.79->+0.15, H +0.03->+0.07; AF7 V +0.80->-0.59, H +0.14->-0.03; AF8 V +0.65->+0.04, H -0.10->+0.35; AFz V +0.81->-0.04, H +0.09->-0.14; Fp1 V +0.83->-0.04, H +0.22->+0.05; Fp2 V +0.86->-0.20, H +0.04->+0.18
- sub23 learn_ses2_test_ses1: AF3 V +0.83->+0.28, H +0.32->+0.24; AF4 V +0.77->-0.17, H +0.08->-0.08; AF7 V +0.81->+0.45, H +0.18->+0.07; AF8 V +0.66->-0.08, H -0.25->-0.35; AFz V +0.83->+0.05, H +0.23->+0.12; Fp1 V +0.86->+0.04, H +0.25->-0.04; Fp2 V +0.86->+0.17, H +0.06->-0.11
- sub23 learn_ses2_test_ses2: AF3 V +0.81->+0.00, H +0.16->-0.00; AF4 V +0.79->+0.00, H +0.03->+0.00; AF7 V +0.80->-0.00, H +0.14->-0.00; AF8 V +0.65->-0.00, H -0.10->+0.00; AFz V +0.81->-0.00, H +0.09->-0.00; Fp1 V +0.83->+0.00, H +0.22->-0.00; Fp2 V +0.86->-0.00, H +0.04->+0.00

Eye-fit samples per session: sub03 {'1': 2998159, '2': 2087500}; sub12 {'1': 3812000, '2': 2931500}; sub23 {'1': 2902500, '2': 2882500}

Average blink at the V peak (pooled weights): sub23: 11784 blinks, V 308 uV, Fp1 127.1 -> 16.0 uV, Fp2 131.5 -> 18.4 uV; sub12: 12016 blinks, V 541 uV, Fp1 194.9 -> 25.1 uV, Fp2 220.2 -> 35.9 uV; sub03: 8615 blinks, V 216 uV, Fp1 92.3 -> 3.0 uV, Fp2 96.4 -> 3.9 uV

## Tests

Required 7/7, additional 7/7 (details in `tests.md`).

- PASS 1 causality (full vs first 60 %)
- PASS 2 two runs give identical hashes
- PASS 3 trial rows in = out, original columns unchanged
- PASS 4 mean over 61 channels is zero
- PASS 5 no NaN in saved EEG; missing EOG -> NaN only in eye-cleaned output
- PASS 6 injected eye signal recovered
- PASS 7 no session-3 signal file opened
- PASS to_250hz impulse
- PASS to_250hz step
- PASS to_250hz gap / missing end
- PASS to_250hz reproduces the EEG cache
- PASS EEG loader vs np.load + scale
- PASS bad-channel rules fire on injected faults
- PASS spherical-spline repair (leave-one-out)

## Run time and size

Pilot: 36 recordings, 19,121,290 samples at 250 Hz; first run 8.8 min ({'sub23': 159.2, 'sub12': 194.9, 'sub03': 170.9} s per subject), verify run 7.3 min; output 4.69 GB in 193 files.
Estimate for all 450 recordings (236,384,090 samples, linear in samples): run 1.8 h, output 58.0 GB (step 0d: 58.0 GB; free on D: 160 GB).

## Figures

- `fig_example_20s.png`: {"recording": "sub23_ses1_reaching_realMove", "start_s": 14.048, "n_blinks_in_window": 15}
- `fig_psd.png`, `fig_blink_average.png`
