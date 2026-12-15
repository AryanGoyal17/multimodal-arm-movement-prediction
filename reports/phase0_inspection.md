# Phase 0 inspection (2026-12-12)

Environment: Python 3.12.10 venv (`.venv`), numpy 2.5.5, scipy 1.18.1, h5py 3.16.0, pandas 3.1.2
(full list: `env_freeze.txt`). D: free space at start: 43.30 GB (43,297,103,872 bytes).

## Inventory (`inventory/eeg_archive_members.csv`, `reports/eeg_archive_grid_check.md`)
451 tar members = 1 directory entry + 450 `.mat` files, 242.97 GB uncompressed, stored in no
particular order. Grid 25 x 3 x 3 x 2 complete: 0 missing, 0 duplicates, 0 unparsed. The typo member
`EEG_session2_sub2_twist_reaMove.mat` is mapped to ses2/sub2/twist/realMove. Streaming pass: 21.5 min.

## Members inspected (first two files of the stream; tools/inspect_eeg_members.py)
1. `EEG_session3_sub25_twist_MI.mat` (266,339,815 bytes): 2,667,500 samples = 1067.00 s, 200 markers
2. `EEG_session2_sub20_reaching_MI.mat` (891,277,574 bytes): 9,014,400 samples = 3605.76 s, 600 markers

Both members have the same structure:
- MAT version: Level-5 v5/v7 (zlib-compressed variables), not v7.3/HDF5. Header "MATLAB 5.0 MAT-file, Platform: PCWIN64".
- Top-level variables: `mrk`, `mnt`, `nfo` (1x1 structs), `ch1`..`ch60` (int16, shape (T,1)), `dat` (1x1 struct).
- Sampling rate: `nfo.fs` = `mrk.fs` = `dat.fs` = 2500.
- Scale: `nfo.resolution` (1x60 double, **per channel**, about 0.0013-0.118 per bit; the unit is
  not stated in the file, µV by BBCI convention), duplicated in `dat.resolution`. `nfo.format` = 'int16'.
- Channels: `nfo.clab` = `mnt.clab` = `dat.clab`, 60 labels, Fp1, AF7, AF3, AFz, F7, ... PO8, O1, Oz, O2.
  The file itself does not link `chK` to `clab{K}`; that link is the BBCI convert-format convention.
- `nfo` fields: clab, fs, T (n_samples), nEpochs, length (seconds), format, resolution, file, nEvents, nClasses, className.
- `mnt` fields: x (60x1), y (60x1), pos_3d (3x60), clab (1x60 cell).
- `dat` fields: clab, fs, title, file, resolution.
- Markers `mrk`: pos (1xN, integer **sample indices at 2500 Hz**; 1-based by MATLAB/BBCI convention, max < T),
  toe (1xN event codes, e.g. 8, 11, 21, 31, 91, 101), fs, y (nClasses x N one-hot), className (1 x nClasses cell:
  twist = Left/Right/Rest; reaching = Forward/Backward/Left/Right/Up/Down/Rest), and misc (a struct with the
  same fields, holding Start(13)/End(14) markers).
- MATLAB classes: every numeric metadata field is **double** in MATLAB but stored compactly as uint8/uint16/int32
  (scipy `mat_dtype=False` shows the storage type; `mat_dtype=True` shows the MATLAB class).

## Blocking finding: int16 overflow at the original resolution
The BBCI converter chose each channel's resolution so that its largest |sample| maps exactly to 32767
(every channel has a ±32767 sample, usually exactly 1 sample). After the anti-alias filter + decimation,
values can overshoot slightly. Test with the planned filter (441-tap equiripple, resample_poly):
- member 1: 22/60 channels exceed int16 (max |q| = 32802.0)
- member 2: 13/60 channels exceed int16 (max |q| = 32794.9)

So under "re-quantize at the original resolution, else float32" almost every recording would become float32.
The estimated cache is ~29.4 GB as int16 and ~58.8 GB as float32, but D: has 43.3 GB free, so all-float32 does not fit.

## Decisions (user, 2026-12-12/13)
- Cache resolution = 2 x nfo.resolution for every channel (int16; max error <= original resolution);
  float32 only if even that overflows (flagged). In the 3-recording test, max |q| was about 16,400.
- reference_raw: multigrasp realMove only (3.46 GB), with sub01 as the subject without a known anomaly.
- Metadata stored with MATLAB classes (scipy `mat_dtype=True`).
- Verify PSD check: the original EEG is already low-passed at ~45 Hz (power falls about 5 orders of magnitude
  from 40 to 50 Hz; above that only the original's quantization noise, ~1e-7 uV^2/Hz). Any 250 Hz
  re-quantization raises that floor (+10 dB at 1x resolution, +16 dB at 2x), so the 0.2 dB median
  is evaluated only over bins where the original PSD is >= 20 dB above the cache quantization floor.

## reference_raw sizes (from the inventory)
typo file 0.29 GB; ses1 multigrasp sub14 realMove 0.60 / MI 1.17; sub16 realMove 0.58 / MI 1.13;
ses1 reaching sub1 realMove 0.93 / MI 1.07. Total with both conditions: 5.76 GB (> 4 GB).
Total with multigrasp realMove only: 3.46 GB.
