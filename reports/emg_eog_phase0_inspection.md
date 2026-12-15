# Phase E0: EMG/EOG archive integrity, inventory and inspection (2026-12-14)

Scripts: `tools/inventory_emg_eog.py` (integrity + inventory + deep MAT check), `tools/inspect_emg_eog_members.py`
(structure, cross-modal check, EMG spectrum). Logs: `logs/inventory_{emg,eog}_console2.txt`, `logs/inspect_emg_eog.log`.
Per-archive details: `reports/{emg,eog}_archive_grid_check.md`; member tables: `inventory/{emg,eog}_archive_members.csv`.

## 1. Integrity and inventory

| | EMG | EOG |
|---|---|---|
| bytes | 20,944,135,490 (19.51 GiB, GigaDB 19.51) | 15,053,448,074 (14.02 GiB, GigaDB 14.02) |
| MD5 (ours) | `09a210a06a6771d58ec0d775c07a8321` | `e9f39854a968dbb96723c731fc4ff3ee` |
| MD5 (GigaDB `100788.md5` on the Wasabi mirror) | `09a210a06a6771d58ec0d775c07a8321` **match** | `5bfeec2eac0ecb66c342318a11d62f11` **MISMATCH** |
| SHA-256 (ours) | `8d5e4dea…d2d49a7514` | `a9177a87…e87b7ce2752b8b1fb1ee1327f50d7b31` |
| gzip | 1 member, CRC32 OK, ISIZE OK, raw EOF exact, no trailing bytes | 1 member, **CRC32 FAILED** (stored 0x8155fba5, computed 0x138b71c0), ISIZE OK (same length), raw EOF exact, no trailing bytes |
| tar | 451 members = 1 dir + 450 .mat, no tail data | same |
| deep MAT check (every miCOMPRESSED element inflated, Adler-32, structure ends at EOF) | 450/450 OK | **448/450**: `EOG_session2_sub3_reaching_MI.mat` element 5 (`ch3`) "invalid distance code"; `EOG_session1_sub3_reaching_MI.mat` element 3 (`ch1`) "invalid literal/lengths set" |
| grid | 450/450 after typo map | 450/450 after typo map |
| stream time (both in parallel, deep check) | 22.0 min | 14.6 min |

Conclusion: the local EOG archive is corrupted (different MD5 from the published one, same length, damage inside
two members' signal data). The EMG archive is bit-identical to the published file.

Typo: `{EMG,EOG}_ConvertedData/{EMG,EOG}_session2_sub2_twist_reaMove.mat` -> sub02_ses2_twist_realMove (same typo as the
EEG member). Evidence: it is the only missing grid cell; its whole `mrk` (pos, toe, y, className, misc) is identical to
EEG sub02_ses2_twist_realMove (cache meta.npz) and to the original EEG typo member in `data/reference_raw`, and nfo.T is
equal; against EEG sub02_ses2_twist_MI, T differs and 200/200 marker positions differ.

## 2. readme_100788.txt
It is the GigaDB dataset listing, not a data description: 25 subjects, 3 sessions, 60 EEG / 7 EMG / 4 EOG channels,
82,500 trials, CC0. It names other files not downloaded: `Readme.txt` ("dataset description and details of converted
data, raw data"), `Table1.csv` (description of raw and converted data), `RawData.tar.gz` (raw EEG/EMG/EOG),
`Scripts.tar.gz`, `Revision_code.tar.gz`. No units, codes, filter settings or known issues are given in it.

## 3. Structure (EMG: sub11_ses2_multigrasp_MI, sub15_ses3_reaching_MI, sub01_ses1_reaching_realMove, typo member;
EOG: sub09_ses2_twist_MI, sub04_ses3_reaching_realMove, sub01_ses1_reaching_realMove, typo member)
- Level-5 MAT (v5/v7, zlib-compressed variables), "MATLAB 5.0 MAT-file, Platform: PCWIN64", created March 2020.
- Variables: `mrk`, `mnt`, `nfo`, `ch1..ch7` (EMG) / `ch1..ch4` (EOG), `dat`; same in all 450 members of each archive
  (from the deep check's variable names).
- Signal: int16 (T, 1) per channel; fs = 2500 (nfo.fs = mrk.fs = dat.fs); n_samples = nfo.T.
- Channels (nfo.clab = mnt.clab = dat.clab): EMG `EMG_1 .. EMG_6, EMG_ref`; EOG `hEOG_L, hEOG_R, vEOG_U, vEOG_D`.
- Scale: nfo.resolution 1 x n_ch (per channel; = dat.resolution), unit not stated (uV by BBCI convention); EMG ~0.06-0.66,
  EOG ~0.011-0.044 per bit. As in EEG, each channel's max |sample| is exactly 32767 (BBCI scaling); no -32768.
- mnt.x/y/pos_3d are all NaN; nfo/dat.file = `F:\converted\{EMG|EOG}\...`.
- Markers: same structure as EEG (mrk.pos int samples at 2500 Hz, toe, y, className, misc with Start 13 / End 14).
- Numeric metadata are MATLAB class double stored compactly (uint8/uint16/int32), as in EEG.

## 4. Cross-modal (7 recordings)
For every inspected member: nfo.T equal to the EEG original T (= 10 x EEG cache length here, since these T are multiples
of 10; in general cache length = ceil(T/10)); the whole `mrk` struct identical to the EEG one; all trials.csv
cue_sample_orig present in mrk.pos; nfo.T/fs/length/nEpochs/nEvents/nClasses/className/format equal. Differences are
only the modality-specific fields: clab, resolution, file/title, mnt geometry. For sub01_ses1_reaching_realMove (EMG and
EOG) and the typo member, mrk is also identical to the original EEG .mat in `data/reference_raw`.

## 5. EMG spectrum (Welch, 2 s windows, median over the 7 channels)
- The converted EMG has the **same low-pass as the converted EEG/EOG**: relative to 20-30 Hz, about -3 dB at 35-40,
  -7 at 40-42, -13 at 42-44, -21 at 44-46, -32 at 46-48, -48 at 48-50 Hz. EEG and EOG of sub01_ses1_reaching_realMove show the same
  shape (-8/-9 dB at 40-42, -23/-25 at 44-46, -52/-54 at 48-50 Hz).
- Above that: a residual 100-250 Hz hump, 55-60 dB below the passband but 3-28 dB above the quantization floor
  (strongest in sub02_ses2_twist_realMove, up to ~500 Hz on some channels), then the quantization floor (measured
  floor = res^2/12/(fs/2) within 0.2-0.6 dB).
- Highest 10-Hz band with median PSD >= 20 dB above the floor: 50 Hz (4 recordings) / 220 Hz (sub02 twist realMove);
  >= 10 dB: 50-260 Hz.
- The EMG is not rectified but has large per-channel DC offsets (means ~3-15 mV, one channel mostly negative), while
  EEG/EOG are zero-mean.
- Consequence for later work: the converted EMG is useful only below ~45 Hz. Full-band EMG would need `RawData.tar.gz`.
