# multimodal-arm-movement-prediction

## Status (hand-off for preprocessing, 2026-12-15)

All three caches cover the same 450 recordings (25 subjects x 3 sessions x 3 tasks x {realMove, MI}), with the
same recording ids `sub{NN}_ses{S}_{task}_{realMove|MI}` and the same markers.

| modality | cache | rate | recordings | size | verification | known issues |
|---|---|---|---|---|---|---|
| EEG (60 ch) | `data/cache/eeg_250hz/` | 250 Hz (decimated from 2500 Hz, linear-phase FIR, `reports/decimation_filter.md`) | 450 | 28.5 GB | **VERIFY PASSED 450/450** against the originals (PSD, correlation, RMS; `reports/verify_eeg_cache_summary.md`) | not bit-identical by design (decimated, int16 at scale 2 x `nfo.resolution`); 3 EEG recordings each hold two runs (sub14/sub16 ses1 multigrasp_MI + twist_realMove, sub17 ses1 twist realMove + MI): `shared_recording`, use each run's kept segment |
| EMG (7 ch) | `data/cache/emg_2500hz/` | 2500 Hz (lossless, int16 as stored) | 450 | 33.2 GB | **EMG VERIFY PASSED 450/450** bit for bit; archive MD5 and gzip CRC OK (`reports/verify_emg_cache_summary.md`) | EMG_ref is a recorded electrode, not a quiet reference; raw step 10 µV/LSB; per-recording EMG findings in `recordings.csv` `emg_note` |
| EOG (4 ch) | `data/cache/eog_2500hz/` | 2500 Hz (lossless, int16 as stored) | 450 | 19.1 GB | **EOG VERIFY PASSED 450/450** bit for bit, under the documented exception EOG-GIGADB-SERVED-2026-12-14 (`reports/verify_eog_cache_summary.md`) | GigaDB's archive fails its published MD5 and gzip CRC; 2 damaged channels (sub03 ses1 reaching_MI hEOG_L, sub03 ses2 reaching_MI vEOG_U) hold only their verified prefix, the rest is missing (`channel_valid.npy`, `damaged_channels`) |

All modalities: the source data were low-passed causally (~45 Hz Chebyshev II) by the authors, so signals lag the
markers by about 15–73 ms (10–42 Hz) (see "Known properties of the converted data" below).

Key files for a preprocessing script:

- `data/cache/eeg_250hz/trials.csv`: one row per trial (82,500): recording, class (`class_id`, `class_name_canonical`), cue sample (`cue_sample_orig` 1-based at 2500 Hz, `cue_sample_250` 0-based at 250 Hz), end (code 8) sample, kept segment, flags (`late_end`, `shared_recording`, `condition_check`, `window_clipped`, `mi_emg_active_trial`).
- `data/cache/eeg_250hz/segments.csv`: the Start/Stop segments of every recording; only the `KEPT` segment may be used for anything recording-level (normalisation, rest data).
- `data/cache/eeg_250hz/unlabeled_intervals.csv`: stray code-8 intervals without a cue; never use them as rest, baseline or normalisation data.
- `data/cache/recordings.csv`: one row per recording (450): kept segment bounds, E3 EMG metrics, `emg_note`, `damaged_channels` (missing EOG samples).
- `reports/class_map.csv`: the fixed map (task, cue_code) -> `class_id` 0–10 and canonical class name; never key on cue_code alone (multigrasp reuses 11/21/61).

Signals: `<cache>/sub{NN}/<recording_id>/signal.npy` (int16, time x channel; physical units via `info.json`), plus
`channel_valid.npy` for the two damaged EOG recordings. Definitions of every flag: `reports/trial_table_summary.md`.

Data preparation for a journal paper on EEG/EMG/EOG arm-movement prediction using GigaDB 100788
(Jeong et al. 2020): 25 subjects x 3 sessions x {reaching, multigrasp, twist} x {realMove, MI} = 450 EEG
recordings. This stage converts the EEG archive (`EEG_ConvertedData.tar.gz`, BBCI convert format,
60 ch int16, 2500 Hz) into a verified 250 Hz cache, audits all markers, and keeps a few original
members as reference. Once verification passes, the archive can be deleted.

## Dataset

Jeong et al. 2020, *GigaScience* 9(10), giaa098 (doi:10.1093/gigascience/giaa098); data: GigaDB, DOI
[10.5524/100788](https://doi.org/10.5524/100788). **The data are not in this repository.** Check the dataset's
licence on its GigaDB page (https://gigadb.org/dataset/100788) before using or redistributing anything derived from it.

Download the three converted archives into `data/archive/` and check their MD5 against GigaDB's `100788.md5`
(a copy is in `inventory/gigadb_100788.md5`, which also lists the optional files: `RawData.tar.gz`, `Scripts.tar.gz`,
`Readme.txt`, tables and figures). Base URL (GigaDB's Wasabi mirror):
`https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100788/`

| file | size | published MD5 |
|---|---|---|
| `EEG_ConvertedData.tar.gz` | 243.0 GB | `dca1ed83318c8351fe6e8506f2a3965d` |
| `EMG_ConvertedData.tar.gz` | 20.9 GB | `09a210a06a6771d58ec0d775c07a8321` |
| `EOG_ConvertedData.tar.gz` | 15.1 GB | `5bfeec2eac0ecb66c342318a11d62f11` |

```powershell
$B = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100788"
curl.exe -L -C - -o data\archive\EMG_ConvertedData.tar.gz "$B/EMG_ConvertedData.tar.gz"   # same for EEG, EOG
Get-FileHash -Algorithm MD5 data\archive\EMG_ConvertedData.tar.gz
```

- The EOG archive GigaDB serves does **not** match its published MD5 (known damage; accepted only under exception
  EOG-GIGADB-SERVED-2026-12-14, see `reports/gigadb_eog_issue.md` and `reports/eog_damage_assessment.md`).
- The EMG/EOG scripts read `data/archive/`. The four EEG scripts (`make_eeg_inventory.py`, `inspect_eeg_members.py`,
  `convert_eeg.py`, `verify_eeg_cache.py`) hard-code `ARCHIVE = D:\EXO-project\data\archive\EEG_ConvertedData.tar.gz`;
  edit that constant to point at your copy.

## Environment

Python 3.12 (3.12.10 used), Windows PowerShell 5.1. From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Reproduce from scratch

In this order (each step needs the outputs of the ones before it). Exact commands and run times of the long runs are
in `RUN_COMMANDS.md`; options of every script are in the Scripts table below.

1. Inventory: `make_eeg_inventory.py`, `inventory_emg_eog.py --modality emg|eog` (archive listings, 450-grid check).
2. Inspect: `inspect_eeg_members.py` (EEG Phase 0); `inspect_emg_eog_members.py` compares with the EEG cache, so run it after step 4.
3. Convert: `convert_eeg.py` (EEG -> 250 Hz cache).
4. Verify: `verify_eeg_cache.py` (must end with `VERIFY PASSED 450/450`).
5. Marker audit: `audit_markers.py`.
6. Trial table, pass 1 (pre-E3): `emg_e3_checks.py` takes its windows from `data/cache/eeg_250hz/trials.csv` and
   `segments.csv`, but `build_trial_table.py` installs nothing until the E3 outputs exist ("E3 inputs missing").
   The script has no pre-E3 mode, so copy `inventory/trials.csv` and `inventory/segments.csv` into
   `data/cache/eeg_250hz/`. This is equivalent: E3 reads only columns that E3 does not change (ids, `condition`,
   `cue_code`, `cue_sample_orig`, `cue_to_end_s`, `late_end`, KEPT segment bounds). A pre-E3 table lacks
   `mi_emg_active_trial`, has `condition_check = pending_EMG` instead of `confirmed_EMG` on sub17 ses1 twist, and
   has no `data/cache/recordings.csv` (E3 metrics, `emg_note`, `damaged_channels`).
7. Lossless EMG/EOG: `convert_lossless.py` then `verify_lossless.py`, each with `--modality emg`, then `--modality eog`.
8. EMG checks: `emg_e3_checks.py` (E3 condition and onset checks; needs step 6 and the EMG cache).
9. EOG damage assessment: `assess_eog_damage.py` (read-only on the EOG archive; evidence for the EOG exception).
10. Trial table, pass 2: `build_trial_table.py` (reads the marker audit, the E3 outputs and the EOG cache index;
    installs only if every check passes, including the E3 counts fixed in the script). Two passes suffice:
    pass 2 changes only E3-derived columns, which E3 does not read.

## Layout

| path | content | git |
|---|---|---|
| `tools/` | scripts (below) | tracked |
| `inventory/` | archive listings (`*_archive_members.csv`), cache index copies (`*_cache_index.csv`), trial-table copies (`trials`, `segments`, `unlabeled_intervals`, `recordings.csv`), EOG damage evidence, `gigadb_100788.md5` | tracked |
| `reports/` | inspection, filter spec, verification, marker-audit, E3 EMG and EOG damage reports, GigaDB notes, `class_map.csv`, `env_freeze.txt` | tracked |
| `reports/emg_condition_check_trials.csv` | E3 per-trial values (67.5 MB); regenerated by `tools/emg_e3_checks.py` (step 8 of "Reproduce from scratch") | ignored |
| `README.md`, `RUN_COMMANDS.md`, `requirements.txt`, `.gitignore`, `.gitattributes` | docs, exact commands for the long runs, pinned dependencies | tracked |
| `logs/` | run logs | ignored |
| `.venv/` | Python 3.12 virtual environment (`requirements.txt`) | ignored |
| `data/archive/` | the downloaded GigaDB archives | ignored |
| `data/cache/eeg_250hz/` | the cache: `sub{NN}/sub{NN}_ses{S}_{task}_{realMove\|MI}/` + `index.csv` | ignored |
| `data/cache/emg_2500hz/`, `data/cache/eog_2500hz/`, `data/cache/recordings.csv` | lossless EMG/EOG caches (same layout), per-recording table | ignored |
| `data/reference_raw/` | byte-identical original members (typo file, ses1 multigrasp realMove sub14/sub16, ses1 reaching sub01) | ignored |
| `data/tmp/` | scratch, cleaned by the scripts | ignored |

Per recording directory: `signal.npy` (int16, time x 60, memory-mappable; physical = value x
`scale_per_channel` from `info.json`, which is 2 x `nfo.resolution`), `meta.npz` (every non-signal variable
of the .mat, lossless, `allow_pickle=False`), `markers.npz`/`markers.csv` (original marker positions/codes
+ derived 250 Hz positions), `info.json` (provenance, scales, alignment, quantization stats, hashes).
Alignment: 0-based cache sample k = original sample 10k. Details: `reports/decimation_filter.md`.

## Scripts (run from the repo root)

Always run Python as `.\.venv\Scripts\python.exe -I -u <script>`.

| script | purpose |
|---|---|
| `tools/make_eeg_inventory.py` | streaming tar listing -> `inventory/eeg_archive_members.csv`, 450-grid check (`--reparse` re-parses the CSV only) |
| `tools/inspect_eeg_members.py` | Phase 0: extract the first N members to `data/tmp` and describe their structure |
| `tools/convert_eeg.py` | Phase 1: single streaming pass, convert to the 250 Hz cache, resumable (`--limit N`, `--workers`, `--min-free-gb`) |
| `tools/verify_eeg_cache.py` | Phase 2: independent re-stream + verification (`--limit N`, `--workers`); prints `VERIFY PASSED 450/450` or `VERIFY FAILED n/450` |
| `tools/audit_markers.py` | Phase 3: marker audit from the cache only |
| `tools/build_trial_table.py` | trial table (rules R1-R3, E3 EMG decisions, checks) -> `data/cache/eeg_250hz/{trials,segments,unlabeled_intervals}.csv`, `data/cache/recordings.csv`, copies in `inventory/`, `reports/trial_table_summary.md` |
| `tools/convert_lossless.py` | E1: lossless 2500 Hz EMG/EOG cache (`--modality emg|eog`, `--limit N`, `--workers`, `--min-free-gb`); int16 as stored, metadata lossless |
| `tools/verify_lossless.py` | E2: independent re-stream + bit-for-bit verification; prints `{EMG,EOG} VERIFY PASSED 450/450` or `... FAILED n/450` |
| `tools/emg_e3_checks.py` | E3: EMG condition and onset checks -> `reports/emg_condition_check*`, `reports/emg_onset_check*` |
| `tools/assess_eog_damage.py` | read-only EOG archive damage assessment: every MAT element, localization, valid prefix, resync -> `reports/eog_damage_assessment.md` |
| `tools/load_data.py` | **the** loader for downstream code: `load_recording(path)` (EMG/EOG recording folder -> float64 µV, NaN + validity mask from `channel_valid.npy`/`damaged_channels`, fs, channels, markers) and `load_tables(root)` (the five tables with one fixed dtype map from the full tables); raises `LoadError` on any inconsistency |
| `tools/test_load_data.py` | tests for `load_data.py` (`--sample-root <dir>`; `--scan` counts -32768/+32767 outside masks in the full EMG/EOG caches, report only) |
| `tools/share_sample/` | builds and checks the shareable EMG/EOG sample: `build_sample.py --data-version data-v1 --out-root <dir>` (selection in `selection.py`, README source `README_sample.md`, checks in `check_sample.py`) |

Trial-level rules: use only the KEPT segment of each recording (`segments.csv`) for anything recording-level;
never use `unlabeled_intervals.csv` as rest/baseline/normalisation data; locate epochs from the cue.
Classes: use `class_id` (0-10) / `class_name_canonical` from the fixed map in `reports/class_map.csv`, keyed by
(task, cue_code); never key on cue_code alone (multigrasp reuses 11/21/61). `class_name` keeps each file's own
spelling. sub17 ses1 twist realMove/MI (shared EEG) carry `condition_check = confirmed_EMG`: the EMG confirms the
authors' condition assignment (evidence in `reports/trial_table_summary.md`). `trials.csv` column `mi_emg_active_trial`
marks MI trials with EMG activation (empty for realMove trials and where the rule cannot be evaluated).
`data/cache/recordings.csv` has one row per recording with the kept segment, E3 EMG metrics, `emg_note`
(ok / mi_emg_active / condition_emg_ambiguous / me_emg_weak / cue_display_lag, defined in the trial table summary)
and `damaged_channels` (EOG channels with missing samples, see below).

The full-run commands are in `RUN_COMMANDS.md`. The archive is only ever read; no script writes outside this repository.

## Known properties of the converted data

From GigaDB's documentation and scripts (`reports/gigadb_docs_summary.md`) and the EMG checks
(`reports/emg_condition_check.md`, `reports/emg_onset_check.md`, `reports/emg_e3_interpretation.md`).

- **~45 Hz low-pass in all three modalities, causal.** The authors' `Data_Convert.m` applies a Chebyshev type II
  low-pass to the raw 2500 Hz data: `cheb2ord([42 49]/1250, 3, 40)` gives order 10, `cheby2(n, 50, Ws)`.
  - It is applied once, forward only (`filter`, not `filtfilt`), to EEG, EOG and EMG alike.
  - Attenuation is about −6 / −22 / −53 dB at 40–42 / 44–46 / 48–50 Hz; nothing above ~48 Hz is usable.
  - Phase lag: the signals are delayed relative to the markers by the filter's group delay, about 15 ms at 10 Hz,
    18 ms at 20 Hz, 27 ms at 30 Hz, 42 ms at 35 Hz and 60–73 ms at 40–42 Hz.
  - The lag is the same in all modalities, so cross-modal alignment is kept, but absolute latencies after a marker
    include it.
  - Checked on the authors' sample raw file (sub04 ses1 twist_MI): the causal model reproduces the converted EMG
    to 0.02–0.4 % rms (not bit-exact); a zero-phase model does not.
- **Units: µV.** physical = stored int16 × per-channel resolution. The raw recording had 0.1 µV/LSB for EEG and EOG,
  and 10 µV/LSB for EMG; the coarse EMG step is still in the converted EMG.
- **Dropped pre-cue S 9 / S 10.** In the raw files a class-specific marker (S 9 before S 91, S 10 before S101 in the
  twist sample) comes 3.00 s before each cue. The conversion keeps only the codes in its class list, so it is not in
  the converted markers or in `trials.csv`. The class is shown 3 s before the cue, so **cue − 3 s to cue is a
  preparation window, not a neutral baseline.**
- **EMG_ref** is an ordinary recorded electrode against the amplifier's common reference. It is not subtracted from
  EMG_1..EMG_6. The files do not give its site, but the paper (Jeong et al. 2020, GigaScience 9(10), giaa098) puts
  six EMG electrodes over forearm and upper-arm muscles and a seventh on the elbow, over no muscle; we take EMG_ref to
  be that one (our inference; `reports/gigadb_docs_summary.md`). The paper does not map EMG_1..EMG_6 to muscles. It
  reacts to movement like the muscle channels, so it is not a quiet reference.
- **Two damaged EOG channels (archive damage; documented exception EOG-GIGADB-SERVED-2026-12-14).** GigaDB serves
  an `EOG_ConvertedData.tar.gz` whose MD5 differs from the published one and whose gzip CRC fails. Exactly two
  variables are damaged (evidence: `reports/eog_damage_assessment.md`):
  - sub03_ses1_reaching_MI, ch1 = hEOG_L: valid samples 0–9,276,806 of 10,022,500; the rest is missing.
  - sub03_ses2_reaching_MI, ch3 = vEOG_U: valid samples 0–33 of 8,427,900; the rest is missing.
  - In the cache, missing samples hold −32768 (never a data value) and are False in `channel_valid.npy` (that file
    exists only for these two recordings). `damaged_channels` in the EOG index and in `recordings.csv` gives
    `eog:<label>:<valid_start>:<valid_stop>` (0-based samples, stop exclusive). Nothing is filled, interpolated or reconstructed; no trial or
    recording is dropped, and EEG/EMG of these recordings are complete. Any EOG-based step must apply the mask.
  - The rest of both channels can be recovered by restart decoding (hEOG_L samples 9,281,508–10,022,499; vEOG_U
    samples 618,468–8,427,899) but is deliberately not stored (decision 2026-12-15): the cache holds only
    checksum-verified data, and no checksum covers these tails, so they could be checked only structurally, not bit
    for bit. To be revisited with RawData (decision after 2026-12-21), which would restore both channels properly.
- **Stray code-8 markers** (code 8 with no preceding cue; `unlabeled_intervals.csv`) are consistent with trial slots
  whose cue code was dropped by the conversion (only RawData.tar.gz could confirm this). They stay unlabeled: never
  rest, baseline or normalisation data.
- **Rest window (provisional, task-specific; the final choice is made when we design preprocessing):**
  - reaching: code 8 + 2.0 s to + 3.9 s;
  - multigrasp and twist: code 8 + 1.0 s to + 3.0 s (inside the ~3 s rest; the code 8 → next pre-cue interval is
    3.02 s in the twist sample).
  - These skip most of the arm's return after the rest cue. In E3-B (11 realMove recordings), EMG returned to the
    pre-cue level a median 1.54 s after code 8 in reaching (78 % of trials later than 1.0 s), 0.14 s in multigrasp
    (32 %) and 0.83 s in twist (36 %).
  - ME rest windows can still contain the arm returning in some trials. Per-trial EMG (the 20–45 Hz band, as in E3)
    can flag those trials.

## Team

Aryan Goyal, Anant Kumar Gupta, Arjun Gagneja, Shreya Khosla, Bhavya Goyal, Swastik Kadyan.
Mentor: Sachin Kansal (Thapar Institute of Engineering and Technology, TIET).
