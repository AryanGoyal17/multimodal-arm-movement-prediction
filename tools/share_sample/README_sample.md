# EXO project: EMG and EOG sample (data-v1)

A small sample of our EMG and EOG data for building and testing the preprocessing pipeline before we run it on
everything. The files are exact byte-for-byte copies from the project's verified data cache (data version
`data-v1`). Nothing in them has been filtered, resampled or cleaned.

Source dataset: Jeong et al. 2020, *GigaScience* 9(10), giaa098, GigaDB 100788 (https://doi.org/10.5524/100788).
Check the dataset's licence on its GigaDB page before you pass any of this on outside the team.

## Data notes

1. **EMG offsets.** EMG_1–EMG_6 carry large DC offsets that differ per recording and channel (about −19 mV to
   +22 mV), so in many recordings, including all EMG in this sample, they are never negative. In other recordings
   they are. Our check on sessions 1–2 points to **raw EMG with a DC offset, not rectified**:
   - The authors' one raw recording shows the same offsets in the amplifier data.
   - The mean does not change between rest and action.
   - In real movement, 20–45 Hz power roughly doubles while the offset stays put.
   - The few values near 0 at the start of each file come from the authors' filter starting from zero.

   This is still to be confirmed against RawData. Do not design EMG processing steps until it is resolved.
2. **EOG pairing.** The file labels agree with the physiology: horizontal = `hEOG_L`/`hEOG_R`, vertical =
   `vEOG_U`/`vEOG_D`. Each pair moves in mirror image, and the vertical pair does so in every recording checked.
   The paper calls "EOG1 and EOG4" horizontal, but that does not match GigaDB's numbering of channels 32–35
   (EOG_1–EOG_4 = hEOG_L, hEOG_R, vEOG_U, vEOG_D). Use the file labels.
3. EMG_ref shows large artefact excursions in sub12_ses1_twist (realMove and MI); it is a noise/control channel, not a muscle.

## What is in the sample

- **1 subject, session 1: sub23.** Its 6 recordings are reaching, multigrasp and twist, each as real movement (ME,
  `realMove` in the file names) and as motor imagery (MI). Each of the 6 is included as EMG and as EOG (12 recordings).
- **1 extra EOG recording with a dead channel: `sub03_ses2_reaching_MI`.** Its vEOG_U channel holds real data only
  for samples 0–33 (the first 34 samples, about 14 ms). All later samples of that channel are missing. It is there
  so that you can test masking (see "The sub03 mask" below).
- **1 extra recording with unlabeled intervals and late trials: `sub12_ses1_multigrasp_realMove`, EMG and EOG.**
  It has 50 unlabeled intervals and 6 `late_end` trials. Use it to test that rest/baseline windows avoid unlabeled
  intervals and that flags are carried through.
- `meta/`: the trial, segment and recording tables, limited to these 8 recordings, plus the class map.

Each recording is a **folder** (named by its recording id) with the cache's original files:

| file | content |
|---|---|
| `signal.npy` | the samples: int16, shape (time, channels), one column per channel |
| `info.json` | sampling rate, channel names, per-channel scale factor (`resolution`), provenance, file hashes |
| `markers.npz`, `markers.csv` | every original marker: position (`pos_orig`, 1-based sample at 2500 Hz) and code (`toe`) |
| `meta.npz` | every other variable of the original .mat file, stored losslessly |
| `channel_valid.npy` | only in `EOG/MI/sub03_ses2_reaching_MI/`: bool (time, channels), False = missing sample |

### How the recordings were chosen

The selection is code, not hand-picking: `tools/share_sample/` in the repo rebuilds this exact folder, byte for byte.

- **Subject.** The candidates were all subjects except sub03, sub06, sub14, sub16 and sub17, and except any subject
  with a subject-level flag. Only sub06 has one (`mi_emg_active` on all its MI recordings), and it is excluded
  anyway. That leaves 20 candidates: 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15, 18, 19, 20, 21, 22, 23, 24, 25.
  `numpy.random.default_rng(20261221).choice(...)` on that sorted list gives 23. Its session 1 was taken.
- **The sub03 recording** was chosen by hand as the one with a channel that is almost entirely missing.
- **The sub12 recording:** among sessions 1–2 of all subjects except sub06, the recording with the most unlabeled
  intervals that also has at least one `late_end` trial. Three recordings tie at 50 unlabeled intervals:
  sub12_ses1_multigrasp_realMove (6 late_end), sub12_ses1_multigrasp_MI (5) and sub16_ses1_multigrasp_realMove (2).
  The tie was broken by the most late_end trials.
- The selection code asserts that no session-3 recording is picked.

### Why session 3 is never shared

Session 3 is the held-out test set. Models are evaluated on it once, after every preprocessing and model choice is
frozen. Nobody looks at session-3 signals before then: choosing filter settings or thresholds after seeing them
would turn the test set into tuning data. The pipeline sees session 3 for the first time when the full dataset is
run through it.

## Folder layout

```
EXO-Project-Data/
  README.md
  MANIFEST.sha256              SHA-256 of every other file
  EMG/ME/  sub23_ses1_{reaching,multigrasp,twist}_realMove/   sub12_ses1_multigrasp_realMove/
  EMG/MI/  sub23_ses1_{reaching,multigrasp,twist}_MI/
  EOG/ME/  sub23_ses1_{reaching,multigrasp,twist}_realMove/   sub12_ses1_multigrasp_realMove/
  EOG/MI/  sub23_ses1_{reaching,multigrasp,twist}_MI/
           sub03_ses2_reaching_MI/          (dead vEOG_U channel)
  meta/
    files.csv                one row per recording folder: recording_id, modality, condition, task, subject,
                             session, relative_path
    recordings.csv           one row per recording (8): kept segment, EMG check results, emg_note, damaged_channels
    trials.csv               one row per trial (1,550)
    segments.csv             the Start/Stop segment of each recording (8, all KEPT)
    unlabeled_intervals.csv  stray code-8 intervals (50, all in sub12_ses1_multigrasp_realMove)
    class_map.csv            (task, cue_code) -> class_id 0-10 and class name (full table)
```

EMG and EOG of the same recording id come from the same session and share the same markers and the same time axis.

## How to load the data

Load the data only with `tools/load_data.py` from the project repo, at version
**`sample-v1`**. Do not re-implement the int16 scaling, the handling of missing samples
(−32768) or the table column types. These are easy to get subtly wrong, and every script must get them the same way.

- `load_recording(folder)` takes one recording folder, by path. It returns the signal as float64 in µV, with each
  channel's own scale factor applied and NaN at missing samples. It also returns the validity mask (False =
  missing; taken from `channel_valid.npy`, never from sample values), the sampling rate, the channel names in column
  order and the markers. It stops with an error if anything in the folder is inconsistent.
- `load_tables(root)` reads the five tables (`root` = this folder, its `meta/` folder, or the repo). It uses one
  fixed column-type map taken from the full tables, so a subset like this one gets exactly the same column types as
  the full data. Empty text stays "", empty numbers are NaN/NA, and `mi_emg_active_trial` is True/False/NA.

## How to check the download

`MANIFEST.sha256` lists the SHA-256 of every file except itself, with paths relative to this folder.

- Linux / macOS, from this folder: `sha256sum -c MANIFEST.sha256` (every line must say OK).
- Windows PowerShell, from this folder:

  ```powershell
  Get-Content MANIFEST.sha256 | ForEach-Object {
    $h, $p = $_ -split '  ', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLower() -ne $h) { "MISMATCH $p" }
  }
  ```
  No output means every file matches.

## Data dictionary

| | EMG | EOG |
|---|---|---|
| sampling rate | 2500 Hz (`info.json` → `signal.fs`) | 2500 Hz |
| stored as | int16, (time, 7) | int16, (time, 4) |
| channels, in column order | `EMG_1, EMG_2, EMG_3, EMG_4, EMG_5, EMG_6, EMG_ref` | `hEOG_L, hEOG_R, vEOG_U, vEOG_D` |
| units after loading | µV | µV |

- **Scale factors differ per channel and per recording.** `load_recording` applies each recording's own factors.
  The original amplifier step was 10 µV for EMG and 0.1 µV for EOG, and that coarse EMG step is still visible in
  the data.
- **EMG electrodes.** Jeong et al. 2020 (GigaScience 9(10), giaa098) place six EMG electrodes over extensor carpi
  ulnaris, extensor digitorum, flexor carpi radialis, flexor carpi ulnaris, biceps brachii and triceps brachii, and
  a seventh on the elbow over no muscle. We take EMG_ref to be that seventh electrode (our inference from the paper;
  the files do not say so). It is recorded like the other channels; treat it as a noise/control channel, not a
  muscle.
- **Which EMG channel is which muscle is not known.** The channel names in `info.json` (EMG_1 … EMG_6) do not identify
  the muscles, and the files do not give the channel-to-muscle mapping. Do not assume one.
- **EOG pairs** (from the channel names in the files): horizontal = `hEOG_L` and `hEOG_R`, vertical = `vEOG_U` and
  `vEOG_D`. Horizontal and vertical eye movement are usually taken as the differences `hEOG_L − hEOG_R` and
  `vEOG_U − vEOG_D`. If either channel of a pair is missing, the difference is missing too.
- **The authors already low-passed everything, causally.** Their conversion applied a Chebyshev type II low-pass
  (passband edge 42 Hz, stopband edge 49 Hz, order 10, forward only) to all channels. Consequences:
  - Usable content goes up to about 45 Hz; nothing above about 48 Hz is usable. This is not full-band EMG.
  - The filter delays the signals relative to the markers by about 15 ms at 10 Hz, 18 ms at 20 Hz, 27 ms at 30 Hz
    and 60–73 ms at 40–42 Hz. EMG, EOG and EEG are delayed equally, so they stay aligned with each other, but any
    latency measured from a marker includes this delay.

### Trial timing

- One row of `trials.csv` per trial. Use `class_id` / `class_name_canonical` (from `class_map.csv`, keyed by
  task + cue code). Never key on the cue code alone, because multigrasp reuses codes 11/21/61.
- **The cue marker is action onset.** In the signal the cue is at row `cue_sample_orig − 1` (`cue_sample_orig`
  is 1-based at 2500 Hz). The `*_250` columns are 250 Hz EEG indices: do not use them directly as EMG/EOG rows.
- **The action lasts 4 s**, until marker code 8 (rest). `cue_to_end_s` is the cue-to-code-8 time. To get the
  exact code-8 sample, take the first `toe == 8` marker after the cue.
- **The class was shown as text 3 s before the cue.** So cue − 3 s to cue is a preparation period: the subject
  already knows the class. It is not a neutral baseline. That pre-cue marker is not in the converted data.
- **Rest windows (provisional; the final choice is a pipeline config value):** reaching: code 8 + 2.0 s to + 3.9 s;
  multigrasp and twist: code 8 + 1.0 s to + 3.0 s. In ME recordings these can still contain the arm returning
  to rest in some trials.
- Use only the `KEPT` segment of each recording (`segments.csv`) for anything computed over a whole recording
  (normalisation, rest statistics). The kept segment ends about 2.0 s after the last trial's code 8, so the last
  trial's rest window runs past it: that trial has no usable rest window.

### Flags

Trial flags (`trials.csv`), with their counts in this sample (1,550 trials):

| flag | meaning | in this sample |
|---|---|---|
| `late_end` | cue to code 8 took longer than 4.2 s | 6 (all in sub12_ses1_multigrasp_realMove) |
| `window_clipped` | the window [cue − 2 s, cue + 8 s) runs past the kept segment or the recording | 8 (the last trial of each recording) |
| `mi_emg_active_trial` | MI trials only: the EMG showed activation (action RMS ≥ 2 × rest RMS in at least one of EMG_1–6, 20–45 Hz). Empty for every ME trial, and for MI trials where it could not be evaluated | True 17, False 829, empty 704 (700 ME + 4 MI). The 4 MI trials are the last trial of each MI recording: the kept segment ends 2.0 s after their code 8, before the end of the rest window used for this flag |
| `shared_recording` | the EEG file holds two runs (sub14, sub16, sub17 session 1 only) | 0 (all empty) |
| `condition_check` | `confirmed_EMG` on sub17 session-1 twist, whose ME/MI labels were checked with EMG | 0 (all empty) |

Recording flags (`recordings.csv`):

- `emg_note`: `ok`, or one or more of `mi_emg_active` (EMG active during MI), `condition_emg_ambiguous` (EMG does not
  separate ME from MI), `me_emg_weak` (little EMG during ME), `cue_display_lag` (late-ending trials also start
  moving late). In this sample all 8 are `ok`.
- `damaged_channels`: EOG channels with missing samples, as `eog:<channel>:<first valid>:<stop>` (0-based,
  stop exclusive). In this sample: `sub03_ses2_reaching_MI` → `eog:vEOG_U:0:34`.
- `n_late_end`, `shared_recording`, `condition_check`: per-recording versions of the trial flags.

**Unlabeled intervals** (`unlabeled_intervals.csv`) are stretches that start at a code-8 marker with no cue before
it, probably trials whose cue marker was lost in the authors' conversion. They may contain a real movement. They are
never used as rest, baseline or normalisation data. This sample has 50, all in `sub12_ses1_multigrasp_realMove`.

### The sub03 mask

In `EOG/MI/sub03_ses2_reaching_MI/`, the column `vEOG_U` (column 2) is valid for samples 0–33 only. The original
archive is damaged there. Missing samples are stored as −32768 and are False in `channel_valid.npy`.
`load_recording` turns them into NaN. The other three EOG channels, and this recording's EEG and EMG, are complete.
Nothing was filled in or reconstructed.

## Rules for the pipeline

1. **Causal processing only.** Never use `filtfilt` or any other zero-phase filter. MNE's `filter()` is zero-phase
   by default. Use `scipy.signal.sosfilt` with its state carried along (`zi`), or MNE IIR with `phase='forward'`.
2. **Filter the continuous recording first, then cut trials out of it.** Never filter individual trial snippets.
3. **Never fill masked samples** (no interpolation, no zeros, no means). Anything derived from a masked channel is
   masked as well, for example the vertical EOG difference `vEOG_U − vEOG_D` or a filter output that has seen a
   masked sample.
4. **A NaN entering a causal filter makes every later output NaN.** So filter each channel only over its valid
   span, and keep the mask.
5. **Rest and baseline windows must never overlap an unlabeled interval,** because it may contain a real movement
   whose cue code was dropped.
6. **Never drop flagged trials.** Keep every trial and carry every flag column through to the output unchanged.
7. **No numbers hand-tuned by looking at this one subject.** Per-subject quantities, such as EMG activation
   thresholds, are computed by code from that subject's rest windows in sessions 1–2.
8. **All parameters live in one config file.** That includes the sampling rate and every frequency band: full-band
   EMG of the same recordings (data-v2) will be added later, at a different bandwidth, and the pipeline must then
   work through config changes alone.

## Acceptance tests the pipeline must pass

1. **Causality:** process a full recording and also only its first 60 %. On the overlap, the outputs agree to
   1e-9 relative.
2. **Determinism:** two runs on the same input give identical output hashes.
3. **Trials:** trial rows in = trial rows out, with every flag column unchanged.
4. **Masks:** masked samples stay masked, everything derived from them is masked too, and no new NaNs appear
   anywhere else. (Use `EOG/MI/sub03_ses2_reaching_MI` for this.)
5. **Loud failure:** on any input it cannot handle (wrong shape, unknown channel, missing file, unexpected
   sampling rate, ...) it stops with a clear error. It never silently skips or guesses.
6. **data-v2:** it runs on the data-v2 files with config changes only, no code changes.
7. **Unlabeled intervals:** no rest or baseline window overlaps an unlabeled interval. (Use
   `sub12_ses1_multigrasp_realMove` for this.)
