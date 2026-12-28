# EEG preprocessing v1

Stage 1 (pilot): sub23, sub12, sub03, sessions 1-2, all tasks, realMove and MI (36 recordings). Session-3 signals
are never opened (`run.forbidden_sessions`, checked in every loader and by a process-wide audit hook).
All numbers are in `config.yaml`; its hash is stored with every output.

Stage 2: all 25 subjects, steps 1-5 on all 450 recordings with the stage 1 settings unchanged (Part A), and a
comparison of eye-removal methods on sessions 1-2 (Part B). See [Stage 2](#stage-2) below.

Stage 3 (final): eye removal is computed when the EEG is loaded, with `eye_final.load_eeg_clean(recording, band)`:
slow band (causal low-pass 3 Hz) with C_120s, 8-30 Hz with D_300s. See [Stage 3](#stage-3-final-eye-removal) below.

> **In-sample r = 0 is not evidence.** Least-squares eye weights fitted on a session leave, by construction, zero
> correlation between the cleaned EEG and H/V *on that same session*. That number says nothing about new data.
> Only cross-session results (weights learned on one session, tested on the other) count; in-sample results are
> reported separately and never used to choose a method.

## Run (from the repo root)

```powershell
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\step0_checks.py          # step 0 -> reports/step0_checks.md
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_pipeline.py          # writes data/processed/eeg_v1/
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_pipeline.py --verify # 2nd run: recompute, compare sha256
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\tests\run_tests.py       # -> reports/tests.md
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\make_figures.py          # -> reports/fig_*.png
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\make_report.py           # -> reports/pilot_report.md
```
`run_pipeline.py` refuses to write into a non-empty output folder.

## Pipeline (same settings for realMove and MI)

1. Load the 250 Hz cache in µV, float64 (`eeg_io.load_eeg`; `tools/load_data.py` reads only EMG/EOG).
2. Causal Butterworth high-pass, order 2, 0.1 Hz (`sosfilt`, state started from the first sample). Settling time
   (step response below 1 %): 2054 samples = 8.216 s, excluded from every statistic.
3. Spikes (signal unchanged): log10 peak-to-peak in non-overlapping 1 s windows; limit per subject and channel =
   median + 6 x 1.4826 x MAD over the usable windows of sessions 1-2 (KEPT segment, after settling). Saved mask
   (windows x 60) and log-ptp; trial columns for the preparation (-3 to 0 s) and action (0 to +4 s) periods.
4. Bad channels: four rules per recording (almost no signal; amplitude far from the neighbours, the low side not
   applied within 30° of FCz; low correlation with all neighbours; spikes in many windows); bad = fails in more than
   half of the 12 settings recordings. Spherical-spline repair (Perrin 1989; m = 4, 7 terms) as one fixed 60 x 60
   matrix, positions = `mnt.pos_3d` of the source files, FCz (identically 0) used as a source point.
5. FCz appended as a zero channel (channel 61), average of the 61 channels subtracted.
6. Eye-removal weights per subject (not applied to the saved EEG): EOG -> `to_250hz` -> the same high-pass;
   H = hEOG_L - hEOG_R, V = vEOG_U - vEOG_D; least squares with intercept, sessions 1-2 pooled, settling, spike
   windows and missing EOG excluded. `eye.apply_eye_removal()` returns NaN and `eye_clean_available = False` where
   EOG is missing. Cross-session check: learn on one session, test on the other.
7. Save (float32, before eye removal), with channel names, rate, look-ahead (88 ms, from the cache's decimation),
   config hash, spike mask and the trial table (all original columns unchanged + new columns).

## Outputs (`data/processed/eeg_v1/`)

| file | content |
|---|---|
| `sub{NN}/<recording_id>/eeg.npy` | float32 (T, 61): 60 cache channels + FCz, average reference, µV |
| `.../spike_mask.npy`, `spike_logptp.npy` | bool / float32 (n_windows, 60), 1 s windows from sample 0 (last one partial) |
| `.../trials.csv` | the recording's rows of `trials.csv`, every original column as text, plus `hp_settling_overlap`, `spike_prep`, `spike_prep_n_channels`, `spike_action`, `spike_action_n_channels`, `eye_clean_available` |
| `.../info.json` | channels, fs, look-ahead, config hash, code hashes, settling, bad channels repaired, EOG availability, input and file sha256 |
| `sub{NN}/subject_settings.json` | spike limits (median, MAD, limit, k = 5/6/8 summary), bad channels with per-rule counts, repair sources, eye weights, cross-session check, trial counts |
| `sub{NN}/repair_matrix.npy`, `spike_limits.npy`, `eye_weights.npy` | the matrices (eye weights rows: intercept, H, V) |
| `manifest.json` | sha256 of every file, config and code hashes |

Trial flags: `spike_*` count only good channels (bad channels are repaired). `hp_settling_overlap` = the
preparation period starts inside the high-pass settling time. `eye_clean_available` = H and V exist over the whole
trial (-3 to +4 s).

## Code

`eeg_io.py` (config, loader, session guard), `filters.py`, `spikes.py`, `bad_channels.py`, `eye.py`, `pipeline.py`,
`run_pipeline.py`, `step0_checks.py`, `make_figures.py`, `make_report.py`, `tests/run_tests.py`.

## Stage 2

`config_stage2.yaml` is an overlay on `config.yaml`: it may set only the run scope, paths, extra test settings and
the Part B settings (`stage2.load_configs` refuses anything else and checks that the step sections of the merged
config equal `config.yaml`). The stage 1 modules are imported unchanged; stage 2 adds `stage2.py`,
`run_stage2.py`, `eye_compare.py` and `tests/run_tests_stage2.py`.

### Run (from the repo root)

```powershell
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage2.py settings   # per subject, sessions 1-2 only
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage2.py summary    # -> reports/stage2/settings_summary.md
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage2.py process    # 450 recordings -> data/processed/eeg_v1_stage2/
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage2.py seal       # session-3 channel rules, sealed CSV
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage2.py finish     # manifest.json + reports/stage2/run_log.json
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\tests\run_tests_stage2.py # -> reports/stage2/tests_stage2.md
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\eye_compare.py run       # Part B, per subject -> reports/stage2/eye_comparison/
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\eye_compare.py summarize # -> reports/stage2/eye_comparison.md
```
`settings`, `process` and `eye_compare.py run` accept `--subjects N ...` and can run in several processes on
disjoint subject lists. Every phase is resumable; each call logs to `reports/stage2/runs/`.

### Part A: steps 1-5 on all recordings

- Settings (spike limits with k = 6, bad channels, repair matrix) are learned per subject from sessions 1-2 only,
  with the stage 1 code (`pipeline.pass_a`). During this phase the audit hook refuses to open any file of another
  session, and the files opened are recorded in `subject_settings.json` (`audit`). The settings are then applied
  unchanged to session 3. A subject with more than `run.max_bad_channels` (6) bad channels is skipped.
- Every recording goes through `pipeline.process_recording` (steps 2-5, unchanged) and is saved as in stage 1.
  Resumable: a finished recording is skipped only if its `info.json` has the current config hash and settings
  digest and every file's sha256 matches; `info.json` is written last.
- New trial column `prep_in_settling`: any part of the preparation period (-3 to 0 s) lies in the high-pass
  settling time (first 2054 samples). It equals the stage 1 column `hp_settling_overlap` (a period that overlaps
  the settling time always starts inside it); 3 trials in all 450 recordings.
- Session 3 is processed and saved, but none of its signal statistics are printed, plotted or summarised: logs
  show only files, rows and hashes, and its `info.json` has no flagged-cell or EOG-availability fractions. The
  bad-channel rules are run on it (sessions 1-2 spike limits) and written by the `seal` phase to
  `paths.sealed_channel_quality` (`reports/session3_channel_quality_SEALED.csv`, repo root), which is not printed
  or acted on. The file was then moved, unchanged, to `data/sealed/` (git-ignored; see "Sealed file" below). The
  config path is left as written because the config hash covers it; the stage 2 tests look for the file in
  `data/sealed/`. A rerun of `seal` would write to the old path again, which is git-ignored as well.
- No eye weights and no eye-cleaned EEG are saved in stage 2.

Outputs (`data/processed/eeg_v1_stage2/`): as stage 1 (`eeg.npy`, `spike_mask.npy`, `spike_logptp.npy`,
`trials.csv`, `info.json` per recording; `subject_settings.json`, `repair_matrix.npy`, `spike_limits.npy` per
subject; `manifest.json`), without `eye_weights.npy`.

Sealed file: `data/sealed/session3_channel_quality_SEALED.csv`, SHA-256
`cabe0a32fc10093528a549f865792d4cc11f8957c269b7bc64989ec0864add86` (1,393,727 bytes).
Session-3 channel quality. Not to be opened until all choices are frozen.

### Part B: eye-removal comparison (sessions 1-2)

`eye_compare.py`. Session 3 is never opened: `part_b.forbidden_sessions` makes the loaders refuse its recording
ids, the audit hook refuses its files, and every data file opened is checked at the end (the run fails otherwise).
Eye signals H and V as in stage 1; regressors `[1, H, V]`; only the H and V terms are subtracted.

| method | weights |
|---|---|
| none | no removal |
| A | fixed, one set for all frequencies (stage 1 method) |
| B | fixed, separate for the slow band (causal low-pass 3 Hz) and 8-30 Hz; EEG and EOG filtered with the same filter first |
| C_120s, C_300s | running: as A, updated by recursive least squares, memory 2 or 5 min |
| D_120s, D_300s | running: as B, updated by recursive least squares, memory 2 or 5 min |

Running weights: reset at every recording, starting from the other session's fixed weights (information matrix =
memory length x the other session's second moments of `[1, H, V]`); forgetting factor 1 - 1/N; no update during
spike windows, high-pass/EOG/band settling or missing EOG; no labels. Computed in information form (exact RLS,
checked against a sample-by-sample RLS loop). Spike windows are known only when their 1 s window ends, so the
weights change only at window boundaries and the output at time t uses only samples before t (tested: full
recording vs first 60 %, relative tolerance 1e-9).

Evaluation: learn on session 1 and test on session 2, and the reverse; per subject the mean of the two directions.
Metrics per band: mean |r| with V and with H (frontal channels; C3/Cz/C4), % variance removed at C3/Cz/C4 and the
number of subjects whose variance increased, Fp1 blink amplitude left, and the survival of a 5 µV cue-locked slow
wave added at C3 (slow band). Selection rule (fixed in `config_stage2.yaml` before results): exclude a method if the
slow wave keeps < 90 % (median, slow band) or variance increases in > 3 of 25 subjects; among the rest take the
lowest median frontal |r| (mean of V and H); within 0.02 of it the simpler method wins (order
none < A < B < C_300s < C_120s < D_300s < D_120s). The rule's winner is a suggestion, not a final choice.
In-sample results are in a separate table and are not evidence (see the note at the top).

## Stage 3: final eye removal

### Final methods

| `band=` | band filter (causal, zero initial state) | eye removal | memory |
|---|---|---|---|
| `"slow"` | Butterworth low-pass 3 Hz, order 4 | C_120s: running weights for `[1, H, V]`, one set for all frequencies, on the broadband EEG; then the low-pass | 120 s |
| `"rhythm"` | Butterworth band-pass 8-30 Hz, order 4 | D_300s: EEG and EOG band-passed first, running weights in the band | 300 s |

How they were chosen (no labels, no decoding accuracy at any step):

1. Stage 2 Part B selection rule (above, fixed before results): slow band C_120s, 8-30 Hz D_300s
   ([eye_comparison.md](reports/stage2/eye_comparison.md)).
2. Stage 3 safety test (`config_stage3.yaml` `safety.rule`, fixed before the run): at 10 % leak of the added signal
   into V, the median subject must keep at least 90 % of it, in each direction; for 8-30 Hz both the 10 Hz and the
   20 Hz burst must pass. If D_300s had failed, 8-30 Hz would use no eye removal; if C_120s had failed it would have
   been kept and recorded as a limitation. **Both passed**, so both methods are final.

Running weights: reset at the start of every recording. A session-1 recording starts from weights learned on
session 2, a session-2 recording from session 1, a session-3 recording from sessions 1+2 together; never from its
own session. The start is the least-squares weights of that data with information matrix N x its second moments
of `[1, H, V]` (N = memory x 250 Hz). The output at time t uses only weights learned from earlier samples
(weights change at 1 s window boundaries, because a spike window is known only when it ends). No update during
spike windows, the high-pass settling, the EOG settling after a gap, the band settling (8-30 Hz) or missing EOG.
Missing EOG gives NaN and `eye_clean_available = False`; it is never filled. The computation is the stage 2 Part B
code (`eye_compare.py`), called unchanged.

### Safety test (sessions 1-2, 25 subjects)

Known signals were added at C3 of the steps 1-5 EEG, time-locked to the action cue, in both sessions: a 5 µV
negative slow wave (2 s Hann; slow band) and 3 µV one-second bursts at 10 Hz and at 20 Hz (8-30 Hz band). The same
signal was also added to V at 0, 5, 10 and 20 % (brain activity reaching the EOG electrodes). Each recording was
processed with and without the added signals. Survival = projection of the cue-locked average of the difference at
C3 on the same signal after band filtering only, so filter losses are not counted as eye-removal losses. 27,197
trials (session 2) and 27,473 (session 1). Full table: [reports/stage3/safety_table.md](reports/stage3/safety_table.md).

| signal, method | leak | 1->2 median | 1->2 worst | 2->1 median | 2->1 worst | sub03 1->2 / 2->1 | rule |
|---|---|---|---|---|---|---|---|
| slow wave, C_120s | 10 % | 100.0 | 99.4 (sub06) | 100.1 | 98.3 (sub17) | 99.9 / 100.2 | pass |
| slow wave, C_120s | 20 % | 100.2 | 98.5 (sub06) | 100.3 | 98.5 (sub17) | 100.2 / 100.5 | |
| 10 Hz burst, D_300s | 10 % | 100.0 | 98.5 (sub22) | 100.1 | 99.0 (sub18) | 99.8 / 99.9 | pass |
| 10 Hz burst, D_300s | 20 % | 100.1 | 97.0 (sub22) | 100.2 | 97.9 (sub18) | 99.5 / 99.8 | |
| 20 Hz burst, D_300s | 10 % | 100.0 | 98.5 (sub22) | 100.1 | 99.0 (sub18) | 99.8 / 99.9 | pass |
| 20 Hz burst, D_300s | 20 % | 100.1 | 97.0 (sub22) | 100.2 | 97.8 (sub18) | 99.6 / 99.8 | |

Direction 1->2 = session-1 starting weights on session-2 recordings. At 0 % leak the slow wave reproduces the Part B
safety-wave survival of C_120s (max difference 3.7e-13 percentage points). Limits of the test: C3's weights on V are
small, so a leak into V takes little away from C3 at any leak level; values above 100 % come from negative V
weights. The test protects central channels; it says nothing about frontal channels, whose V weights are large.

### Use

```python
import sys; sys.path.insert(0, "preprocessing/EEG")
from eye_final import load_eeg_clean

out = load_eeg_clean("sub05_ses1_reaching_MI", "slow")      # band "slow" or "rhythm"
x = out.data                                                # float64 (T, 61) uV, channels out.channels
use = out.eye_clean_available & out.settled                 # EOG present and every filter settled
raw = load_eeg_clean("sub05_ses1_reaching_MI", "rhythm", eye_removal=False)   # band filter only
```

| field | meaning |
|---|---|
| `data` | float64 (T, 61) µV, eye-cleaned and band-filtered; NaN where the EOG is missing |
| `channels`, `fs` | 61 channel names (60 recorded + FCz), 250.0 Hz |
| `lookahead_ms` | 88.0: the only look-ahead in the data (the cache's 441-tap decimation FIR) |
| `filter_delay_ms` | group delay of the band filter (below) |
| `eye_clean_available` | bool (T,): EOG present; `None` when `eye_removal=False` |
| `settled` | bool (T,): high-pass settled, EOG present and settled after a gap, band filter settled |
| `method`, `start_weights_from` | `C_120s` / `D_300s` / `none`; sessions whose data gave the starting weights |

Session 3 raises `ForbiddenSessionError` unless `allow_test_session=True` is passed. Do not pass it until every
choice is frozen. Importing `eye_final` installs an audit hook that refuses any session-3 data file, except inside
such an explicit call, and refuses any file in `data/sealed/` always. Every input is checked: the config hash, the
stage 2 settings digest, the sha256 of the recording's files and of the starting weights. A call takes about
10-20 s per recording and up to about 2 GB of memory (measured on a 57 min recording: slow 1.8 GB, rhythm 2.1 GB);
nothing is written.

### Filter delays (group delay, causal filters)

| band | group delay |
|---|---|
| slow: low-pass 3 Hz, order 4 | 140 ms at 0.5 Hz, 146 ms at 1 Hz, 181 ms at 2 Hz; 139-208 ms over 0.1-3 Hz |
| rhythm: band-pass 8-30 Hz, order 4 | 80 ms at 10 Hz, 32 ms at 20 Hz; 32-125 ms over 8-30 Hz |

The band filters' settling after the start of each EOG run is 191 samples (slow, 0.76 s) and 79 samples
(rhythm, 0.32 s); `settled` excludes it, along with the 8.2 s high-pass settling at the start of each recording.

### Data location

| what | where |
|---|---|
| steps 1-5 EEG (input, read-only) | `data/processed/eeg_v1_stage2/subNN/<recording>/eeg.npy` (stage 2 Part A) |
| starting weights (sessions 1-2 only) | `data/processed/eeg_v1_stage3/subNN/start_weights.npz` + `start_weights.json` |
| final methods, delays, hashes | `data/processed/eeg_v1_stage3/manifest.json` |
| eye-cleaned EEG | not saved: computed by `load_eeg_clean` on every call |
| safety test, tests | `preprocessing/EEG/reports/stage3/` (`safety_table.md`, `safety.json`, `safety/subNN.json`, `tests_stage3.md`) |

### Run (from the repo root)

```powershell
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage3.py safety [--subjects 1 2 ...]   # safety test
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage3.py safety-summary                # table + decision
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage3.py weights [--subjects 1 2 ...]  # starting weights
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\run_stage3.py manifest
.\.venv\Scripts\python.exe -I -u preprocessing\EEG\tests\run_tests_stage3.py
```

Every phase refuses session 3 twice (eeg_io's guard and eye_final's hook), probes both refusals at the start and
fails if any session-3 or `data/sealed/` file was opened. Stage 3 tests: see
[reports/stage3/tests_stage3.md](reports/stage3/tests_stage3.md).

### Line endings

The files whose SHA-256 is recorded in saved results (stage 1-3 code, the converters) have their line endings fixed
in the repo's `.gitattributes` (`text eol=lf`, or `eol=crlf` for `eye_compare.py` and `tools/convert_lossless.py`,
matching the bytes they were hashed with), so a checkout cannot change their hashes.
