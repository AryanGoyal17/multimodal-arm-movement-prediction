# EEG preprocessing v1

Stage 1 (pilot): sub23, sub12, sub03, sessions 1-2, all tasks, realMove and MI (36 recordings). Session-3 signals
are never opened (`run.forbidden_sessions`, checked in every loader and by a process-wide audit hook).
All numbers are in `config.yaml`; its hash is stored with every output.

Stage 2: all 25 subjects, steps 1-5 on all 450 recordings with the stage 1 settings unchanged (Part A), and a
comparison of eye-removal methods on sessions 1-2 (Part B). See [Stage 2](#stage-2) below.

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
