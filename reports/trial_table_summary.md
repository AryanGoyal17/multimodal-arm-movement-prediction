# Trial table

- Built 2026-12-14T21:34:31 from the cache only (markers.npz, info.json, index.csv).
- Status: **ALL CHECKS PASSED - installed**

## Rules as applied
- R1: trial = cue code immediately followed by code 8; stand-alone code-8 slots (previous code 8 -> stand-alone 8, inside the kept segment) are in unlabeled_intervals.csv. They are never rest, baseline or normalisation data.
- R2: one kept Start..End segment per recording. With several, the kept one is the single segment whose trial cue counts equal the expected counts for the task (decided by each file's own markers, not by segment order). Recording-level processing must use only the kept segment.
- R3: epochs are located from the cue; all trials kept; late_end = cue->8 > 4.2 s; cue_to_end_s stored.
- condition_check = 'confirmed_EMG' on all trials of ['sub17_ses1_twist_MI', 'sub17_ses1_twist_realMove'] (was 'pending_EMG' until E3). (Segment assignment within the pair: the realMove file's own markers all lie in 9.3-2032.7 s, the MI file's in 2680.5-4719.3 s.) Evidence: section 'E3 EMG decisions' below.
- class_name: from each file's own mrk.y/mrk.className, as written in that file. class_id (0-10) and class_name_canonical come from one fixed map keyed by (task, cue_code), never cue_code alone (reports/class_map.csv). Every file spelling must normalise (lower case, leading '<task>_' removed) to the canonical name; twist uses the files' 'Twist_' spelling so that names are unique across tasks.
- unlabeled_intervals: a stand-alone 8 with no previous code 8 in the kept segment starts at the kept segment's Start marker (start_is_segment_start = true).
- window_clipped: [cue - 2 s, cue + 8 s) leaves the kept segment or the recording. Trials are kept.
- Sample conventions: cue_sample_orig = mrk.pos as stored (1-based MATLAB index at 2500 Hz); cue_sample_250 / end_sample_250 = 0-based cache index, floor((pos - 1)/10 + 0.5).

## Counts
- Trials: 82500 (expected 82500); recordings with trials: 450
  - multigrasp MI: 11250
  - multigrasp realMove: 11250
  - reaching MI: 22500
  - reaching realMove: 22500
  - twist MI: 7500
  - twist realMove: 7500
- late_end: 315 trials in 16 recordings: sub01_ses2_multigrasp_realMove 1, sub02_ses3_multigrasp_realMove 19, sub02_ses3_reaching_MI 17, sub02_ses3_reaching_realMove 5, sub02_ses3_twist_MI 18, sub02_ses3_twist_realMove 30, sub03_ses1_multigrasp_MI 37, sub03_ses1_multigrasp_realMove 3, sub03_ses2_multigrasp_realMove 38, sub08_ses1_reaching_realMove 59, sub08_ses3_twist_realMove 12, sub12_ses1_multigrasp_MI 5, sub12_ses1_multigrasp_realMove 6, sub16_ses1_multigrasp_realMove 2, sub20_ses1_multigrasp_realMove 21, sub20_ses1_reaching_MI 42
- window_clipped: 433 trials in 433 recordings
- shared_recording: 700 trials (recordings: ['sub14_ses1_multigrasp_MI', 'sub14_ses1_twist_realMove', 'sub16_ses1_multigrasp_MI', 'sub16_ses1_twist_realMove', 'sub17_ses1_twist_MI', 'sub17_ses1_twist_realMove'])
- condition_check=confirmed_EMG: 200; pending_EMG: 0
- empty class_name: 0
- unlabeled intervals: 1800 in 24 recordings (11 start at the kept segment's start)
- trials per class_id: {0: 7500, 1: 7500, 2: 7500, 3: 7500, 4: 7500, 5: 7500, 6: 7500, 7: 7500, 8: 7500, 9: 7500, 10: 7500}
- excluded segments/markers: 8
  - sub01_ses2_twist_realMove sub01_ses2_twist_realMove_seg0 unterminated 7.683-33.77 s, 0 trials: aborted segment (Start followed by another Start)
  - sub14_ses1_multigrasp_MI sub14_ses1_multigrasp_MI_seg1 closed 2416.911-4456.477 s, 50 trials: other run in this file (trial cue counts {11: 50} != expected {11: 50, 21: 50, 61: 50})
  - sub14_ses1_twist_realMove sub14_ses1_twist_realMove_seg0 closed 13.425-2153.633 s, 0 trials: other run in this file (trial cue counts {} != expected {91: 50, 101: 50})
  - sub16_ses1_multigrasp_MI sub16_ses1_multigrasp_MI_seg1 unterminated 2229.965-2308.368 s, 1 trials: aborted segment (Start followed by another Start)
  - sub16_ses1_multigrasp_MI sub16_ses1_multigrasp_MI_seg2 closed 2308.368-4334.706 s, 50 trials: other run in this file (trial cue counts {11: 50} != expected {11: 50, 21: 50, 61: 50})
  - sub16_ses1_twist_realMove sub16_ses1_twist_realMove_seg0 closed 12.582-2130.725 s, 0 trials: other run in this file (trial cue counts {} != expected {91: 50, 101: 50})
  - sub16_ses1_twist_realMove sub16_ses1_twist_realMove_seg1 unterminated 2229.965-2308.368 s, 3 trials: aborted segment (Start followed by another Start)
  - sub17_ses1_twist_realMove (misc) stray_misc_marker -4719.316 s, 0 trials: End marker without a Start

## Class names (from the files' metadata) per task and cue code
- multigrasp 11: {'Cylindrical': 7500}
- multigrasp 21: {'Spherical': 7500}
- multigrasp 61: {'Lumbrical': 7500}
- reaching 11: {'Forward': 7500}
- reaching 21: {'Backward': 7500}
- reaching 31: {'Left': 7500}
- reaching 41: {'Right': 7500}
- reaching 51: {'Up': 7500}
- reaching 61: {'Down': 7500}
- twist 91: {'Left': 7050, 'Twist_Left': 450}
- twist 101: {'Right': 7050, 'Twist_Right': 450}

## E3 EMG decisions (user decisions 2026-12-14; inputs: reports/emg_condition_check*.csv, emg_onset_check.csv)

- condition_check = 'confirmed_EMG' on all trials of ['sub17_ses1_twist_MI', 'sub17_ses1_twist_realMove'] (replaces pending_EMG). Reason: sub17 ses1 twist realMove and MI share one EEG recording (and one EMG recording) and were known to be mixed up in the authors' conversion; E3 (reports/emg_condition_check.md) shows movement-level EMG only in the segment the authors assign to realMove. Re-checked on every build; the build fails if the E3 verdicts no longer confirm it.
  Evidence (E3-A; 20-45 Hz; primary = action vs code 8 + 0.5..3.0 s; pre-cue variant post-hoc):

  | file (segment) | condition | median LR_max | frac_act | post-hoc pre-cue median LR | post-hoc pre-cue frac_act | E3 verdict |
  |---|---|---|---|---|---|---|
  | sub17_ses1_twist_MI (2680.5-4719.3 s) | MI | 0.055 | 0.03 | 0.005 | 0.07 | no movement |
  | sub17_ses1_twist_realMove (9.3-2032.7 s) | realMove | 0.359 | 0.59 | 0.336 | 0.57 | movement |

- mi_emg_active_trial (trials.csv): MI trials only. True/False = the primary E3 activation rule fixed before the run (LR_max >= log10(2): action RMS (cue+0.5..+3.5 s) >= 2x rest RMS (code 8+0.5..+3.0 s) in at least one of EMG_1..EMG_6, 20-45 Hz zero-phase band). Empty for every realMove trial, and for MI trials where the rule cannot be evaluated (rest window outside the kept segment, normally the last trial of the segment). MI: True 876, False 40155, empty 219.
- data/cache/recordings.csv (copy inventory/recordings.csv): one row per recording (450); kept segment bounds as in segments.csv; e3_* = primary E3-A values; posthoc_* = post-hoc pre-cue diagnostic (reference cue - 1.0..0 s, added after a test run, not part of the fixed method); pair_diff_lr_max / pair_me_gt_mi = realMove minus MI median LR_max of the same subject, session and task (same value on both rows of a pair); late_onset_* = E3-B onset comparison (realMove recordings with late_end trials only).
- emg_note values (several separated by ';'):
  - ok: none of the notes below.
  - mi_emg_active: a subject-level flag on all 9 MI recordings of sub06 (user decision 2026-12-14; sub06 shows EMG activation during MI across tasks and sessions, frac_act 0.09-0.75; no recording-level threshold was chosen after seeing the data), plus any MI recording with frac_act >= 0.5 (the primary rule fixed before E3; currently none outside sub06).
  - condition_emg_ambiguous: both recordings of every subject/session/task pair whose MI median LR_max is >= the realMove one, by the primary comparison or by the post-hoc pre-cue diagnostic.
  - me_emg_weak: realMove recording, not twist, with frac_act < 0.5 by the primary rule and by the post-hoc pre-cue diagnostic; includes by decision sub09_ses1_reaching_realMove and sub15 ses1/ses2 multigrasp_realMove. (Twist is excluded because twist gives little EMG in this band; a missing activation there is not evidence.)
  - cue_display_lag: realMove recording whose late_end trials start moving later after the cue: at least 3 detected onsets in each group, median onset (late_end) - median onset (normal) > 0.1 s and two-sided Mann-Whitney p < 0.05 (E3-B, dominant channel). Cue-anchored windows start early for those late_end trials.
- emg_note counts: ok 414, mi_emg_active 9, condition_emg_ambiguous 18, me_emg_weak 11, cue_display_lag 4.
  - mi_emg_active: sub06_ses1_multigrasp_MI, sub06_ses1_reaching_MI, sub06_ses1_twist_MI, sub06_ses2_multigrasp_MI, sub06_ses2_reaching_MI, sub06_ses2_twist_MI, sub06_ses3_multigrasp_MI, sub06_ses3_reaching_MI, sub06_ses3_twist_MI
  - condition_emg_ambiguous: sub04_ses2_twist_MI, sub04_ses2_twist_realMove, sub04_ses3_twist_MI, sub04_ses3_twist_realMove, sub06_ses1_twist_MI, sub06_ses1_twist_realMove, sub06_ses2_multigrasp_MI, sub06_ses2_multigrasp_realMove, sub06_ses2_twist_MI, sub06_ses2_twist_realMove, sub06_ses3_multigrasp_MI, sub06_ses3_multigrasp_realMove, sub06_ses3_twist_MI, sub06_ses3_twist_realMove, sub09_ses1_reaching_MI, sub09_ses1_reaching_realMove, sub15_ses2_twist_MI, sub15_ses2_twist_realMove
  - me_emg_weak: sub09_ses1_reaching_realMove, sub14_ses2_multigrasp_realMove, sub14_ses3_reaching_realMove, sub15_ses1_multigrasp_realMove, sub15_ses2_multigrasp_realMove, sub15_ses2_reaching_realMove, sub15_ses3_multigrasp_realMove, sub17_ses1_multigrasp_realMove, sub18_ses3_multigrasp_realMove, sub23_ses2_multigrasp_realMove, sub23_ses3_multigrasp_realMove
  - cue_display_lag: sub02_ses3_multigrasp_realMove, sub03_ses2_multigrasp_realMove, sub08_ses3_twist_realMove, sub20_ses1_multigrasp_realMove

- Within-session pairs with MI >= ME (pair_diff = realMove - MI median LR_max; primary 8, post-hoc pre-cue 4):

  | subject | session | task | diff primary | diff post-hoc pre-cue | MI >= ME by |
  |---|---|---|---|---|---|
  | sub04 | 2 | twist | -0.009 | +0.062 | primary |
  | sub04 | 3 | twist | -0.031 | +0.015 | primary |
  | sub06 | 1 | twist | -0.029 | -0.027 | primary and pre-cue |
  | sub06 | 2 | multigrasp | -0.020 | +0.172 | primary |
  | sub06 | 2 | twist | -0.102 | -0.072 | primary and pre-cue |
  | sub06 | 3 | multigrasp | -0.040 | +0.295 | primary |
  | sub06 | 3 | twist | -0.078 | -0.066 | primary and pre-cue |
  | sub09 | 1 | reaching | -0.006 | +0.005 | primary |
  | sub15 | 2 | twist | +0.013 | -0.002 | pre-cue |

- E3-B onset comparison per recording (late_end vs normal, dominant channel):

  | recording | detected late / normal | median late - normal (s) | Mann-Whitney p | cue_display_lag |
  |---|---|---|---|---|
  | sub01_ses2_multigrasp_realMove | 1 / 118 | +2.220 | nan | False |
  | sub02_ses3_multigrasp_realMove | 13 / 123 | +0.452 | 0.0011 | True |
  | sub02_ses3_reaching_realMove | 3 / 277 | -0.392 | 0.181 | False |
  | sub02_ses3_twist_realMove | 25 / 59 | +0.076 | 0.422 | False |
  | sub03_ses1_multigrasp_realMove | 3 / 107 | +0.420 | 0.331 | False |
  | sub03_ses2_multigrasp_realMove | 36 / 105 | +0.347 | 2.2e-05 | True |
  | sub08_ses1_reaching_realMove | 58 / 227 | -0.072 | 0.511 | False |
  | sub08_ses3_twist_realMove | 5 / 35 | +0.718 | 0.0269 | True |
  | sub12_ses1_multigrasp_realMove | 5 / 141 | +0.213 | 0.237 | False |
  | sub16_ses1_multigrasp_realMove | 2 / 139 | +0.473 | nan | False |
  | sub20_ses1_multigrasp_realMove | 16 / 109 | +0.128 | 0.00424 | True |

## Damaged channels (EMG/EOG caches)

- emg: data\cache\emg_2500hz\index.csv; E2 (reports\verify_emg_cache_summary.md): VERIFY PASSED 450/450; the index predates the damaged_channels field, which the converter only fills under a documented exception; none exists for this modality, so no channel is damaged
- eog: data\cache\eog_2500hz\index.csv; E2 (reports\verify_eog_cache_summary.md): VERIFY PASSED 450/450; 2 damaged channel(s)
- damaged_channels (recordings.csv): entries '<modality>:<channel label>:<valid_start>:<valid_stop>' separated by ';'; samples [valid_start, valid_stop) of that channel (0-based, 2500 Hz) are the only valid ones; all other samples of the channel are missing (channel_valid.npy False, stored value -32768). Empty = all channels complete. Documented exception EOG-GIGADB-SERVED-2026-12-14 (reports/eog_damage_assessment.md); nothing is filled, interpolated or reconstructed. No trial or recording is dropped because of it; the EEG is unaffected.
- recordings with damaged channels: sub03_ses1_reaching_MI (eog:hEOG_L:0:9276807), sub03_ses2_reaching_MI (eog:vEOG_U:0:34)

## Checks
- every recording has exactly 50 trials per class of its task: PASS
- total trials = 82500: PASS
- shared pair sub14_ses1_multigrasp_MI / sub14_ses1_twist_realMove: PASS: kept 3356-538408 vs 604228-1114119 (250 Hz samples); epoch-window spans (6946, 536368) vs (610260, 1109592)
- shared pair sub16_ses1_multigrasp_MI / sub16_ses1_twist_realMove: PASS: kept 3146-532681 vs 577092-1083676 (250 Hz samples); epoch-window spans (6718, 530630) vs (583122, 1079146)
- shared pair sub17_ses1_twist_MI / sub17_ses1_twist_realMove: PASS: kept 670120-1179829 vs 2336-508173 (250 Hz samples); epoch-window spans (671131, 1175286) vs (3344, 503646)
- every trial maps to exactly one class_id; 7500 trials per class_id: PASS
- class map: ids 0..10 unique, canonical names unique, keys = expected (task, cue_code) set, all file spellings normalise to the canonical name: PASS
- window_clipped count (reported, not dropped): 433
- E3: sub17 verdicts confirm the assignment, E3 trial rows match the trial table (ids, condition, cue, late_end, activation rule), pair counts MI >= ME = {'primary': 8, 'posthoc_pre': 4}, recordings.csv has 450 rows with valid emg_note: PASS
- damaged_channels: EMG and EOG cache indexes hold the 450 ids, all OK, entries well-formed, E2 passed for both: PASS

## Failures
- none
