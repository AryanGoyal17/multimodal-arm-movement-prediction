# Marker audit (cache only)

- Run: 2026-12-14T11:04:29; recordings audited: 450 (index OK rows); CLEAN 412, IRREGULAR 38
- Evidence used: mrk/mrk.misc codes and positions only (no EEG amplitude, no class labels from mrk.y).
- Fixed rules: timing tolerance +/-0.25s around the group median; pause = 8->cue interval > 2 x group median (informational only); a trial = a cue immediately followed by code 8; segments = Start..End spans in mrk.misc; shared signal = identical signal.npy sha256 in the cache index.
- Rule changes after the first full run (2026-12-14), made after reviewing the results: PAUSE_COUNT is now informational (it had marked 6 reaching recordings with complete, normally timed trials as IRREGULAR); CODE_COUNT was split into cue and code-8 counts; SEGMENTS (replacing MISC_START_END) and SHARED_SIGNAL were added.

## Inferred expected structure (majority pattern per task x condition)

| task | condition | recordings | modal code counts (n matching) | cue codes | alternating cue/8 (n) | cue->8 median s | 8->cue median s | pauses per recording (count: n recordings) |
|---|---|---|---|---|---|---|---|---|
| multigrasp | MI | 75 | 8:150 11:50 21:50 61:50 (69) | [11, 21, 61] | 69 | 4.040 | 6.052 | {0: 69, 35: 3, 39: 1, 68: 1, 69: 1} |
| multigrasp | realMove | 75 | 8:150 11:50 21:50 61:50 (69) | [11, 21, 61] | 69 | 4.040 | 6.051 | {0: 69, 34: 2, 37: 1, 40: 3} |
| reaching | MI | 75 | 8:300 11:50 21:50 31:50 41:50 51:50 61:50 (75) | [11, 21, 31, 41, 51, 61] | 75 | 4.016 | 7.034 | {0: 4, 1: 71} |
| reaching | realMove | 75 | 8:300 11:50 21:50 31:50 41:50 51:50 61:50 (75) | [11, 21, 31, 41, 51, 61] | 75 | 4.016 | 7.034 | {0: 2, 1: 73} |
| twist | MI | 75 | 8:100 91:50 101:50 (69) | [91, 101] | 69 | 4.017 | 6.028 | {0: 69, 45: 1, 46: 2, 48: 2, 51: 1} |
| twist | realMove | 75 | 8:100 91:50 101:50 (68) | [91, 101] | 68 | 4.017 | 6.028 | {0: 69, 47: 1, 48: 3, 51: 1, 53: 1} |

Code 8 follows each cue (it carries the 'Rest' label in mrk.y); Start=13/End=14 are in mrk.misc. Dataset description (Jeong et al. 2020): 50 trials per class per session; the modal counts above are compared with that.

## Irregularities by type

### CODE_COUNT_END8: 24 recordings

Recordings: sub10_ses1_multigrasp_MI, sub10_ses1_multigrasp_realMove, sub10_ses1_twist_MI, sub10_ses1_twist_realMove, sub12_ses1_multigrasp_MI, sub12_ses1_multigrasp_realMove, sub12_ses1_twist_MI, sub12_ses1_twist_realMove, sub14_ses1_multigrasp_MI, sub14_ses1_multigrasp_realMove, sub14_ses1_twist_MI, sub14_ses1_twist_realMove, sub16_ses1_multigrasp_MI, sub16_ses1_multigrasp_realMove, sub16_ses1_twist_MI, sub16_ses1_twist_realMove, sub17_ses1_multigrasp_MI, sub17_ses1_multigrasp_realMove, sub17_ses1_twist_MI, sub17_ses1_twist_realMove, sub18_ses1_multigrasp_MI, sub18_ses1_multigrasp_realMove, sub18_ses1_twist_MI, sub18_ses1_twist_realMove

Examples:
- sub10_ses1_multigrasp_MI: code-8 count 200 vs expected 150 (+50)
- sub10_ses1_multigrasp_realMove: code-8 count 200 vs expected 150 (+50)
- sub10_ses1_twist_MI: code-8 count 200 vs expected 100 (+100)
- sub10_ses1_twist_realMove: code-8 count 200 vs expected 100 (+100)

Proposed repair (not applied): Resolved by R1 (stand-alone code-8 markers are not trials) and R2 (markers of other segments are dropped); no change to cue trials.

### SEQUENCE_ORPHAN_END: 24 recordings

Recordings: sub10_ses1_multigrasp_MI, sub10_ses1_multigrasp_realMove, sub10_ses1_twist_MI, sub10_ses1_twist_realMove, sub12_ses1_multigrasp_MI, sub12_ses1_multigrasp_realMove, sub12_ses1_twist_MI, sub12_ses1_twist_realMove, sub14_ses1_multigrasp_MI, sub14_ses1_multigrasp_realMove, sub14_ses1_twist_MI, sub14_ses1_twist_realMove, sub16_ses1_multigrasp_MI, sub16_ses1_multigrasp_realMove, sub16_ses1_twist_MI, sub16_ses1_twist_realMove, sub17_ses1_multigrasp_MI, sub17_ses1_multigrasp_realMove, sub17_ses1_twist_MI, sub17_ses1_twist_realMove, sub18_ses1_multigrasp_MI, sub18_ses1_multigrasp_realMove, sub18_ses1_twist_MI, sub18_ses1_twist_realMove

Examples:
- sub10_ses1_multigrasp_MI: 50 code-8 markers without a preceding cue; first at #4 50.110s, last at #349 2273.900s; time since previous code-8: median 10.100s, min 10.072s; pattern 21 8 61 8x2 61 8 21 8 21 8 61 8 61 8x2 21 8 11 8 11 8 11 8 21 8x2 21 8 11 8 11 8x2 21 8 21 8 11 8 11 8 11 8 61 8x2 21 8 
- sub10_ses1_multigrasp_realMove: 50 code-8 markers without a preceding cue; first at #4 48.925s, last at #349 2087.640s; time since previous code-8: median 10.100s, min 10.076s; pattern 11 8 61 8x2 11 8 21 8 21 8 11 8 21 8 61 8 61 8 11 8 61 8 21 8x4 61 8 61 8 21 8x2 61 8 61 8 21 8 11 8 61 8 61 8x3 61 8x2 
- sub10_ses1_twist_MI: 100 code-8 markers without a preceding cue; first at #0 18.589s, last at #299 2146.466s; time since previous code-8: median 10.044s, min 10.040s; pattern 8x2 91 8 101 8 101 8 91 8 91 8 91 8 91 8x3 91 8x2 101 8 91 8x2 91 8x3 91 8 91 8x2 101 8x2 101 8x3 91 8x2 91 8x2 91 8x2 1
- sub10_ses1_twist_realMove: 100 code-8 markers without a preceding cue; first at #0 23.675s, last at #299 2039.292s; time since previous code-8: median 10.043s, min 10.040s; pattern 8 101 8 91 8 91 8 91 8x2 101 8x3 91 8x3 101 8 101 8 91 8 91 8x4 101 8x3 101 8x3 101 8x2 91 8 91 8x3 91 8 101 8x2 91 8x3 

Across these recordings: 2506 stand-alone code-8 markers; time since the previous code-8 marker: percentiles 0/5/50/95/100 = [10.03, 10.04, 10.063, 10.116, 275.324] s (one trial slot = cue->8 + 8->cue ~ 10.06 s for multigrasp/twist).

Proposed repair (not applied): R1 (markers + timing): define a trial strictly as a cue immediately followed by code 8 and ignore stand-alone code-8 markers. They sit at the 10 s trial-slot spacing after the previous code 8, consistent with rest-only slots, but their meaning cannot be confirmed from markers alone, so they are not proposed as rest trials.

### TIMING_CUE_TO_END: 16 recordings

Recordings: sub01_ses2_multigrasp_realMove, sub02_ses3_multigrasp_realMove, sub02_ses3_reaching_MI, sub02_ses3_reaching_realMove, sub02_ses3_twist_MI, sub02_ses3_twist_realMove, sub03_ses1_multigrasp_MI, sub03_ses1_multigrasp_realMove, sub03_ses2_multigrasp_realMove, sub08_ses1_reaching_realMove, sub08_ses3_twist_realMove, sub12_ses1_multigrasp_MI, sub14_ses1_multigrasp_MI, sub16_ses1_multigrasp_MI, sub20_ses1_multigrasp_realMove, sub20_ses1_reaching_MI

Examples:
- sub01_ses2_multigrasp_realMove: 1 trials with cue->8 interval off the group median 4.040s by >0.25s (1 longer, 0 shorter); e.g. trial 126 cue at 1295.301s, interval 4.601s; range 4.601-4.601s; trial indices [126]
- sub02_ses3_multigrasp_realMove: 18 trials with cue->8 interval off the group median 4.040s by >0.25s (18 longer, 0 shorter); e.g. trial 27 cue at 390.934s, interval 5.125s; range 4.334-5.316s; trial indices [27, 56, 57, 58, 59, 60, 61, 62, 63, 69, 70, 71]
- sub02_ses3_reaching_MI: 17 trials with cue->8 interval off the group median 4.016s by >0.25s (17 longer, 0 shorter); e.g. trial 24 cue at 300.866s, interval 4.429s; range 4.318-4.670s; trial indices [24, 51, 52, 53, 54, 55, 57, 58, 59, 60, 61, 62]
- sub02_ses3_reaching_realMove: 5 trials with cue->8 interval off the group median 4.016s by >0.25s (5 longer, 0 shorter); e.g. trial 289 cue at 3284.739s, interval 4.582s; range 4.426-4.607s; trial indices [289, 290, 291, 292, 293]

Proposed repair (not applied): R3 (markers + timing): anchor each trial on its cue with a fixed 4 s window (the protocol's task period) and ignore the code-8 position. Valid only where cue->8 >= 4 s, so the window stays inside the task period. All deviations here are LONGER intervals, with the following rest also longer and the cues off the regular cue-to-cue grid, i.e. the presentation lagged. Trials with cue->8 < 4 s: not repairable from markers alone (exclude).

### SEGMENTS: 6 recordings

Recordings: sub01_ses2_twist_realMove, sub14_ses1_multigrasp_MI, sub14_ses1_twist_realMove, sub16_ses1_multigrasp_MI, sub16_ses1_twist_realMove, sub17_ses1_twist_realMove

Examples:
- sub01_ses2_twist_realMove: seg0 7.7-33.8s (unterminated) codes {91: 1}; seg1 33.8-1040.1s (closed) codes {8: 100, 91: 50, 101: 50} -> segment(s) matching the expected cue counts {91: 50, 101: 50}: ['seg1']
- sub14_ses1_multigrasp_MI: seg0 13.4-2153.6s (closed) codes {8: 200, 11: 50, 21: 50, 61: 50}; seg1 2416.9-4456.5s (closed) codes {8: 200, 11: 50} -> segment(s) matching the expected cue counts {11: 50, 21: 50, 61: 50}: ['seg0']
- sub14_ses1_twist_realMove: seg0 13.4-2153.6s (closed) codes {8: 200}; seg1 2416.9-4456.5s (closed) codes {8: 200, 91: 50, 101: 50} -> segment(s) matching the expected cue counts {91: 50, 101: 50}: ['seg1']
- sub16_ses1_multigrasp_MI: seg0 12.6-2130.7s (closed) codes {8: 200, 11: 50, 21: 50, 61: 50}; seg1 2230.0-2308.4s (unterminated) codes {8: 5, 11: 1}; seg2 2308.4-4334.7s (closed) codes {8: 200, 11: 50} -> segment(s) matching the expected cue counts {11: 50, 21: 50, 61: 50}: ['seg0']

Proposed repair (not applied): R2 (markers + timing): keep only the single Start..End segment whose cue-code counts equal the expected counts for the file's task; drop markers of the other segments (the other run's markers, aborted short segments, false starts before a repeated Start). Unresolved if no single segment matches.

### SHARED_SIGNAL: 6 recordings

Recordings: sub14_ses1_multigrasp_MI, sub14_ses1_twist_realMove, sub16_ses1_multigrasp_MI, sub16_ses1_twist_realMove, sub17_ses1_twist_MI, sub17_ses1_twist_realMove

Examples:
- sub14_ses1_multigrasp_MI: signal.npy is byte-identical to ['sub14_ses1_twist_realMove'] (same sha256 in the cache index): one continuous recording stored under two names
- sub14_ses1_twist_realMove: signal.npy is byte-identical to ['sub14_ses1_multigrasp_MI'] (same sha256 in the cache index): one continuous recording stored under two names
- sub16_ses1_multigrasp_MI: signal.npy is byte-identical to ['sub16_ses1_twist_realMove'] (same sha256 in the cache index): one continuous recording stored under two names
- sub16_ses1_twist_realMove: signal.npy is byte-identical to ['sub16_ses1_multigrasp_MI'] (same sha256 in the cache index): one continuous recording stored under two names

Proposed repair (not applied): No marker repair. R2 selects each file's own segment; any processing beyond cue-anchored epochs (normalisation, ICA, whole-recording statistics) must use only that segment, and the shared signal must not be counted twice as independent data.

### CODE_COUNT_CUES: 4 recordings

Recordings: sub01_ses2_twist_realMove, sub14_ses1_multigrasp_MI, sub16_ses1_multigrasp_MI, sub16_ses1_twist_realMove

Examples:
- sub01_ses2_twist_realMove: cue-code count differences vs expected (+extra/-missing): {91: 1}
- sub14_ses1_multigrasp_MI: cue-code count differences vs expected (+extra/-missing): {11: 50}
- sub16_ses1_multigrasp_MI: cue-code count differences vs expected (+extra/-missing): {11: 51}
- sub16_ses1_twist_realMove: cue-code count differences vs expected (+extra/-missing): {91: 2, 101: 1}

Proposed repair (not applied): Resolved where the extra/missing cues lie outside the R2 segment; otherwise not repairable from markers alone (missing trials cannot be recreated, extra trials cannot be attributed).

### TIMING_END_TO_CUE_SHORT: 2 recordings

Recordings: sub14_ses1_multigrasp_MI, sub16_ses1_multigrasp_MI

Examples:
- sub14_ses1_multigrasp_MI: 16 8->next-cue intervals shorter than group median 6.052s - 0.25s; e.g. after #397 at 2838.804s: 3.024s
- sub16_ses1_multigrasp_MI: 16 8->next-cue intervals shorter than group median 6.052s - 0.25s; e.g. after #403 at 2730.348s: 3.024s

Proposed repair (not applied): Resolved by R2 where they lie outside the selected segment; otherwise not repairable from markers alone (exclude the trial whose rest is cut short).

### SEQUENCE_ORPHAN_CUE: 1 recordings

Recordings: sub01_ses2_twist_realMove

Examples:
- sub01_ses2_twist_realMove: 1 cues not followed by code 8; e.g. #0 code 91 at 13.709s (next: 91)

Proposed repair (not applied): Resolved by R2 where the unpaired cue lies outside the selected segment (false start); otherwise not repairable from markers alone: drop the cue.

## Informational (does not make a recording IRREGULAR)

### PAUSE_COUNT: 30 recordings

Pause count differs from the group mode. Pauses between runs do not affect trial validity. In recordings that are otherwise CLEAN this is a mid-session break shorter than the pause threshold. In IRREGULAR recordings it follows from stand-alone code-8 markers or extra segments.

Examples:
- sub01_ses2_reaching_realMove: PAUSE_COUNT: 0 pauses (> 2 x 7.03s) vs group mode 1; lengths []s; longest 8->cue 13.81s
- sub01_ses3_reaching_MI: PAUSE_COUNT: 0 pauses (> 2 x 7.03s) vs group mode 1; lengths []s; longest 8->cue 13.60s
- sub07_ses3_reaching_MI: PAUSE_COUNT: 0 pauses (> 2 x 7.03s) vs group mode 1; lengths []s; longest 8->cue 11.16s
- sub09_ses1_reaching_MI: PAUSE_COUNT: 0 pauses (> 2 x 7.03s) vs group mode 1; lengths []s; longest 8->cue 7.08s

## Dry run of the proposed rules R1-R3 (NOT applied)

For the 38 IRREGULAR recordings: {'RESOLVED_COMPLETE': 38}. Per-recording result: column `proposed_rules_dry_run` in marker_audit.csv.


Sanity check: CLEAN recordings whose dry run is not complete: none

## Comparison with the earlier import (realMove only)

Earlier import: 19 of 225 realMove recordings failed (12 session-1 sequence problems for subjects 10, 12, 14, 16, 17, 18 in multigrasp/twist; 6 timing; 1 odd count).

- This audit: 22 of 225 audited realMove recordings IRREGULAR.
- The 12 session-1 recordings (subjects 10/12/14/16/17/18 x multigrasp/twist) audited: 12; with a sequence/count/misc irregularity here: 12 ['sub10_ses1_multigrasp_realMove', 'sub10_ses1_twist_realMove', 'sub12_ses1_multigrasp_realMove', 'sub12_ses1_twist_realMove', 'sub14_ses1_multigrasp_realMove', 'sub14_ses1_twist_realMove', 'sub16_ses1_multigrasp_realMove', 'sub16_ses1_twist_realMove', 'sub17_ses1_multigrasp_realMove', 'sub17_ses1_twist_realMove', 'sub18_ses1_multigrasp_realMove', 'sub18_ses1_twist_realMove']
- Not flagged here among those 12: []
- realMove recordings with timing irregularities here: 9 ['sub01_ses2_multigrasp_realMove', 'sub02_ses3_multigrasp_realMove', 'sub02_ses3_reaching_realMove', 'sub02_ses3_twist_realMove', 'sub03_ses1_multigrasp_realMove', 'sub03_ses2_multigrasp_realMove', 'sub08_ses1_reaching_realMove', 'sub08_ses3_twist_realMove', 'sub20_ses1_multigrasp_realMove']
- MI recordings IRREGULAR (not covered by the earlier import): 16 of 225
