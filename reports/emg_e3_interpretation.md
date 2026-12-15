# E3 interpretation (hand-written; not touched by tools/emg_e3_checks.py)

These sections were moved here on 2026-12-14 from the ends of reports/emg_condition_check.md and reports/emg_onset_check.md, so that a re-run of tools/emg_e3_checks.py cannot overwrite them.
- Numbers come from the E3 run 20261214_195628: the results sections of those reports, plus emg_condition_check.csv and emg_onset_check.csv.
- The figures for the post-hoc pre-cue variant and for the ME-vs-MI pairs within a session were computed after the run.
- The decisions taken on these findings are implemented in tools/build_trial_table.py (trials.csv, recordings.csv) and documented in reports/trial_table_summary.md, section "E3 EMG decisions".

**Corrections made while moving (they were wrong in the first version):**
- sub06 has **9** MI recordings, not 6. Eight have frac_act 0.14–0.75; ses3 twist has 0.09.
- MI ≥ ME on **both** comparisons holds only for sub06 twist ses1–3. sub15 ses2 twist is MI ≥ ME only with the pre-cue reference (−0.002). Five more pairs are MI ≥ ME only by the primary comparison (table below).
- For sub09 ses1 reaching, the pair difference is −0.006 (primary) and +0.005 (pre-cue), not "+0.005" alone.

## E3-A: ME vs MI labels

- **Pre-registered rule:** the label separation is real but the fixed rule is too strict for this band.
  - Recording-level AUC is 0.944 on median LR_max and 0.899 on frac_act.
  - Yet 142/225 realMove recordings fall below "2x in at least 50 % of trials". Only 1/225 MI recordings is above it: sub06_ses2_twist_MI.
  - The main reason is the reference window. In realMove, the rest window (code 8 + 0.5..3.0 s) carries extra EMG: median rest RMS about 19 µV vs 13 µV pre-cue, while MI shows 12.5 vs 12.3 µV. This is consistent with the arm returning after the rest cue, and matches the median movement offset about 0.85 s after code 8 in E3-B.
- **Per task (post-hoc):**

| task | AUC, primary median LR_max | AUC, pre-cue reference | realMove recordings below the rule: primary / pre-cue |
|---|---|---|---|
| reaching | 0.986 | 0.991 | 35 / 3 of 75 |
| multigrasp | 0.984 | 0.997 | 46 / 8 of 75 |
| twist | 0.866 | 0.947 | 61 / 53 of 75 |

  Wrist twisting produces little EMG in the 20–45 Hz band on these electrodes. **A missing activation in a twist recording is therefore not evidence of a wrong label.**
- **ME vs MI within each subject, session and task (post-hoc):** ME > MI in 217/225 pairs on the primary measure, and 221/225 with the pre-cue reference. The pairs with MI ≥ ME (diff = realMove − MI median LR_max):

| pair | diff primary | diff pre-cue (post-hoc) | MI ≥ ME by |
|---|---|---|---|
| sub04 ses2 twist | −0.009 | +0.062 | primary |
| sub04 ses3 twist | −0.031 | +0.015 | primary |
| sub06 ses1 twist | −0.029 | −0.027 | both |
| sub06 ses2 multigrasp | −0.020 | +0.172 | primary |
| sub06 ses2 twist | −0.102 | −0.072 | both |
| sub06 ses3 multigrasp | −0.040 | +0.295 | primary |
| sub06 ses3 twist | −0.078 | −0.066 | both |
| sub09 ses1 reaching | −0.006 | +0.005 | primary |
| sub15 ses2 twist | +0.013 | −0.002 | pre-cue |

- **sub06** shows EMG activation in 8 of its 9 MI recordings (frac_act 0.14–0.75; ses3 twist 0.09).
  - For reaching and multigrasp, sub06's ME recordings are clearly higher with the pre-cue reference, so those labels look right and the subject tenses muscles during MI.
  - For twist, sub06's MI is higher than ME in all three sessions, on both comparisons. This could be a ME/MI swap or simply the weak twist EMG; the EMG cannot decide.
- **Recordings whose EMG does not match the label, in the sense that matters for the paper:**
  - No clear case beyond sub06 twist ses1–3. Under both rules the only MI mismatch is sub06_ses2_twist_MI.
  - The realMove "mismatches" are explained by the band and the twist effect. The 64 realMove recordings below the rule even with the pre-cue reference are 53 twist, 8 multigrasp and 3 reaching.
  - The lowest non-twist ones are sub09_ses1_reaching_realMove (frac 0.007 on both comparisons; pair diff −0.006 / +0.005), sub15_ses1_multigrasp_realMove and sub15_ses2_multigrasp_realMove.
- **sub17 ses1 twist:**
  - The segment at 9.3–2032.7 s looks like movement: median LR_max 0.359, frac_act 0.59 (pre-cue variant 0.336 / 0.57).
  - The segment at 2680.5–4719.3 s does not: 0.055 / 0.03 (pre-cue variant 0.005 / 0.07).
  - This confirms the authors' assignment (realMove = first segment). By decision, these trials are now condition_check = confirmed_EMG.
- **sub14 / sub16 shared files:** in both, the twist_realMove segment has more EMG than the multigrasp_MI segment (median LR_max 0.094 vs 0.039 and 0.183 vs 0.043). Both stay below the 2x rule, as most twist ME recordings do. The direction is consistent with the assignment.
- **EMG_ref is movement-modulated like the muscle channels:** median LR 0.137 in ME vs 0.003 in MI, AUC 0.927. It is therefore not at an electrically quiet site. It stays excluded from max-over-channels.
- **Rest RMS:** about 12–17 µV in 20–45 Hz, far above the about 0.4 µV quantization floor of the raw 10 µV/LSB recording.

## E3-B: onset of late_end trials

- **Overall:** late_end trials start later after the cue marker.
  - Pooled medians are 0.810 vs 0.649 s (Mann–Whitney p = 0.0013).
  - The median of the per-recording differences is +0.35 s, over 11 recordings.
- **By recording, the effect is not uniform:**
  - Clear and significant: sub02_ses3_multigrasp (+0.45 s, p = 0.001), sub03_ses2_multigrasp (+0.35 s, p = 2e-5), sub20_ses1_multigrasp (+0.13 s, p = 0.004) and sub08_ses3_twist (+0.72 s, p = 0.03; only 5/12 late and 35/88 normal detected).
  - Absent in the reaching recordings: sub08_ses1_reaching, with 59 late trials, −0.07 s, p = 0.51; sub02_ses3_reaching, −0.39 s, n = 3. Also absent in sub02_ses3_twist (+0.08 s, p = 0.42).
  - The other recordings have 1–6 late trials, too few to test.
- **Offset relative to code 8** does not differ: late 0.92 vs normal 0.85 s, p = 0.32. Movement ends at a fixed delay after code 8 in both groups, so the late code 8 reflects a real late rest display, not a marker error.
- **By the fixed interpretation rule:**
  - In the multigrasp recordings (and sub08_ses3_twist), the cue display probably lagged its marker in late_end trials, by roughly the onset delay. A cue-anchored window therefore starts up to about 0.3–0.5 s too early for those trials.
  - In sub08_ses1_reaching (the largest late_end group) and sub02_ses3_twist, the cue marker is a valid anchor and only the code 8 is late.
  - By decision, these four recordings carry emg_note = cue_display_lag in recordings.csv; the rule is stated in trial_table_summary.md.
- **Movement end after code 8 (post-hoc; bears on the recommended rest window code 8 + 1.0..3.0 s):** EMG returns to the pre-cue level after code 8 at these times:

| task | n trials | quartiles after code 8 | trials ending after code 8 + 1.0 s |
|---|---|---|---|
| reaching (2 recordings) | 471 | 1.09 / 1.54 / 2.02 s | 78 % |
| multigrasp | 902 | −1.16 / 0.14 / 1.25 s | 32 % |
| twist | 120 | −1.00 / 0.83 / 1.22 s | 36 % |

  **In reaching ME, a rest window starting at code 8 + 1.0 s still contains return-movement EMG** in most trials. These figures come from the 11 realMove recordings with late_end trials, and an offset could not be found in 114 detected trials.
- **Caveats:**
  - Onset latencies vary widely within groups (5–95 %: 0.25–2.3 s).
  - Detection rates are 85 % for late and 87 % for normal trials.
  - Late trials come in consecutive runs, so time on task is confounded with lateness.
  - Absolute latencies include the authors' causal-filter delay, tens of ms in 20–45 Hz.
