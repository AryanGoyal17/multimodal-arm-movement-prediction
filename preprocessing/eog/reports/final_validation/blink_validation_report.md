# Blink Detection Validation Report (`blink_validation_report.md`)

**Scope:** Four real Jeong et al. (2020) `ME` recordings (**4,035 total blink candidates** at adaptive MAD `k = 4.0`, width `0.06–0.60 s`, min distance `0.20 s`, margin `0.05 s`).  
**Important honesty note:** **No ground-truth manual blink annotations exist** in GigaDB 100788, so **precision/recall/accuracy cannot be claimed**. All findings below are morphological and distributional validations.

## 1. Per-Recording Candidate Morphology (`k = 4.0`)

| Recording | Candidates | Positive (+) | Negative (−) | Median \|Amp\| (IQR, µV) | Median Width (IQR, s) | Median Prominence (µV) | Median \|r(HEOG, VEOG)\| (±100 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sub23_ses1_reaching_realMove` | 2044 | 1646 (**80.5%**) | 398 (**19.5%**) | 346.6 (93.5) | 0.114 (0.120) | 345.8 | 0.671 |
| `sub23_ses1_multigrasp_realMove` | 969 | 769 (**79.4%**) | 200 (**20.6%**) | 317.3 (122.4) | 0.117 (0.121) | 316.2 | 0.578 |
| `sub23_ses1_twist_realMove` | 629 | 496 (**78.9%**) | 133 (**21.1%**) | 307.9 (118.0) | 0.111 (0.110) | 306.6 | 0.480 |
| `sub12_ses1_multigrasp_realMove` | 393 | 392 (**99.7%**) | 1 (**0.3%**) | 723.4 (146.0) | 0.153 (0.062) | 716.5 | 0.607 |

## 2. Are Genuine Vertical Eye Movements Being Misclassified as Blinks?

- **Majority are classic blinks (~80% in `sub23`, 99.7% in `sub12`):** Fast positive (`vEOG_U − vEOG_D > 0`) pulses with median FWHM **0.111–0.153 s** match human spontaneous blinks.
- **Class-symmetry test (`sub23_ses1_reaching_realMove`):**
  - `reaching::Up`: `88` positive / `31` negative (median width `0.128 s`)
  - `reaching::Down`: `92` positive / `27` negative (median width `0.122 s`)
  - `reaching::Left`: `97` positive / `28` negative (median width `0.124 s`)
  - `reaching::Right`: `76` positive / `22` negative (median width `0.121 s`)
  - `reaching::Forward`: `101` positive / `18` negative (median width `0.107 s`)
  - `reaching::Backward`: `87` positive / `30` negative (median width `0.116 s`)
- **Interpretation:** Because `Up` and `Down` show nearly identical positive/negative counts (not opposite polarity flips), most detections are **not** direction-locked vertical saccades. However, two genuine caveats remain:
  1. **~19.5–21.1% of `sub23` candidates are negative VEOG peaks** — the symmetric `abs(V − m)` detector flags downward eye movements, post-blink rebound undershoots, and vertical saccades equally.
  2. **Elevated local `|r(HEOG, VEOG)|` (`0.48–0.67`)** around peaks reflects natural diagonal eye movements or slight crosstalk/reference coupling during reaching tasks.
- **Waveform evidence:** See [03_blink_representative_waveforms.png](../figures/final_validation/03_blink_representative_waveforms.png) showing a classic positive blink, a negative VEOG peak, and an ambiguous wide event.

## 3. Subject 12 Threshold Effect

Because `sub12` has elevated VEOG variance (`threshold = 644.54 µV` vs. `204.7–253.9 µV` in `sub23`), only large positive blinks (`median = 723.4 µV`) cross `k = 4.0`, leaving smaller blinks unmarked (`5.15%` occupancy vs. `15.1–16.1%` in `sub23`). Lowering `k` globally is **not** recommended without per-subject visual review; preserving the unmodified waveform and mask keeps downstream options open.
