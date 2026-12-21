# GigaDB 100788 documentation: summary

Date: 2026-12-14. Sources: data\archive\Readme.txt, Table1.csv, Scripts.tar.gz, Revision_code.tar.gz.
None of the authors' code was run. The filter checks in section 4 use my own scipy re-implementation of the parameters read from the scripts.

## 1. Integrity and extraction

| file | MD5 (computed = GigaDB 100788.md5) | listed path |
|---|---|---|
| Readme.txt | aa3142fd9783324851295582bcf73bf7 | ./Readme.txt |
| Table1.csv | d15e6ded13b3a5fa305517605b9b0208 | ./Tabular_data/Table1.csv |
| Scripts.tar.gz | 981036201519230d4ebce9ef86ab5cbe | ./Scripts.tar.gz |
| Revision_code.tar.gz | d2b148c3b57a31187eb3c85a4934a1a8 | ./Revision_code.tar.gz |

All four match.

Before extraction, the archives were checked for absolute paths, `..`, links and devices; none were found. They were extracted with tarfile's `filter='data'` into data\docs\ (483 MB):
- data\docs\Scripts\: 7 .m files, Sample_Data\ and Reference_toolbox\bbci_toolbox.zip. The zip (1476 entries, also checked) is unpacked to Reference_toolbox\bbci_toolbox_unzipped\ for reading only.
- data\docs\Revision_code\: 6 .m files.

Sample_Data contents:
- SampleData_ERSP.eeg/.vhdr/.vmrk is a raw BrainVision recording. It is **sub04 ses1 twist_MI** (identified below).
- SampleData_Scalp.mat is a converted twist_MI file at 100 Hz from another subject.
- SampleData_Acc_ArmReaching.mat is a converted reaching_MI file at 250 Hz.

## 2. Readme.txt: what it says about the converted data

- **Units:** not stated in the Readme. The raw header (SampleData_ERSP.vhdr) gives µV, with 0.1 µV/LSB for EEG and EOG and **10 µV/LSB for EMG**.
  - Converted files store int16 with a per-channel `nfo.resolution` (physical = stored × resolution, in µV).
  - The raw EMG LSB is about 25–250 times coarser than the converted resolution (0.04–0.44 µV here). The raw quantization noise (10/√12 ≈ 2.9 µV rms over the full 0–1250 Hz band) is still in the converted EMG.
- **Filters:** the Readme says only "dat.x: Pre-processed data"; no filter is named. The filter is in Data_Convert.m (section 4).
  - The raw header lists the amplifier hardware filters as 10 s (≈0.016 Hz) high-pass and 1000 Hz low-pass, with no notch.
  - The "Software Filters" section (0.3–70 Hz, 60 Hz notch) is Recorder display settings. The converted data are reproduced from the raw .eeg without them (section 4).
- **Trigger codes:** Reaching: Forward S 11, Backward S 21, Left S 31, Right S 41, Up S 51, Down S 61, Rest S 8.
  - Grasping: Cup S 11, Ball S 21, Card S 61, Rest S 8. The scripts call these Cylindrical, Spherical and Lumbrical.
  - Twisting: Pronation S 91, Supination S101, Rest S 8. The scripts call these Twist_Left and Twist_Right.
  - Start S 13, End S 14 (`mrk.misc`).
  - The Readme does not mention that the raw files also contain **S 9 / S 10**. In the sample, every S 91 is preceded by an S 9 and every S101 by an S 10, 3.00 s earlier. This is a class-specific pre-cue. The conversion drops it (section 4).
- **Channels:** 1–31 and 36–64 are EEG, 32–35 EOG and 65–71 EMG.
  - The Readme labels the EOG channels EOG_1..EOG_4; the files and vhdr use hEOG_L, hEOG_R, vEOG_U and vEOG_D.
  - The EMG channels are EMG_1..EMG_6 and EMG_Ref (EMG_ref in the files).
  - **GigaDB's Readme and the files give no muscle placement for any EMG electrode, and no meaning for EMG_ref beyond its name. The paper does:** Jeong et al. 2020 (GigaScience 9(10), giaa098, section "EMG signals") place six electrodes over extensor carpi ulnaris, extensor digitorum, flexor carpi radialis, flexor carpi ulnaris, biceps brachii and triceps brachii, and a seventh "on the elbow of the right arm, which is a non–muscle movement area, as an alternative reference signal". The paper does not map EMG_1..EMG_6 to these muscles. That EMG_ref is the elbow electrode is our inference.
  - In the raw header, EMG_ref is an ordinary recorded channel: its own physical channel 71, the same 10 µV LSB, its own impedance (3 kΩ). The reference field is empty for all 71 channels, so EMG_1..6 are not recorded relative to EMG_ref.
  - The authors' own EMG plots (Revision code) treat all 7, including EMG_ref, as "EMG channels".
- **Known issues:** none are mentioned: no shared recordings, mislabelled files or marker irregularities. There are only small typos (`mrk.mics` for `mrk.misc`; "Class lebels").

## 3. Table1.csv

A two-part description table and nothing else: no subject data and no results.
- **Raw files:** sessionN_subM_(Task)_(realMove/MI).eeg/.vhdr/.vmrk. For sessions I and II, ".vhdr" is listed twice where the marker file is meant.
- **Converted variables:** dat.x/fs/file/clab, mnt.x/y/pos_3d/clab, and mrk.pos/toe/fs/y/className/mics.

This is the same content as Readme section II.

## 4. Scripts: how the raw data were converted

### 4.1 Data_Convert.m

The script, in order:
1. Reads the BrainVision header (`eegfile_readBVheader`).
2. Designs a **Chebyshev type II low-pass**: `Wps=[42 49]/fs*2`, `cheb2ord(Wp, Ws, 3, 40)`, `cheby2(n, 50, Ws)`. At fs = 2500 Hz this gives order n = 10, with the stopband edge at 48.03 Hz and 50 dB stopband attenuation.
3. Loads the raw data with `eegfile_loadBV(..., 'filt', filt, 'fs', 250)`.
   - In the toolbox, `filtType` defaults to 1, which is `proc_filt` = MATLAB `filter(b, a, x)`. That is **causal (one-pass), with zero initial state**; `filtfilt` is option 2 and is not used.
   - **The script as shipped would also subsample to 250 Hz.** The published converted files are at 2500 Hz (`nfo.fs` = 2500 in all 3 × 450 files), so the published run used the raw rate. The filter is the same either way.
4. Sets markers with `Converting_Arrow`: `mrk_defineClasses` with a per-task stimDef (the codes listed above) plus miscDef {S 13 Start, S 14 End}. **Only listed codes are kept**; S 9/S 10, "New Segment" and any unlisted code are dropped. `mrk_orig` and `hdr` are put in a `var_list` that is never saved, which explains why the files have no raw marker table.
5. Sets the montage with `getElectrodePositions(clab)`, which gives NaN geometry for EMG and EOG.
6. Saves with `eegfile_saveMatlab(..., 'channelwise', 1, 'format', 'int16', 'resolution', NaN)`. A NaN resolution makes the toolbox choose `1.000001*max|x|/32767` per channel, so every channel's max |sample| is 32767, as seen in E0.

### 4.2 Check on the sample raw recording

The sample raw recording is **sub04 ses1 twist_MI**:
- The raw length of 2,582,000 samples equals the EEG and EMG T.
- All 202 kept markers (S 13, S 14, S 8, S 91, S101) are identical to our converted marker table in code and position. Converted `mrk.pos` is the raw sample position.

I applied the filter from 4.1 to the raw EMG channels 65–71 (× 10 µV) and compared the result with our cached converted EMG for that recording:

| model | relative rms error vs converted | per-channel resolution error |
|---|---|---|
| causal (`filter`) | 0.02–0.4 % (1.3–2 µV rms after the first 2 s) | 0.002–0.4 % |
| zero-phase (`filtfilt`) | 0.4–6 % | 0.1–7 % |

- **Result:** the converted data are the causal Chebyshev II output. The match is close but **not bit-exact**. The residual is spread evenly and is smallest with a 1–2-sample shift, so the sample file or MATLAB's filter coefficients probably differ slightly from scipy's. I do not claim exact reproduction.
- **Magnitude response:** the model gives −5.9 / −22.1 / −53.2 dB at 40–42 / 44–46 / 48–50 Hz, against −7 / −21 / −48 dB measured in E0 on EMG. The model's stopband sits at about −53 dB, which explains the 100–250 Hz residual hump 55–60 dB below the passband.
- **The same script converts all three modalities, so this filter is the ~45 Hz low-pass in EEG, EOG and EMG.**
- **Phase consequence:** the filter is causal, so the converted signals are delayed relative to the markers. The group delay depends on frequency:

| frequency | 10 Hz | 20 Hz | 30 Hz | 35 Hz | 40–42 Hz |
|---|---|---|---|---|---|
| group delay | 15 ms | 18 ms | 27 ms | 42 ms | 60–73 ms |

  The delay is the same in all modalities, so alignment between modalities is preserved. Absolute latencies after the cue include this delay. This matters for E3-B (see emg_onset_check.md).

### 4.3 Epochs and trial timing in the authors' analysis code

- **ACC_ArmReaching / HandGrasping / WristTwisting:**
  - Butterworth band-pass, order 4, 8–30 Hz, on the 20 FC/C/CP channels.
  - Epochs `ival = [0 3001]` ms from each class marker, cut with `cntToEpo`.
  - **Rest is a class whose epochs are cut 0–3 s after each S 8 marker**, randomly downsampled to 50 trials.
  - 50 random trials per class, CSP (3 per class) with shrinkage RLDA, 10-fold cross-validation.
  - The cue→S 8 interval is never used; task epochs are fixed windows from the cue.
- **Visualization / Revision_All_Topography:** −500 to 4000 ms around the marker, baseline −500..0 ms, 8–13 Hz or 8–12 Hz.
- **Revision_Visual_EMG_*:**
  - Converted EMG, all 7 channels including EMG_ref.
  - Butterworth order 5, "10–500 Hz". Above ~48 Hz nothing is left, so this is effectively 10–45 Hz.
  - Epochs −0.5..4 s, rectified, 100 ms centred moving average, baseline −500..0 ms, averaged over trials, plotted per channel for ME and MI.
  - No numerical ME/MI test.

## 5. Bearing on our open points

- **sub17 ses1 twist shared recording** (and the sub14/sub16 shared files): nothing in the Readme, Table1 or scripts. Every script handles one file per task × condition. The documentation cannot settle which segment is ME; E3's EMG check is the evidence.
- **Extra (stand-alone) code-8 markers:**
  - The Readme lists S 8 only as Rest.
  - In the sample raw file there is exactly one S 8 per cue (4.011–4.021 s after it) and no stand-alone S 8.
  - Since conversion keeps only stimDef codes, a stand-alone 8 in a converted file is *consistent with* a trial slot whose raw cue code is not in that task's stimDef, so it was dropped.
  - Example: sub10 ses1 multigrasp has exactly 50 stand-alone 8s, the size of one class. The slot spacing (~10.1 s) fits this too.
  - **This is a hypothesis.** The converted files carry no raw markers, and only RawData.tar.gz (MD5 f4c3199b54d0c4f3d2690ee9b045d4d5) could confirm it. Nothing in the docs says what those slots are, so R1 (not trials, not rest) stays as is.
- **Late code-8 trials (cue→8 > 4.2 s):**
  - The documentation does not describe the code-8 timing.
  - The authors' own pipeline cuts task epochs from the cue with fixed windows (0–3 s; −0.5..4 s), which agrees with our R3, and ignores the cue→8 interval.
  - Their Rest epochs, however, start at S 8, so a late S 8 shifts their rest window.
  - The sample (twist) shows the nominal cue→8 interval as 4.01–4.02 s.
- **10 s vs 11 s trial cycle:**
  - In the sample raw file (twist), one slot is: class-specific pre-cue (S 9/S 10) → 3.00 s → cue → 4.02 s → S 8 → 3.02 s → next pre-cue, giving a cue-to-cue median of 10.046 s.
  - Our trial table gives cue-to-cue medians of twist 10.046 s, multigrasp 10.091 s and **reaching 11.050 s**.
  - The documentation does not describe the trial timeline. The only raw sample is a twist recording, so **where reaching's extra ~1 s sits (pre-cue, task or rest) cannot be determined from these files**. Reaching's cue→8 median is 4.016 s, like the other tasks, so the extra second is outside cue→8.
- **Class-predictive pre-cue (new point):**
  - In the raw files, S 9/S 10 announce the class 3 s before the cue, at least in twist.
  - The converted markers do not contain them, so our trial table does not either.
  - If the subject sees a class-specific stimulus 3 s before the cue, any pre-cue window (for example a baseline at −0.5..0 s) may already carry class-related activity. That is worth stating in the paper's methods.
